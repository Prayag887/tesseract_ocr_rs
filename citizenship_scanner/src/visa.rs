//! Nepal visa extraction using the citizenship OCR model.
use crate::fields::OcrLine;
use crate::{
    error::AppError,
    ocr::{OcrEngine, Orientation},
};
use opencv::{
    core::{Rect, Vector},
    imgcodecs,
    prelude::*,
};
use serde::Serialize;
use std::sync::Arc;

pub struct VisaReader(Arc<OcrEngine>);

#[derive(Default, Serialize)]
pub struct VisaDocument {
    visa_type: Option<String>,
    visa_number: Option<String>,
    issued_on: Option<String>,
    visa_plan: Option<String>,
    passport_number: Option<String>,
    valid_from: Option<String>,
    valid_until: Option<String>,
    issued_at: Option<String>,
    country: Option<String>,
    dob: Option<String>,
    name: Option<String>,
    gender: Option<String>,
    qr_data: Option<String>,
    qr_fields: Option<crate::visa_qr::VisaQrFields>,
    warnings: Vec<String>,
}

impl VisaReader {
    pub fn new(engine: Arc<OcrEngine>) -> Self {
        Self(engine)
    }
    pub fn extract(&self, bytes: &[u8]) -> Result<VisaDocument, AppError> {
        let image = imgcodecs::imdecode(&Vector::<u8>::from_slice(bytes), imgcodecs::IMREAD_COLOR)
            .map_err(AppError::Decode)?;
        if image.empty() {
            return Err(AppError::EmptyImage);
        }
        let quads = self.0.detect(&image, false, "visa")?;
        let (lines, _) = self
            .0
            .read_quads(&image, &quads, false, "visa", Orientation::Upright)?;
        if std::env::var_os("OCR_DEBUG_LINES").is_some() {
            for line in &lines {
                eprintln!(
                    "visa OCR: {:?} confidence={:.2} polygon={:?}",
                    line.text, line.confidence, line.polygon
                );
            }
        }
        let (selected, region) = select_visa(&lines, image.cols(), image.rows(), |region| {
            let candidate = Mat::roi(&image, region)?.try_clone()?;
            let codes = crate::visa_qr::decode(&candidate)?;
            if codes.len() > 1 {
                return Err(AppError::InvalidCrop(
                    "Multiple QR codes in one visa region. Crop the image and retry.",
                ));
            }
            let Some(qr) = codes
                .first()
                .and_then(|data| crate::visa_qr::parse_payload(data))
            else {
                return Ok(None);
            };
            if let Some(date) = qr.issued_on.as_deref().and_then(issue_date) {
                return Ok(Some(date));
            }
            if let Some(lookup) = VisaLookup::from_env() {
                if let Ok(Some(detail)) = lookup.fetch(&qr) {
                    if let Some(date) = detail.issued_on.as_deref().and_then(issue_date) {
                        return Ok(Some(date));
                    }
                }
            }
            Ok(None)
        })?;
        let texts: Vec<_> = selected.iter().map(|line| line.text.as_str()).collect();
        let mut doc = parse(&texts)?;
        let selected_image = Mat::roi(&image, region)?.try_clone()?;
        let codes = crate::visa_qr::decode(&selected_image)?;
        if codes.len() > 1 {
            return Err(AppError::InvalidCrop(
                "Multiple QR codes in the selected visa region. Please crop the image and retry.",
            ));
        }
        let qr_data = codes.into_iter().next();
        let mut warnings = Vec::new();
        if qr_data.is_none() {
            warnings
                .push("QR code could not be decoded; review the crop and image quality.".into());
        }
        doc.qr_fields = qr_data.as_deref().and_then(crate::visa_qr::parse_payload);
        if qr_data.is_some() && doc.qr_fields.is_none() {
            warnings.push("QR payload does not contain recognizable visa details.".into());
        }
        if let Some(ref qr) = doc.qr_fields {
            if doc
                .visa_number
                .as_ref()
                .zip(qr.visa_number.as_ref())
                .is_some_and(|(ocr, qr)| !ocr.eq_ignore_ascii_case(qr))
            {
                warnings.push("Visa number differs between OCR and QR; using QR value.".into());
            }
            if doc
                .passport_number
                .as_ref()
                .zip(qr.passport_number.as_ref())
                .is_some_and(|(ocr, qr)| !ocr.eq_ignore_ascii_case(qr))
            {
                warnings.push("Passport number differs between OCR and QR; using QR value.".into());
            }
            if let Some(lookup) = VisaLookup::from_env() {
                match lookup.fetch(qr) {
                    Ok(Some(detail)) => apply_lookup(&mut doc, &detail),
                    Ok(None) => {
                        warnings.push("QR does not contain enough details for visa lookup.".into())
                    }
                    Err(()) => warnings.push(
                        "Visa lookup failed or returned mismatched details; using QR and OCR data."
                            .into(),
                    ),
                }
            } else {
                warnings.push("Visa lookup is not configured; using QR and OCR data.".into());
            }
            // QR contents take precedence over OCR and fill individual fields independently.
            apply_qr(&mut doc);
        }
        doc.qr_data = qr_data;
        doc.warnings = warnings;
        Ok(doc)
    }
}

/// The configured endpoint is trusted deployment configuration, never a URL from the QR.
struct VisaLookup {
    endpoint: String,
    token: Option<String>,
}

#[derive(Default, serde::Deserialize)]
struct LookupDetail {
    name: Option<String>,
    dob: Option<String>,
    passport_number: Option<String>,
    visa_number: Option<String>,
    validity: Option<String>,
    expiry_date: Option<String>,
    country_code: Option<String>,
    country_name: Option<String>,
    #[serde(rename = "type")]
    visa_type: Option<String>,
    gender: Option<String>,
    issued_on: Option<String>,
    visa_plan: Option<String>,
    issued_at: Option<String>,
}
#[derive(serde::Deserialize)]
struct LookupResponse {
    visa_detail: LookupDetail,
}

impl VisaLookup {
    fn from_env() -> Option<Self> {
        let endpoint = std::env::var("VISA_LOOKUP_URL").ok()?.trim().to_owned();
        if !endpoint.starts_with("https://") {
            return None;
        }
        Some(Self {
            endpoint,
            token: std::env::var("VISA_LOOKUP_TOKEN")
                .ok()
                .filter(|s| !s.is_empty()),
        })
    }
    fn fetch(&self, qr: &crate::visa_qr::VisaQrFields) -> Result<Option<LookupDetail>, ()> {
        let (Some(visa), Some(passport), Some(dob)) =
            (&qr.visa_number, &qr.passport_number, &qr.dob)
        else {
            return Ok(None);
        };
        let agent: ureq::Agent = ureq::Agent::config_builder()
            .timeout_global(Some(std::time::Duration::from_secs(5)))
            .max_redirects(0)
            .build()
            .into();
        let mut request = agent
            .get(&self.endpoint)
            .query("visa_number", visa)
            .query("passport_number", passport)
            .query("dob", dob)
            .query("country", qr.country.as_deref().unwrap_or(""));
        if let Some(token) = &self.token {
            request = request.header("Authorization", format!("Bearer {token}"));
        }
        let mut response = request.call().map_err(|_| ())?;
        if !response.status().is_success() {
            return Err(());
        }
        let body = response
            .body_mut()
            .with_config()
            .limit(64 * 1024)
            .read_to_string()
            .map_err(|_| ())?;
        let detail: LookupResponse = serde_json::from_str(&body).map_err(|_| ())?;
        // Do not attach a lookup for another document to the scanned visa.
        if detail
            .visa_detail
            .visa_number
            .as_deref()
            .is_none_or(|v| !v.eq_ignore_ascii_case(visa))
            || detail
                .visa_detail
                .passport_number
                .as_deref()
                .is_none_or(|v| !v.eq_ignore_ascii_case(passport))
        {
            return Err(());
        }
        Ok(Some(detail.visa_detail))
    }
}

fn nonempty(value: &Option<String>) -> Option<String> {
    value
        .as_deref()
        .map(str::trim)
        .filter(|v| !v.is_empty())
        .map(str::to_owned)
}
fn apply_lookup(doc: &mut VisaDocument, data: &LookupDetail) {
    macro_rules! assign {
        ($target:ident, $source:ident) => {
            if let Some(value) = nonempty(&data.$source) {
                doc.$target = Some(value);
            }
        };
    }
    assign!(name, name);
    assign!(gender, gender);
    assign!(dob, dob);
    assign!(visa_type, visa_type);
    assign!(valid_from, validity);
    assign!(valid_until, expiry_date);
    assign!(issued_on, issued_on);
    assign!(visa_plan, visa_plan);
    assign!(issued_at, issued_at);
    if let Some(country) = nonempty(&data.country_code).or_else(|| nonempty(&data.country_name)) {
        doc.country = Some(country);
    }
}
fn apply_qr(doc: &mut VisaDocument) {
    let Some(qr) = &doc.qr_fields else {
        return;
    };
    macro_rules! assign {
        ($target:ident, $source:ident) => {
            if let Some(value) = nonempty(&qr.$source) {
                doc.$target = Some(value);
            }
        };
    }
    assign!(visa_number, visa_number);
    assign!(passport_number, passport_number);
    assign!(country, country);
    assign!(dob, dob);
    assign!(visa_type, visa_type);
    assign!(issued_on, issued_on);
    assign!(visa_plan, visa_plan);
    assign!(valid_from, valid_from);
    assign!(valid_until, valid_until);
    assign!(issued_at, issued_at);
}

/// Match leading OCR label words with at most one character error per word.
/// Values are never corrected or inferred from a fuzzy label.
fn value_after_label<'a>(text: &'a str, expected: &[&str]) -> Option<&'a str> {
    let bytes = text.as_bytes();
    let mut pos = 0;
    for word in expected {
        while pos < bytes.len() && !bytes[pos].is_ascii_alphabetic() {
            pos += 1;
        }
        let start = pos;
        while pos < bytes.len() && bytes[pos].is_ascii_alphanumeric() {
            pos += 1;
        }
        if start == pos
            || !near_word(
                &text[start..pos]
                    .to_ascii_lowercase()
                    .replace('8', "s")
                    .replace('0', "o"),
                word,
            )
        {
            return None;
        }
    }
    Some(
        text[pos..]
            .trim_start_matches(|c: char| c.is_whitespace() || c == ':' || c == '-')
            .trim(),
    )
}

fn near_word(actual: &str, expected: &str) -> bool {
    let a = actual.as_bytes();
    let b = expected.as_bytes();
    if a.len().abs_diff(b.len()) > 1 {
        return false;
    }
    let (mut i, mut j, mut edits) = (0, 0, 0);
    while i < a.len() && j < b.len() {
        if a[i] == b[j] {
            i += 1;
            j += 1;
            continue;
        }
        edits += 1;
        if edits > 1 {
            return false;
        }
        if a.len() >= b.len() {
            i += 1;
        }
        if b.len() >= a.len() {
            j += 1;
        }
    }
    edits + usize::from(i < a.len() || j < b.len()) <= 1
}

/// A date is comparable only when it is a real DD/MM/YYYY calendar date.
fn issue_date(value: &str) -> Option<(u16, u8, u8)> {
    let (year, month, day): (u16, u8, u8) = if value.contains('/') {
        let parts: Vec<_> = value.split('/').collect();
        if parts.len() != 3 || parts[0].len() != 2 || parts[1].len() != 2 || parts[2].len() != 4 {
            return None;
        }
        (
            parts[2].parse().ok()?,
            parts[1].parse().ok()?,
            parts[0].parse().ok()?,
        )
    } else {
        let parts: Vec<_> = value.split('-').collect();
        if parts.len() != 3 || parts[0].len() != 4 {
            return None;
        }
        (
            parts[0].parse().ok()?,
            parts[1].parse().ok()?,
            parts[2].parse().ok()?,
        )
    };
    let leap = year % 4 == 0 && (year % 100 != 0 || year % 400 == 0);
    let max = match month {
        1 | 3 | 5 | 7 | 8 | 10 | 12 => 31,
        4 | 6 | 9 | 11 => 30,
        2 if leap => 29,
        2 => 28,
        _ => return None,
    };
    if year == 0 || day == 0 || day > max {
        return None;
    }
    Some((year, month, day))
}

fn center(line: &OcrLine, axis: usize) -> i32 {
    (line.polygon.iter().map(|p| p[axis]).min().unwrap_or(0)
        + line.polygon.iter().map(|p| p[axis]).max().unwrap_or(0))
        / 2
}

/// Separate stickers by their visa-number labels; never merge their OCR or QR data.
fn select_visa(
    lines: &[OcrLine],
    width: i32,
    height: i32,
    mut qr_date: impl FnMut(Rect) -> Result<Option<(u16, u8, u8)>, AppError>,
) -> Result<(Vec<&OcrLine>, Rect), AppError> {
    let anchors: Vec<_> = lines
        .iter()
        .filter(|line| value_after_label(&line.text, &["visa", "no"]).is_some())
        .collect();
    let headers = lines
        .iter()
        .filter(|line| line.text.to_ascii_lowercase().contains("tourist visa"))
        .count();
    if headers > 1 && anchors.len() < headers {
        return Err(AppError::InvalidCrop(
            "Could not distinguish every visa. Crop the image to one visa and retry.",
        ));
    }
    if anchors.len() <= 1 {
        return Ok((lines.iter().collect(), Rect::new(0, 0, width, height)));
    }
    let span_x = anchors.iter().map(|l| center(l, 0)).max().unwrap()
        - anchors.iter().map(|l| center(l, 0)).min().unwrap();
    let span_y = anchors.iter().map(|l| center(l, 1)).max().unwrap()
        - anchors.iter().map(|l| center(l, 1)).min().unwrap();
    let axis = if i64::from(span_x) * i64::from(height) > i64::from(span_y) * i64::from(width) {
        0
    } else {
        1
    };
    let limit = if axis == 0 { width } else { height };
    let mut ordered = anchors
        .iter()
        .map(|line| center(line, axis))
        .collect::<Vec<_>>();
    ordered.sort_unstable();
    if ordered.windows(2).any(|w| w[0] == w[1]) {
        return Err(AppError::InvalidCrop(
            "Could not separate visas. Crop the image and retry.",
        ));
    }
    let mut candidates = Vec::new();
    for i in 0..ordered.len() {
        let low = if i == 0 {
            0
        } else {
            (ordered[i - 1] + ordered[i]) / 2
        };
        let high = if i + 1 == ordered.len() {
            limit
        } else {
            (ordered[i] + ordered[i + 1]) / 2
        };
        let group: Vec<_> = lines
            .iter()
            .filter(|line| {
                let c = center(line, axis);
                c >= low && c < high
            })
            .collect();
        let text: Vec<_> = group.iter().map(|line| line.text.as_str()).collect();
        let document = parse(&text)?;
        let region = if axis == 0 {
            Rect::new(low, 0, high - low, height)
        } else {
            Rect::new(0, low, width, high - low)
        };
        let date = qr_date(region)?.or_else(|| document.issued_on.as_deref().and_then(issue_date)).ok_or(AppError::InvalidCrop("Cannot determine the latest visa because an issue date is unreadable. Crop one visa and retry."))?;
        candidates.push((date, group, low, high));
    }
    candidates.sort_by_key(|item| item.0);
    if candidates.len() > 1
        && candidates[candidates.len() - 1].0 == candidates[candidates.len() - 2].0
    {
        return Err(AppError::InvalidCrop(
            "Visas share the latest issue date. Crop the desired visa and retry.",
        ));
    }
    let (_, selected, low, high) = candidates.pop().unwrap();
    let region = if axis == 0 {
        Rect::new(low, 0, high - low, height)
    } else {
        Rect::new(0, low, width, high - low)
    };
    Ok((selected, region))
}

fn parse(lines: &[&str]) -> Result<VisaDocument, AppError> {
    let mut doc = VisaDocument::default();
    let mut visa_labels = 0;
    let dates = regex::Regex::new(r"\b\d{2}/\d{2}/\d{4}\b").expect("constant regex");
    for line in lines {
        if line.to_ascii_lowercase().contains("tourist visa") {
            doc.visa_type = Some("Tourist Visa".into());
        }
        if let Some(value) = value_after_label(line, &["visa", "no"]) {
            visa_labels += 1;
            if !value.is_empty() {
                doc.visa_number = Some(value.to_owned());
            }
        } else if let Some(value) = value_after_label(line, &["issued", "on"]) {
            doc.issued_on = dates.find(value).map(|date| date.as_str().to_owned());
        } else if let Some(value) = value_after_label(line, &["visa", "plan"]) {
            if !value.is_empty() {
                doc.visa_plan = Some(value.to_owned());
            }
        } else if let Some(value) = value_after_label(line, &["passport", "no"]) {
            if !value.is_empty() {
                doc.passport_number = Some(value.to_owned());
            }
        } else if let Some(value) = value_after_label(line, &["issued", "at"]) {
            if !value.is_empty() {
                doc.issued_at = Some(value.to_owned());
            }
        } else if let Some(value) = value_after_label(line, &["validity"]) {
            let mut found = dates.find_iter(value).map(|m| m.as_str().to_owned());
            doc.valid_from = found.next();
            doc.valid_until = found.next();
        }
    }
    if visa_labels > 1 {
        return Err(AppError::InvalidCrop(
            "Multiple visas detected. Crop the image to one visa.",
        ));
    }
    Ok(doc)
}

#[cfg(test)]
mod tests {
    use super::*;
    fn line(text: &str, y: i32) -> OcrLine {
        OcrLine {
            text: text.into(),
            confidence: 0.99,
            polygon: [[10, y], [200, y], [200, y + 10], [10, y + 10]],
        }
    }

    #[test]
    fn qr_values_override_ocr_and_lookup_fills_gaps() {
        let mut doc = parse(&[
            "Visa No: OCR",
            "Passport No: OCR-P",
            "Issued on: 01/01/2020",
        ])
        .unwrap();
        doc.qr_fields = crate::visa_qr::parse_payload(
            "https://example.test/?visa_number=QR&passport_number=QR-P&dob=2000-01-01",
        );
        let detail = LookupDetail {
            name: Some("Example".into()),
            validity: Some("2026-01-01".into()),
            ..Default::default()
        };
        apply_lookup(&mut doc, &detail);
        apply_qr(&mut doc);
        assert_eq!(doc.visa_number.as_deref(), Some("QR"));
        assert_eq!(doc.passport_number.as_deref(), Some("QR-P"));
        assert_eq!(doc.issued_on.as_deref(), Some("01/01/2020"));
        assert_eq!(doc.valid_from.as_deref(), Some("2026-01-01"));
        assert_eq!(doc.name.as_deref(), Some("Example"));
        assert_eq!(doc.dob.as_deref(), Some("2000-01-01"));
    }

    #[test]
    fn lookup_checks_identity_before_using_response() {
        use std::io::{Read, Write};
        use std::net::TcpListener;
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let endpoint = format!("http://{}/visa-check/", listener.local_addr().unwrap());
        let server = std::thread::spawn(move || {
            for visa in ["T123", "OTHER"] {
                let (mut stream, _) = listener.accept().unwrap();
                let mut buf = [0; 4096];
                let n = stream.read(&mut buf).unwrap();
                let request = String::from_utf8_lossy(&buf[..n]);
                assert!(request.contains("visa_number=T123"));
                let body = format!(
                    r#"{{"visa_detail":{{"visa_number":"{visa}","passport_number":"P456","name":"Example"}}}}"#
                );
                write!(stream, "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}", body.len(), body).unwrap();
            }
        });
        let lookup = VisaLookup {
            endpoint,
            token: None,
        };
        let qr = crate::visa_qr::parse_payload("https://example.test/?v=USA,T123,P456,2000-01-01")
            .unwrap();
        assert!(matches!(lookup.fetch(&qr), Ok(Some(_))));
        assert!(lookup.fetch(&qr).is_err());
        server.join().unwrap();
    }

    #[test]
    fn selects_latest_date_without_mixing_visas() {
        let lines = vec![
            line("Visa No: OLD", 100),
            line("Issued on: 31/12/2025", 130),
            line("Passport No: OLD-P", 160),
            line("Visa No: NEW", 500),
            line("l8sued on: 01/01/2026", 530),
            line("Passport No: NEW-P", 560),
        ];
        let (selected, region) = select_visa(&lines, 1000, 800, |_| Ok(None)).unwrap();
        let document = parse(
            &selected
                .iter()
                .map(|line| line.text.as_str())
                .collect::<Vec<_>>(),
        )
        .unwrap();
        assert_eq!(document.visa_number.as_deref(), Some("NEW"));
        assert_eq!(document.passport_number.as_deref(), Some("NEW-P"));
        assert_eq!(document.issued_on.as_deref(), Some("01/01/2026"));
        assert!(region.y > 100 && region.y < 500);
    }

    #[test]
    fn qr_issue_date_takes_precedence_when_selecting() {
        let lines = vec![
            line("Visa No: A", 100),
            line("Issued on: 01/01/2026", 130),
            line("Visa No: B", 500),
            line("Issued on: 02/01/2026", 530),
        ];
        let (selected, _) = select_visa(&lines, 1000, 800, |region| {
            Ok(if region.y == 0 {
                issue_date("2026-01-03")
            } else {
                None
            })
        })
        .unwrap();
        assert!(selected.iter().any(|line| line.text == "Visa No: A"));
    }

    #[test]
    fn rejects_ambiguous_or_invalid_issue_dates() {
        for later in [
            "Issued on: unknown",
            "Issued on: 31/02/2026",
            "Issued on: 01/01/2026",
        ] {
            let lines = vec![
                line("Visa No: A", 100),
                line("Issued on: 01/01/2026", 130),
                line("Visa No: B", 500),
                line(later, 530),
            ];
            assert!(select_visa(&lines, 1000, 800, |_| Ok(None)).is_err());
        }
    }

    #[test]
    fn accepts_observed_ocr_label_errors_and_missing_colons() {
        let doc = parse(&[
            "Vlsa No: T261375575",
            "ssued on: 12/07/2026",
            "Vlsa Plan MRE",
            "Passport No: RB513099",
            "Valldity: 12/07/2026 to 10/08/2026 (30d ays)",
            "ssued at: Trlbhuvan International Airport (TIA)",
        ])
        .unwrap();
        assert_eq!(doc.visa_number.as_deref(), Some("T261375575"));
        assert_eq!(doc.issued_on.as_deref(), Some("12/07/2026"));
        assert_eq!(doc.visa_plan.as_deref(), Some("MRE"));
        assert_eq!(doc.valid_from.as_deref(), Some("12/07/2026"));
        assert_eq!(doc.valid_until.as_deref(), Some("10/08/2026"));
        assert_eq!(
            doc.issued_at.as_deref(),
            Some("Trlbhuvan International Airport (TIA)")
        );
    }

    #[test]
    fn parses_one_visa_and_rejects_multiple() {
        let doc = parse(&[
            "Tourist Visa",
            "Visa No: T261375575",
            "Passport No: RB513099",
            "Validity: 12/07/2026 to 10/08/2026 (30days)",
        ])
        .unwrap();
        assert_eq!(doc.visa_number.as_deref(), Some("T261375575"));
        assert_eq!(doc.valid_until.as_deref(), Some("10/08/2026"));
        assert!(parse(&["Visa No: A", "Visa No: B"]).is_err());
    }
}
