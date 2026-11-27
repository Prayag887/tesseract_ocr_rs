//! QR decoding and Nepal visa payload parsing. Processing stays on the local host.
use crate::error::AppError;
use opencv::{
    core::{Mat, Size},
    imgproc,
    prelude::*,
};
use serde::Serialize;

#[derive(Debug, Default, PartialEq, Eq, Serialize)]
pub struct VisaQrFields {
    pub country: Option<String>,
    pub visa_number: Option<String>,
    pub passport_number: Option<String>,
    pub dob: Option<String>,
    pub visa_type: Option<String>,
    pub issued_on: Option<String>,
    pub visa_plan: Option<String>,
    pub valid_from: Option<String>,
    pub valid_until: Option<String>,
    pub issued_at: Option<String>,
}

pub fn parse_payload(payload: &str) -> Option<VisaQrFields> {
    let query = payload.split_once('?')?.1.split('#').next()?;
    let mut fields = VisaQrFields::default();
    let mut compact = None;
    for (key, value) in form_urlencoded::parse(query.as_bytes()) {
        let slot = match key.as_ref() {
            "country" => &mut fields.country,
            "visa_number" => &mut fields.visa_number,
            "passport_number" => &mut fields.passport_number,
            "dob" => &mut fields.dob,
            "type" | "visa_type" => &mut fields.visa_type,
            "issued_on" | "issue_date" => &mut fields.issued_on,
            "visa_plan" => &mut fields.visa_plan,
            "valid_from" | "validity" => &mut fields.valid_from,
            "valid_until" | "expiry_date" => &mut fields.valid_until,
            "issued_at" => &mut fields.issued_at,
            "v" => &mut compact,
            _ => continue,
        };
        if slot.replace(value.trim().to_owned()).is_some() {
            return None;
        }
    }
    if let Some(compact) = compact {
        let parts: Vec<_> = compact.split(',').map(str::trim).collect();
        if parts.len() >= 4 {
            for (slot, value) in [
                (&mut fields.country, parts[0]),
                (&mut fields.visa_number, parts[1]),
                (&mut fields.passport_number, parts[2]),
                (&mut fields.dob, parts[3]),
            ] {
                if !value.is_empty() {
                    if slot
                        .as_deref()
                        .is_some_and(|existing| !existing.is_empty() && existing != value)
                    {
                        return None;
                    }
                    *slot = Some(value.to_owned());
                }
            }
        }
    }
    for slot in [
        &mut fields.country,
        &mut fields.visa_number,
        &mut fields.passport_number,
        &mut fields.dob,
        &mut fields.visa_type,
        &mut fields.issued_on,
        &mut fields.visa_plan,
        &mut fields.valid_from,
        &mut fields.valid_until,
        &mut fields.issued_at,
    ] {
        if slot.as_deref().is_some_and(str::is_empty) {
            *slot = None;
        }
    }
    if fields == VisaQrFields::default() {
        None
    } else {
        Some(fields)
    }
}

fn scan(gray: &Mat) -> Result<Vec<String>, AppError> {
    let mut decoder = quircs::Quirc::default();
    let mut results = Vec::new();
    for candidate in decoder.identify(
        gray.cols() as usize,
        gray.rows() as usize,
        gray.data_bytes()?,
    ) {
        if let Ok(code) = candidate
            && let Ok(data) = code.decode()
            && let Ok(value) = String::from_utf8(data.payload)
        {
            let value = value.trim();
            if !value.is_empty() {
                results.push(value.to_owned());
            }
        }
    }
    Ok(results)
}

/// Fast full image, then Android-inspired contrast and zoom fallbacks. Never pick one of
/// multiple decoded codes. Full-frame attempts run first to detect multi-visa photos.
pub fn decode(image: &Mat) -> Result<Vec<String>, AppError> {
    let mut gray = Mat::default();
    imgproc::cvt_color_def(image, &mut gray, imgproc::COLOR_BGR2GRAY)?;
    let max_dim = gray.cols().max(gray.rows());
    let mut base = Mat::default();
    if max_dim > 2000 {
        let scale = 2000.0 / f64::from(max_dim);
        imgproc::resize(
            &gray,
            &mut base,
            Size::default(),
            scale,
            scale,
            imgproc::INTER_AREA,
        )?;
    } else {
        base = gray.clone();
    }
    let found = scan(&base)?;
    if !found.is_empty() {
        return Ok(found);
    }
    let mut contrast = Mat::default();
    base.convert_to(&mut contrast, -1, 1.4, -51.0)?;
    let found = scan(&contrast)?;
    if !found.is_empty() {
        return Ok(found);
    }
    // Upscale the whole crop too: visa QRs are often near the right edge, outside
    // the Android camera's centre crop. Cap allocation and retain the original frame.
    let short = base.cols().min(base.rows());
    let scale = (1600.0 / f64::from(short)).min(3.0).max(1.0);
    let mut enlarged = Mat::default();
    imgproc::resize(
        &base,
        &mut enlarged,
        Size::default(),
        scale,
        scale,
        imgproc::INTER_CUBIC,
    )?;
    let found = scan(&enlarged)?;
    if !found.is_empty() {
        return Ok(found);
    }
    let mut boosted = Mat::default();
    enlarged.convert_to(&mut boosted, -1, 1.4, -51.0)?;
    let found = scan(&boosted)?;
    if !found.is_empty() {
        return Ok(found);
    }
    // Adaptive threshold is useful for uneven lighting on printed stickers.
    let mut threshold = Mat::default();
    imgproc::adaptive_threshold(
        &enlarged,
        &mut threshold,
        255.0,
        imgproc::ADAPTIVE_THRESH_GAUSSIAN_C,
        imgproc::THRESH_BINARY,
        31,
        5.0,
    )?;
    scan(&threshold)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn parses_android_compact_and_named_payloads() {
        let compact =
            parse_payload("https://example.test/qr?v=USA%2CT123%2CP456%2C1990-01-01").unwrap();
        assert_eq!(compact.visa_number.as_deref(), Some("T123"));
        assert_eq!(compact.passport_number.as_deref(), Some("P456"));
        assert_eq!(compact.country.as_deref(), Some("USA"));
        assert_eq!(compact.dob.as_deref(), Some("1990-01-01"));
        assert_eq!(
            parse_payload(
                "https://example.test/qr?country=USA&visa_number=T123&passport_number=P456&dob=1990-01-01"
            ),
            Some(compact)
        );
        assert!(
            parse_payload(
                "https://example.test/?visa_number=A&visa_number=B&passport_number=P&dob=2000"
            )
            .is_none()
        );
        assert!(parse_payload("https://example.test/?v=USA,T123").is_none());
        assert_eq!(
            parse_payload("https://example.test/?visa_number=T123")
                .unwrap()
                .visa_number
                .as_deref(),
            Some("T123")
        );
    }
}
