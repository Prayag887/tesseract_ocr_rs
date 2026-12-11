//! Field extraction for the Nepali smart-card driving licence.
//!
//! Deterministic and model-free, like the other services: the OCR stage hands
//! over text lines with their polygons and this module turns them into named
//! fields. The card prints `Label: value` pairs, but the detector often splits
//! a pair into two boxes (or merges a label with the value or even with a
//! neighbouring label), so each field is resolved in this order:
//!
//! 1. the text after the label on the *same* line, else
//! 2. the nearest non-label line to the *right* on the same row, else
//! 3. (shape-based fields only) any line whose content has the right shape.
//!
//! Labels are matched fuzzily because the recognizer garbles the dotted
//! abbreviations: `D.O.B.` is read as `D.0.B.`, `D.O.8.` or `D.0.1`, and
//! `Citizenship` as `Chizenship`.

use std::cmp::Ordering;
use std::sync::LazyLock;

use regex::Regex;
use serde::Serialize;

#[derive(Debug, PartialEq, Clone)]
pub struct OcrLine {
    pub text: String,
    pub confidence: f32,
    pub polygon: [[i32; 2]; 4],
}

/// Everything the card prints that this service extracts. Fields that were
/// not found are empty strings rather than missing, so the response shape is
/// stable for callers.
#[derive(Debug, Serialize, Default, PartialEq, Clone)]
pub struct LicenceDocument {
    /// `false` when nothing on the page looks like a driving licence — the
    /// other fields are then most likely empty or unreliable.
    pub is_driving_licence: bool,
    /// `NN-NN-NNNNNNNN`, as printed.
    pub licence_number: String,
    pub name: String,
    /// `DD-MM-YYYY`, as printed.
    pub date_of_birth: String,
    /// The address as printed, joined onto one line.
    pub address: String,
    /// Street / tole, when the card prints one *before* the municipality.
    pub tole: String,
    /// The local level as printed before the ward: `Prativa Chowk - 10`
    /// gives `Prativa Chowk` here and `10` in `ward`.
    pub municipality: String,
    pub ward: String,
    pub district: String,
    /// Old (pre-2015) administrative zone, printed by older cards in place of
    /// the province: `Sarlahi, Janakpur` is district `Sarlahi`, zone `Janakpur`.
    pub zone: String,
    pub province: String,
    pub country: String,
    pub citizenship_number: String,
    /// `A`, `B`, `AB` or `O`, followed by `+` or `-`.
    pub blood_group: String,
    /// `DD-MM-YYYY`, as printed.
    pub date_of_issue: String,
    /// `DD-MM-YYYY`, as printed.
    pub date_of_expiry: String,
    pub father_or_husband_name: String,
    pub licence_office: String,
    pub category: String,
    pub contact_number: String,
    pub passport_number: String,
}

/// Provinces as printed on cards, old and new. Matched fuzzily (one edit)
/// because the recognizer drops and swaps letters: `Koshi` -> `Koshl`.
const PROVINCES: &[&str] = &[
    "koshi", "madhesh", "bagmati", "gandaki", "lumbini", "karnali", "sudurpashchim",
    "sudurpaschim",
];

/// The pre-2015 zones whose names are not also a current province. The
/// five that are (Koshi, Bagmati, Gandaki, Lumbini, Karnali) are read as the
/// province: on a card that prints just `District, Koshi` there is no way to
/// tell the two apart without a district list.
const ZONES: &[&str] = &[
    "mechi", "sagarmatha", "janakpur", "narayani", "dhaulagiri", "rapti", "bheri", "seti",
    "mahakali",
];

fn edit_distance_at_most_one(a: &str, b: &str) -> bool {
    let (a, b): (Vec<char>, Vec<char>) = (a.chars().collect(), b.chars().collect());
    if a.len().abs_diff(b.len()) > 1 {
        return false;
    }
    let prefix = a.iter().zip(&b).take_while(|(x, y)| x == y).count();
    let suffix = a[prefix..]
        .iter()
        .rev()
        .zip(b[prefix..].iter().rev())
        .take_while(|(x, y)| x == y)
        .count();
    // Whatever is left in the middle must be a single substitution, insert
    // or delete.
    a.len().max(b.len()) - prefix - suffix <= 1
}

fn matches_name(lower: &str, names: &[&str]) -> bool {
    names.iter().any(|name| {
        lower == *name || (lower.chars().count() >= 5 && edit_distance_at_most_one(lower, name))
    })
}

fn is_province(text: &str) -> bool {
    let lower = text.trim().to_lowercase();
    lower.contains("province") || lower.ends_with("pradesh") || matches_name(&lower, PROVINCES)
}

fn is_zone(text: &str) -> bool {
    let lower = text.trim().to_lowercase();
    lower.contains("zone") || lower.contains("anchal") || matches_name(&lower, ZONES)
}

#[derive(Debug, Default, PartialEq)]
struct AddressParts {
    tole: String,
    municipality: String,
    ward: String,
    district: String,
    zone: String,
    province: String,
    country: String,
}

/// Splits `[tole,] municipality - ward, district[, province][, Nepal]`. It
/// works from the end, where the shape is fixed, so an unknown tole or
/// municipality name can't confuse it.
fn split_address(address: &str) -> AddressParts {
    let mut parts: Vec<&str> = address
        .split(',')
        .map(str::trim)
        .filter(|part| !part.is_empty())
        .collect();
    let mut out = AddressParts::default();
    if parts.last().is_some_and(|last| last.eq_ignore_ascii_case("nepal")) {
        out.country = "Nepal".to_owned();
        parts.pop();
    }
    if parts.len() > 1 && parts.last().is_some_and(|last| is_province(last)) {
        out.province = parts.pop().unwrap_or_default().to_owned();
    }
    // Needs a district and a local level to remain, or this is the district.
    if parts.len() > 2 && parts.last().is_some_and(|last| is_zone(last)) {
        out.zone = parts.pop().unwrap_or_default().to_owned();
    }
    if parts.len() > 1 {
        out.district = parts.pop().unwrap_or_default().to_owned();
    }
    // What is left is the local level, optionally preceded by a tole.
    if let Some(local) = parts.pop() {
        match local.rsplit_once('-') {
            Some((name, ward)) if ward.trim().chars().all(|c| c.is_ascii_digit()) && !ward.trim().is_empty() => {
                out.municipality = name.trim().to_owned();
                out.ward = ward.trim().to_owned();
            }
            _ => out.municipality = local.to_owned(),
        }
    }
    out.tole = parts.join(", ");
    out
}

pub fn reading_order(a: &OcrLine, b: &OcrLine) -> Ordering {
    let a = a.bbox();
    let b = b.bbox();
    a.t.cmp(&b.t).then_with(|| a.l.cmp(&b.l))
}

#[derive(Clone, Copy)]
struct BBox {
    l: i32,
    t: i32,
    r: i32,
    b: i32,
}

impl BBox {
    fn h(self) -> i32 {
        (self.b - self.t).max(1)
    }
    fn w(self) -> i32 {
        (self.r - self.l).max(1)
    }
    fn cy(self) -> i32 {
        (self.t + self.b) / 2
    }
}

impl OcrLine {
    fn bbox(&self) -> BBox {
        let xs = self.polygon.iter().map(|p| p[0]);
        let ys = self.polygon.iter().map(|p| p[1]);
        BBox {
            l: xs.clone().min().unwrap_or(0),
            r: xs.max().unwrap_or(0),
            t: ys.clone().min().unwrap_or(0),
            b: ys.max().unwrap_or(0),
        }
    }
}

#[derive(Clone, Copy, PartialEq, Debug)]
enum Label {
    LicenceNo,
    Name,
    FatherHusband,
    Address,
    Office,
    Citizenship,
    Passport,
    Contact,
    Category,
    BloodGroup,
    Dob,
    Doi,
    Doe,
}

fn re(pattern: &str) -> Regex {
    Regex::new(pattern).expect("static regex is valid")
}

/// Two-digit day and month: licence dates are always zero-padded. The
/// trailing `\b` rejects a 4-digit "year" cut out of a longer number (e.g.
/// the middle of `05-01-73-01014`). There is deliberately no leading `\b`:
/// `D.0.1` + `30-06-2022` arrives glued as `D.0.130-06-2022`.
static DATE_RE: LazyLock<Regex> = LazyLock::new(|| re(r"(\d{2})[-/.](\d{2})[-/.](\d{4})\b"));
static LICENCE_STRICT_RE: LazyLock<Regex> =
    LazyLock::new(|| re(r"\b(\d{2})-(\d{2})-(\d{6,9})\b"));
static LICENCE_RELAXED_RE: LazyLock<Regex> =
    LazyLock::new(|| re(r"(\d{2})\D{0,2}(\d{2})\D{0,2}(\d{6,9})"));
static CITIZENSHIP_SHAPE_RE: LazyLock<Regex> =
    LazyLock::new(|| re(r"\b\d{1,2}-\d{2}-\d{2}-\d{3,6}\b"));
static CITIZENSHIP_VALUE_RE: LazyLock<Regex> = LazyLock::new(|| re(r"\d[\d\s/\-]*\d"));
static MOBILE_RE: LazyLock<Regex> = LazyLock::new(|| re(r"^9[78]\d{8}$"));
static WARD_RE: LazyLock<Regex> = LazyLock::new(|| re(r"([A-Za-z])\s*-?\s*(\d{1,2})$"));

/// `(label pattern, label)`. Each pattern captures the text after the label
/// in group 1. Order matters: `F/H Name` must be tried before `Name`.
static LABELS: LazyLock<Vec<(Regex, Label)>> = LazyLock::new(|| {
    vec![
        (re(r"(?i)^f\W{0,2}h\W{0,2}name[\W_]*(.*)$"), Label::FatherHusband),
        (re(r"(?i)^name\b[\W_]*(.*)$"), Label::Name),
        (re(r"(?i)^address\b[\W_]*(.*)$"), Label::Address),
        (re(r"(?i)^licen[cs]e\s*office[\W_]*(.*)$"), Label::Office),
        (re(r"(?i)^c[a-z]*ship\s*n[o0][\W_]*(.*)$"), Label::Citizenship),
        (re(r"(?i)^passport\s*n[o0][\W_]*(.*)$"), Label::Passport),
        (re(r"(?i)^contact\s*n[o0][\W_]*(.*)$"), Label::Contact),
        (re(r"(?i)^categor[yv][\W_]*(.*)$"), Label::Category),
        (re(r"(?i)^[b8][\W_]?[g6](?:[\W_]+(.*))?$"), Label::BloodGroup),
        (re(r"(?i)^d\W{0,2}l\W{0,2}n[o0]?[\W_]*(.*)$"), Label::LicenceNo),
    ]
});

/// Maps the recognizer's usual misreads of `D.O.B.` / `D.O.I.` / `D.O.E.`
/// to their intended letters and returns which date the prefix names.
fn date_label(prefix: &str) -> Option<Label> {
    let normalized: String = prefix
        .chars()
        .filter(|c| c.is_ascii_alphanumeric())
        .map(|c| match c.to_ascii_uppercase() {
            '0' => 'O',
            '1' | 'L' => 'I',
            '8' => 'B',
            other => other,
        })
        .collect();
    match normalized.as_str() {
        "DOB" => Some(Label::Dob),
        "DOI" => Some(Label::Doi),
        "DOE" => Some(Label::Doe),
        _ => None,
    }
}

/// Returns the label this line starts with and the text after it. For the
/// date labels the "rest" is the date part of the line.
fn classify(text: &str) -> Option<(Label, String)> {
    let text = text.trim();
    if let Some(found) = DATE_RE.find(text) {
        if let Some(label) = date_label(&text[..found.start()]) {
            return Some((label, text[found.start()..].to_owned()));
        }
    } else if let Some(label) = date_label(text) {
        // Label box on its own; the date is in the next box over.
        return Some((label, String::new()));
    }
    for (pattern, label) in LABELS.iter() {
        if let Some(captures) = pattern.captures(text) {
            let rest = captures.get(1).map_or("", |m| m.as_str());
            return Some((*label, rest.to_owned()));
        }
    }
    None
}

fn trim_noise(text: &str) -> String {
    text.trim_matches(|c: char| c.is_whitespace() || ":;,_|~.".contains(c))
        .to_owned()
}

fn format_date(text: &str) -> Option<String> {
    let captures = DATE_RE.captures(text)?;
    let (day, month): (u32, u32) = (captures[1].parse().ok()?, captures[2].parse().ok()?);
    if !(1..=31).contains(&day) || !(1..=12).contains(&month) {
        return None;
    }
    Some(format!("{}-{}-{}", &captures[1], &captures[2], &captures[3]))
}

fn format_licence_number(captures: &regex::Captures<'_>) -> String {
    format!("{}-{}-{}", &captures[1], &captures[2], &captures[3])
}

/// `8+` is how the recognizer reads `B+`; `0` for `O` likewise.
fn normalize_blood_group(text: &str) -> Option<String> {
    let compact: String = text
        .chars()
        .filter(|c| !c.is_whitespace())
        .map(|c| match c.to_ascii_uppercase() {
            '8' => 'B',
            '0' => 'O',
            other => other,
        })
        .collect();
    let (group, sign) = if let Some(group) = compact.strip_suffix("POS") {
        (group, '+')
    } else if let Some(group) = compact.strip_suffix("NEG") {
        (group, '-')
    } else {
        let sign = compact.chars().last()?;
        if sign != '+' && sign != '-' {
            return None;
        }
        (&compact[..compact.len() - 1], sign)
    };
    matches!(group, "A" | "B" | "AB" | "O").then(|| format!("{group}{sign}"))
}

struct Page<'a> {
    lines: &'a [OcrLine],
    labels: Vec<Option<(Label, String)>>,
}

impl Page<'_> {
    fn label_index(&self, wanted: Label) -> Option<usize> {
        self.labels
            .iter()
            .position(|entry| matches!(entry, Some((label, _)) if *label == wanted))
    }

    /// The nearest unlabelled line to the right of `idx` on the same row.
    fn right_neighbour(&self, idx: usize) -> Option<usize> {
        let a = self.lines[idx].bbox();
        self.lines
            .iter()
            .enumerate()
            .filter(|(j, _)| *j != idx && self.labels[*j].is_none())
            .filter_map(|(j, line)| {
                let b = line.bbox();
                let overlap = (a.b.min(b.b) - a.t.max(b.t)) as f32;
                let min_height = a.h().min(b.h()) as f32;
                if overlap / min_height < 0.4 || b.l < a.l + a.w() / 2 {
                    return None;
                }
                let gap = (b.l - a.r).max(0);
                (gap <= 6 * a.h()).then_some((gap, j))
            })
            .min_by_key(|(gap, _)| *gap)
            .map(|(_, j)| j)
    }

    /// Text that follows `label`: the remainder of its own line, or the line
    /// to its right. Empty when neither has anything.
    fn value(&self, label: Label) -> String {
        let Some(idx) = self.label_index(label) else {
            return String::new();
        };
        let rest = self.labels[idx]
            .as_ref()
            .map(|(_, rest)| trim_noise(rest))
            .unwrap_or_default();
        if !rest.is_empty() {
            return rest;
        }
        self.right_neighbour(idx)
            .map(|j| trim_noise(&self.lines[j].text))
            .unwrap_or_default()
    }

    fn date(&self, label: Label) -> Option<String> {
        format_date(&self.value(label))
    }

    /// The address wraps over up to three lines, all in the value column and
    /// between the `Address` label and the next label below it.
    fn address(&self) -> String {
        let Some(idx) = self.label_index(Label::Address) else {
            return String::new();
        };
        let a = self.lines[idx].bbox();
        let value_left = a.l + 2 * a.h();
        let next_label_top = self
            .lines
            .iter()
            .enumerate()
            .filter(|(j, _)| *j != idx && self.labels[*j].is_some())
            .filter_map(|(_, line)| {
                let b = line.bbox();
                (b.t >= a.b - a.h() / 2 && b.l < value_left).then_some(b.t)
            })
            .min();
        let y_lo = a.t - a.h() / 2;
        let y_hi = next_label_top.unwrap_or(a.b + 6 * a.h());

        let mut parts: Vec<(i32, String)> = Vec::new();
        let own_rest = self.labels[idx]
            .as_ref()
            .map(|(_, rest)| trim_noise(rest))
            .unwrap_or_default();
        if !own_rest.is_empty() {
            parts.push((a.t, own_rest));
        }
        for (j, line) in self.lines.iter().enumerate() {
            if j == idx || self.labels[j].is_some() {
                continue;
            }
            let b = line.bbox();
            if b.l >= value_left && b.cy() >= y_lo && b.cy() < y_hi {
                parts.push((b.t, trim_noise(&line.text)));
            }
        }
        parts.sort_by_key(|(top, _)| *top);

        // "Prativa Chowk - 10": the dash is often lost, leaving "Chowk10" or
        // the ward number as a box of its own.
        let mut joined: Vec<String> = Vec::new();
        for (_, text) in parts {
            if text.is_empty() {
                continue;
            }
            let is_ward_only = text.len() <= 2 && text.chars().all(|c| c.is_ascii_digit());
            match joined.last_mut() {
                Some(previous) if is_ward_only => {
                    *previous = format!("{} - {text}", previous.trim_end_matches(['-', ' ']));
                }
                _ => joined.push(WARD_RE.replace(&text, "$1 - $2").into_owned()),
            }
        }
        joined.join(", ")
    }

    fn licence_number(&self) -> String {
        if let Some(idx) = self.label_index(Label::LicenceNo) {
            let rest = self.labels[idx].as_ref().map_or("", |(_, rest)| rest);
            let neighbour = self
                .right_neighbour(idx)
                .map_or("", |j| self.lines[j].text.as_str());
            for source in [rest, neighbour] {
                if let Some(captures) = LICENCE_RELAXED_RE.captures(source) {
                    return format_licence_number(&captures);
                }
            }
        }
        for (line, entry) in self.lines.iter().zip(&self.labels) {
            // The citizenship number has the same dashed look; skip its line.
            if matches!(entry, Some((Label::Citizenship, _))) {
                continue;
            }
            if let Some(captures) = LICENCE_STRICT_RE.captures(&line.text) {
                return format_licence_number(&captures);
            }
        }
        String::new()
    }

    fn citizenship_number(&self) -> String {
        let labelled = self.value(Label::Citizenship);
        if let Some(found) = CITIZENSHIP_VALUE_RE.find(&labelled) {
            let compact: String = found.as_str().split_whitespace().collect();
            if compact.chars().filter(char::is_ascii_digit).count() >= 6 {
                return compact;
            }
        }
        self.lines
            .iter()
            .find_map(|line| CITIZENSHIP_SHAPE_RE.find(&line.text))
            .map(|found| found.as_str().to_owned())
            .unwrap_or_default()
    }

    fn blood_group(&self) -> String {
        if let Some(group) = normalize_blood_group(&self.value(Label::BloodGroup)) {
            return group;
        }
        self.lines
            .iter()
            .zip(&self.labels)
            .filter(|(_, entry)| entry.is_none())
            .find_map(|(line, _)| normalize_blood_group(line.text.trim()))
            .unwrap_or_default()
    }

    fn contact_number(&self) -> String {
        let digits: String = self
            .value(Label::Contact)
            .chars()
            .filter(char::is_ascii_digit)
            .collect();
        if digits.len() == 10 {
            return digits;
        }
        self.lines
            .iter()
            .map(|line| line.text.trim())
            .find(|text| MOBILE_RE.is_match(text))
            .map(str::to_owned)
            .unwrap_or_default()
    }

    /// Dates whose label did not parse (garbled `D.O.B.`) are still on the
    /// card. When exactly as many unused dates remain as roles are unfilled,
    /// they can only be those roles, in the card's chronological order.
    fn dates(&self) -> (String, String, String) {
        let mut dob = self.date(Label::Dob);
        let mut doi = self.date(Label::Doi);
        let mut doe = self.date(Label::Doe);

        let mut unused: Vec<(u32, u32, u32, String)> = Vec::new();
        for line in self.lines {
            for found in DATE_RE.find_iter(&line.text) {
                let Some(date) = format_date(found.as_str()) else {
                    continue;
                };
                if [&dob, &doi, &doe].iter().any(|used| used.as_deref() == Some(&date)) {
                    continue;
                }
                let part = |range: std::ops::Range<usize>| date[range].parse().unwrap_or(0);
                let key = (part(6..10), part(3..5), part(0..2));
                if unused.iter().all(|(y, m, d, _)| (*y, *m, *d) != key) {
                    unused.push((key.0, key.1, key.2, date.clone()));
                }
            }
        }
        unused.sort();
        let mut missing: Vec<&mut Option<String>> = [&mut dob, &mut doi, &mut doe]
            .into_iter()
            .filter(|slot| slot.is_none())
            .collect();
        if !missing.is_empty() && missing.len() == unused.len() {
            for (slot, (_, _, _, date)) in missing.iter_mut().zip(unused) {
                **slot = Some(date);
            }
        }
        (
            dob.unwrap_or_default(),
            doi.unwrap_or_default(),
            doe.unwrap_or_default(),
        )
    }

    fn mentions_driving_licence(&self) -> bool {
        self.lines.iter().any(|line| {
            let upper = line.text.to_uppercase();
            upper.contains("DRIVING") || upper.contains("LICENSE") || upper.contains("LICENCE")
        })
    }
}

pub fn parse_licence(lines: &[OcrLine]) -> LicenceDocument {
    let page = Page {
        lines,
        labels: lines.iter().map(|line| classify(&line.text)).collect(),
    };
    let (date_of_birth, date_of_issue, date_of_expiry) = page.dates();
    let licence_number = page.licence_number();
    let passport_number = {
        let value = page.value(Label::Passport).to_uppercase();
        let compact: String = value.chars().filter(char::is_ascii_alphanumeric).collect();
        if (6..=9).contains(&compact.len()) { compact } else { String::new() }
    };

    let address = page.address();
    let parts = split_address(&address);

    LicenceDocument {
        is_driving_licence: !licence_number.is_empty() || page.mentions_driving_licence(),
        licence_number,
        name: page.value(Label::Name),
        date_of_birth,
        address,
        tole: parts.tole,
        municipality: parts.municipality,
        ward: parts.ward,
        district: parts.district,
        zone: parts.zone,
        province: parts.province,
        country: parts.country,
        citizenship_number: page.citizenship_number(),
        blood_group: page.blood_group(),
        date_of_issue,
        date_of_expiry,
        father_or_husband_name: page.value(Label::FatherHusband),
        licence_office: page.value(Label::Office),
        category: page.value(Label::Category),
        contact_number: page.contact_number(),
        passport_number,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn line(text: &str, [l, t, r, b]: [i32; 4]) -> OcrLine {
        OcrLine {
            text: text.to_owned(),
            confidence: 0.95,
            polygon: [[l, t], [r, t], [r, b], [l, b]],
        }
    }

    /// Real recognizer output for the whole (uncropped) sample card:
    /// labels merged with their values, `D.O.B.` read as `D.O.8.`.
    fn merged_layout() -> Vec<OcrLine> {
        vec![
            line("GOVERNMENT OF NEPAL", [541, 79, 1024, 122]),
            line("नेपाल सरकार", [671, 26, 870, 81]),
            line("DLN 01-02-01159718_ DRIVING LICENSE", [79, 192, 983, 240]),
            line("सवारी चालक अनुमतिपत्र", [575, 128, 986, 194]),
            line("8.6:", [78, 258, 177, 294]),
            line("8+", [231, 259, 293, 299]),
            line("Name: SHOVIT NEPAL", [581, 253, 1042, 300]),
            line("Address: Prativa Chowk10", [588, 317, 1127, 358]),
            line(":Morang, Koshi,", [697, 357, 1053, 403]),
            line("Nepal:", [773, 395, 903, 438]),
            line("License OfficeSunsari", [586, 432, 1001, 476]),
            line("D.O.8.: 12-08-1998", [586, 495, 952, 540]),
            line("D.OL: 30-06-2022", [80, 619, 443, 660]),
            line("FH Name: Bjaya Kumar Sharma", [582, 562, 1205, 629]),
            line("Chizenship No.:05-01-73-01014", [583, 627, 1177, 690]),
            line("D.0.E:: 29-06-2027", [82, 672, 442, 714]),
            line("CategoryA", [1217, 630, 1438, 680]),
            line("Passport No.", [587, 695, 797, 731]),
            line("Contact No", [590, 763, 764, 796]),
            line("9842087460", [816, 770, 1052, 814]),
            line("issued By", [205, 916, 368, 962]),
            line("Signature of Holder", [1144, 911, 1447, 949]),
        ]
    }

    /// Real recognizer output where labels and values are separate boxes and
    /// the value can sit *above* its label's box.
    fn split_layout() -> Vec<OcrLine> {
        vec![
            line("D.LNo: 01-02-01159718 DRIVING LICENSE", [47, 76, 909, 236]),
            line("सवारी चालक अनुमतिपत्", [480, 1, 916, 125]),
            line("Name:", [486, 190, 617, 238]),
            line("SHOVIT NEPAL", [600, 152, 965, 236]),
            line("Prativa Chowk  10,", [667, 215, 1067, 308]),
            line("B.G.", [50, 245, 130, 288]),
            line("B+", [158, 237, 229, 279]),
            line("Address:", [489, 260, 639, 310]),
            line("Morang, Koshi,", [663, 275, 970, 351]),
            line("License Office:Sunsari", [481, 376, 904, 444]),
            line("Nepal", [663, 332, 796, 393]),
            line("D.0.B.: 12-06-1998", [478, 450, 845, 517]),
            line("F/H Name:", [480, 545, 648, 585]),
            line("Bjaya Kumar Sharma", [674, 531, 1116, 597]),
            line("CategoryA", [1129, 594, 1397, 653]),
            line("D.0.130-06-2022", [53, 606, 351, 655]),
            line("Citizenship No.:", [475, 614, 722, 658]),
            line("05-01-73-01014", [749, 613, 1075, 665]),
            line("D.0.E 29-06-2027", [52, 660, 348, 708]),
            line("Passport No.:", [472, 679, 682, 722]),
        ]
    }

    #[test]
    fn parses_merged_label_value_lines() {
        let doc = parse_licence(&merged_layout());
        assert!(doc.is_driving_licence);
        assert_eq!(doc.licence_number, "01-02-01159718");
        assert_eq!(doc.name, "SHOVIT NEPAL");
        assert_eq!(doc.address, "Prativa Chowk - 10, Morang, Koshi, Nepal");
        assert_eq!(
            (doc.municipality.as_str(), doc.ward.as_str(), doc.district.as_str(), doc.province.as_str(), doc.country.as_str()),
            ("Prativa Chowk", "10", "Morang", "Koshi", "Nepal")
        );
        assert_eq!(doc.citizenship_number, "05-01-73-01014");
        assert_eq!(doc.blood_group, "B+");
        assert_eq!(doc.date_of_birth, "12-08-1998"); // the recognizer's own misread
        assert_eq!(doc.date_of_issue, "30-06-2022");
        assert_eq!(doc.date_of_expiry, "29-06-2027");
        assert_eq!(doc.father_or_husband_name, "Bjaya Kumar Sharma");
        assert_eq!(doc.licence_office, "Sunsari");
        assert_eq!(doc.category, "A");
        assert_eq!(doc.contact_number, "9842087460");
        assert_eq!(doc.passport_number, "");
    }

    #[test]
    fn parses_split_label_value_boxes() {
        let doc = parse_licence(&split_layout());
        assert!(doc.is_driving_licence);
        assert_eq!(doc.licence_number, "01-02-01159718");
        assert_eq!(doc.name, "SHOVIT NEPAL");
        assert_eq!(doc.address, "Prativa Chowk - 10, Morang, Koshi, Nepal");
        assert_eq!(doc.citizenship_number, "05-01-73-01014");
        assert_eq!(doc.blood_group, "B+");
        assert_eq!(doc.date_of_birth, "12-06-1998");
        assert_eq!(doc.date_of_issue, "30-06-2022");
        assert_eq!(doc.date_of_expiry, "29-06-2027");
        assert_eq!(doc.father_or_husband_name, "Bjaya Kumar Sharma");
        assert_eq!(doc.licence_office, "Sunsari");
        assert_eq!(doc.category, "A");
        assert_eq!(doc.passport_number, "");
    }

    #[test]
    fn joins_a_ward_number_the_recognizer_split_off() {
        let lines = vec![
            line("Address:", [489, 260, 639, 310]),
            line("Prativa Chowk", [663, 262, 900, 305]),
            line("10", [920, 262, 960, 305]),
            line("Morang, Koshi", [663, 320, 970, 360]),
            line("Nepal", [663, 370, 796, 410]),
            line("License Office:Sunsari", [481, 430, 904, 470]),
        ];
        assert_eq!(parse_licence(&lines).address, "Prativa Chowk - 10, Morang, Koshi, Nepal");
    }

    fn parts(address: &str) -> [String; 7] {
        let p = split_address(address);
        [p.tole, p.municipality, p.ward, p.district, p.zone, p.province, p.country]
    }

    #[test]
    fn splits_the_sample_address() {
        assert_eq!(
            parts("Prativa Chowk - 10, Morang, Koshi, Nepal"),
            ["", "Prativa Chowk", "10", "Morang", "", "Koshi", "Nepal"]
        );
    }

    #[test]
    fn splits_addresses_with_a_tole_or_without_a_province() {
        assert_eq!(
            parts("Main Road, Biratnagar - 4, Morang, Koshi, Nepal"),
            ["Main Road", "Biratnagar", "4", "Morang", "", "Koshi", "Nepal"]
        );
        assert_eq!(
            parts("Pokhara-17, Kaski, Nepal"),
            ["", "Pokhara", "17", "Kaski", "", "", "Nepal"]
        );
        assert_eq!(
            parts("Bhaktapur - 2, Bhaktapur, Bagmati Pradesh"),
            ["", "Bhaktapur", "2", "Bhaktapur", "", "Bagmati Pradesh", ""]
        );
    }

    #[test]
    fn reads_the_old_zone_instead_of_a_province() {
        // Older cards: `<name> - <ward>, <district>, <zone>`.
        assert_eq!(
            parts("Ghurkauli - 07, Sarlahi, Janakpur, Nepal"),
            ["", "Ghurkauli", "07", "Sarlahi", "Janakpur", "", "Nepal"]
        );
        assert_eq!(
            parts("Ghurkauli - 07, Sarlahi, Janakpur Zone"),
            ["", "Ghurkauli", "07", "Sarlahi", "Janakpur Zone", "", ""]
        );
        // Too few parts to be district + zone: it is the district.
        assert_eq!(parts("Ghurkauli - 07, Janakpur")[3], "Janakpur");
    }

    #[test]
    fn tolerates_a_misread_province() {
        assert_eq!(parts("Prativa Chowk - 10, Morang, Koshl, Nepal")[3..6], ["Morang", "", "Koshl"]);
    }

    #[test]
    fn a_short_or_empty_address_does_not_panic() {
        assert_eq!(parts(""), <[String; 7]>::default());
        assert_eq!(parts("Nepal")[6], "Nepal");
        assert_eq!(parts("Biratnagar")[1], "Biratnagar");
    }

    #[test]
    fn recovers_dates_with_unreadable_labels() {
        let lines = vec![
            line("D.1.X 12-06-1998", [0, 0, 300, 40]),
            line("D.Q.Z 30-06-2022", [0, 50, 300, 90]),
            line("D.9.9 29-06-2027", [0, 100, 300, 140]),
        ];
        let doc = parse_licence(&lines);
        assert_eq!(doc.date_of_birth, "12-06-1998");
        assert_eq!(doc.date_of_issue, "30-06-2022");
        assert_eq!(doc.date_of_expiry, "29-06-2027");
    }

    #[test]
    fn a_dashed_citizenship_number_is_not_a_licence_number() {
        let lines = vec![line("Citizenship No.: 05-01-73-01014", [0, 0, 600, 40])];
        let doc = parse_licence(&lines);
        assert_eq!(doc.licence_number, "");
        assert_eq!(doc.citizenship_number, "05-01-73-01014");
        assert!(!doc.is_driving_licence);
    }

    #[test]
    fn rejects_impossible_dates() {
        let lines = vec![line("D.O.B.: 45-13-1998", [0, 0, 300, 40])];
        assert_eq!(parse_licence(&lines).date_of_birth, "");
    }

    #[test]
    fn blood_group_variants() {
        for (raw, expected) in [("B+", "B+"), ("8+", "B+"), ("O-", "O-"), ("0 -", "O-"), ("AB+", "AB+"), ("A POS", "A+")] {
            assert_eq!(normalize_blood_group(raw).as_deref(), Some(expected), "{raw}");
        }
        for raw in ["A", "C+", "", "+", "NEPAL"] {
            assert_eq!(normalize_blood_group(raw), None, "{raw}");
        }
    }

    #[test]
    fn empty_page_yields_empty_document() {
        assert_eq!(parse_licence(&[]), LicenceDocument::default());
    }
}
