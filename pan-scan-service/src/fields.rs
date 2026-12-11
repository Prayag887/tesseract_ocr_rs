//! Field extraction for the Nepali PAN card (स्थायी लेखा नम्बर परिचय).
//!
//! The card exists in two printings, English and Nepali, and a page may show
//! either one or both (the Inland Revenue app shows both stacked). So labels
//! are recognised in *both* scripts, each field is read from whichever
//! printing is present, and when both are present they are compared:
//!
//! * numbers and dates (`PAN`, date of birth, issue date, ID number) are
//!   normalised to ASCII digits and `YYYY-MM-DD` (Bikram Sambat), and the
//!   Latin printing wins over the Devanagari one because the recognizer reads
//!   Latin digits more reliably. Disagreement is reported in
//!   `script_mismatch`, not hidden.
//! * name and address are English text. With only the Nepali printing they
//!   are transliterated/translated, and `english_from_nepali` says so.
//! * the issuing office is printed in Nepali on *both* printings.
//!
//! Label and value are usually separate boxes; a value is the box to the
//! label's right, or, for the issue date and office, the box directly below.

use std::cmp::Ordering;
use std::sync::LazyLock;

use regex::Regex;
use serde::Serialize;

use crate::translit::{translate_place, transliterate_name};

#[derive(Debug, PartialEq, Clone)]
pub struct OcrLine {
    pub text: String,
    pub confidence: f32,
    pub polygon: [[i32; 2]; 4],
}

#[derive(Debug, Serialize, Default, PartialEq, Clone)]
pub struct PanDocument {
    /// `false` when nothing on the page looks like a PAN card.
    pub is_pan_card: bool,
    /// Which printings were found: `en` and/or `ne`.
    pub languages: Vec<String>,
    /// 9 digits, ASCII.
    pub pan_number: String,
    /// `false` when `pan_number` is not 9 digits: it was misread.
    pub pan_number_valid: bool,
    /// As printed on the English card; transliterated from the Nepali card
    /// when that is the only one (see `english_from_nepali`).
    pub name: String,
    pub address: String,
    /// `YYYY-MM-DD`, Bikram Sambat.
    pub date_of_birth: String,
    /// The citizenship / ID number, e.g. `04-02-73-02736`.
    pub id_number: String,
    /// `YYYY-MM-DD`, Bikram Sambat.
    pub issued_date: String,
    /// The issuing office in English (translated from the Nepali print).
    pub organization: String,
    /// `true` when `name`/`address` had to be transliterated from Nepali
    /// because there was no English printing to read them from.
    pub english_from_nepali: bool,
    /// Fields read from both printings that disagree, e.g. `["id_number"]`.
    /// The returned value is the Latin one; a person should look.
    pub script_mismatch: Vec<String>,
    /// The Devanagari as printed.
    pub nepali: PanNepali,
}

#[derive(Debug, Serialize, Default, PartialEq, Clone)]
pub struct PanNepali {
    pub name: String,
    pub address: String,
    pub organization: String,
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
enum Script {
    English,
    Nepali,
}

#[derive(Clone, Copy, PartialEq, Debug)]
enum Label {
    Pan,
    Name,
    Address,
    Dob,
    IdNo,
    Issued,
    Organization,
}

fn re(pattern: &str) -> Regex {
    Regex::new(pattern).expect("static regex is valid")
}

static ENGLISH_LABELS: LazyLock<Vec<(Regex, Label)>> = LazyLock::new(|| {
    vec![
        (re(r"(?i)^pan\b[\W_]*(.*)$"), Label::Pan),
        (re(r"(?i)^name\b[\W_]*(.*)$"), Label::Name),
        (re(r"(?i)^address\b[\W_]*(.*)$"), Label::Address),
        (re(r"(?i)^date\s*of\s*birth[\W_]*(.*)$"), Label::Dob),
        (re(r"(?i)^id\s*no\b[\W_]*(.*)$"), Label::IdNo),
        (re(r"(?i)^issued\s*date[\W_]*(.*)$"), Label::Issued),
        (re(r"(?i)^organi[sz]ation[\W_]*(.*)$"), Label::Organization),
    ]
});

static DATE_RE: LazyLock<Regex> =
    LazyLock::new(|| re(r"(\d{4})\s*[.\-/]\s*(\d{1,2})\s*[.\-/]\s*(\d{1,2})"));
/// A date whose separators were all dropped: `20790704`. Only accepted when
/// the box holds nothing else, so digits of an unrelated number never match.
static COMPACT_DATE_RE: LazyLock<Regex> =
    LazyLock::new(|| re(r"^\s*(\d{4})\D?(\d{2})\D?(\d{2})\s*$"));
static ID_RE: LazyLock<Regex> = LazyLock::new(|| re(r"\d{1,2}\s*-\s*\d{2}\s*-\s*\d{2}\s*-\s*\d{3,6}"));

fn ascii_digits(text: &str) -> String {
    text.chars()
        .map(|c| match c {
            '०'..='९' => char::from(b'0' + (c as u32 - '०' as u32) as u8),
            other => other,
        })
        .collect()
}

/// Strips vowel signs, virama, nasal marks and joiners: the recognizer
/// garbles those far more often than the consonants. See the voter ID
/// service for the longer explanation.
fn skeleton(text: &str) -> String {
    text.chars()
        .filter(|c| {
            !matches!(c,
                '\u{0900}'..='\u{0903}'
                | '\u{093A}'..='\u{094F}'
                | '\u{0951}'..='\u{0957}'
                | '\u{0962}' | '\u{0963}'
                | '\u{200C}' | '\u{200D}')
        })
        .collect()
}

fn is_colon(c: char) -> bool {
    // The recognizer reads the printed colon as `:` or as a visarga `ः`.
    matches!(c, ':' | 'ः' | '：')
}

fn trim_noise(text: &str) -> String {
    text.trim_matches(|c: char| c.is_whitespace() || ":;,_|~.".contains(c) || is_colon(c))
        .to_owned()
}

/// The label part of a Nepali line: before the first colon, or else the first
/// word (`स्था.ले.न. १३४८६१११५` has no colon at all), and the value after it.
fn split_nepali(text: &str) -> (String, String) {
    if let Some(idx) = text.find(is_colon) {
        let colon_len = text[idx..].chars().next().map_or(1, char::len_utf8);
        return (text[..idx].to_owned(), text[idx + colon_len..].to_owned());
    }
    match text.trim().split_once(char::is_whitespace) {
        Some((label, rest)) => (label.to_owned(), rest.to_owned()),
        None => (text.to_owned(), String::new()),
    }
}

fn classify_nepali(text: &str) -> Option<(Label, String)> {
    let (zone, rest) = split_nepali(text);
    let compact: String = skeleton(&zone)
        .chars()
        .filter(|c| ('\u{0900}'..='\u{097F}').contains(c) && !matches!(c, '.' | '।'))
        .collect();
    let label = if compact.starts_with("सथ") && compact.contains("लन") {
        Label::Pan // स्था.ले.नं.
    } else if compact == "नम" {
        Label::Name // नाम
    } else if compact.contains("ठगन") {
        Label::Address // ठेगाना
    } else if compact.starts_with("जनम") {
        Label::Dob // जन्म मिति
    } else if compact.starts_with("जर") && compact.contains("मत") {
        Label::Issued // जारी मिति
    } else if compact.starts_with("परचय") {
        Label::IdNo // परिचय पत्र. न
    } else if compact.starts_with("ससथ") {
        Label::Organization // संस्था
    } else {
        return None;
    };
    Some((label, rest))
}

fn classify(text: &str) -> Option<(Script, Label, String)> {
    let text = text.trim();
    for (pattern, label) in ENGLISH_LABELS.iter() {
        if let Some(captures) = pattern.captures(text) {
            return Some((Script::English, *label, captures[1].to_owned()));
        }
    }
    classify_nepali(text).map(|(label, rest)| (Script::Nepali, label, rest))
}

struct Entry {
    script: Script,
    label: Label,
    rest: String,
}

struct Page<'a> {
    lines: &'a [OcrLine],
    entries: Vec<Option<Entry>>,
}

impl<'a> Page<'a> {
    fn new(lines: &'a [OcrLine]) -> Self {
        let entries = lines
            .iter()
            .map(|line| {
                classify(&line.text).map(|(script, label, rest)| Entry { script, label, rest })
            })
            .collect();
        Self { lines, entries }
    }

    fn index(&self, script: Script, label: Label) -> Option<usize> {
        self.entries.iter().position(|entry| {
            entry.as_ref().is_some_and(|e| e.script == script && e.label == label)
        })
    }

    fn has_script(&self, script: Script) -> bool {
        self.entries.iter().flatten().any(|e| e.script == script)
    }

    /// The nearest unlabelled box to the right of `idx` on the same row.
    fn right_of(&self, idx: usize) -> Option<usize> {
        let a = self.lines[idx].bbox();
        self.lines
            .iter()
            .enumerate()
            .filter(|(j, _)| *j != idx && self.entries[*j].is_none())
            .filter_map(|(j, line)| {
                let b = line.bbox();
                let overlap = (a.b.min(b.b) - a.t.max(b.t)) as f32;
                let min_height = a.h().min(b.h()) as f32;
                if overlap / min_height < 0.4 || b.l < a.l + a.w() / 2 {
                    return None;
                }
                let gap = (b.l - a.r).max(0);
                (gap <= 8 * a.h()).then_some((gap, j))
            })
            .min_by_key(|(gap, _)| *gap)
            .map(|(_, j)| j)
    }

    /// The nearest unlabelled box directly below `idx`: the issue date and
    /// the office are printed under their label, not beside it.
    fn below(&self, idx: usize) -> Option<usize> {
        let a = self.lines[idx].bbox();
        self.lines
            .iter()
            .enumerate()
            .filter(|(j, _)| *j != idx && self.entries[*j].is_none())
            .filter_map(|(j, line)| {
                let b = line.bbox();
                let gap = b.t - a.b;
                let shared = (a.r.min(b.r) - a.l.max(b.l)) as f32;
                let near = gap >= -(a.h() / 3) && gap <= a.h() * 3 / 2;
                (near && shared / a.w() as f32 >= 0.3).then_some((gap.abs(), j))
            })
            .min_by_key(|(gap, _)| *gap)
            .map(|(_, j)| j)
    }

    /// Text that may hold the value of a label, nearest first: what follows
    /// the label on its own line, the box to its right, the box below.
    fn candidates(&self, script: Script, label: Label) -> Vec<(String, f32)> {
        let Some(idx) = self.index(script, label) else {
            return Vec::new();
        };
        let mut out = Vec::new();
        let own = self.entries[idx].as_ref().map_or("", |e| e.rest.as_str());
        if !trim_noise(own).is_empty() {
            out.push((own.to_owned(), self.lines[idx].confidence));
        }
        for neighbour in [self.right_of(idx), self.below(idx)].into_iter().flatten() {
            out.push((self.lines[neighbour].text.clone(), self.lines[neighbour].confidence));
        }
        out
    }

    /// Free text (name, address): same line, or the box to the right.
    fn text(&self, script: Script, label: Label) -> Option<(String, f32)> {
        let idx = self.index(script, label)?;
        let own = self.entries[idx].as_ref().map_or("", |e| e.rest.as_str());
        if !trim_noise(own).is_empty() {
            return Some((trim_noise(own), self.lines[idx].confidence));
        }
        let right = self.right_of(idx)?;
        Some((trim_noise(&self.lines[right].text), self.lines[right].confidence))
    }

    /// The issuing office: under its label on a card, so below is tried first.
    fn organization(&self, script: Script) -> Option<(String, f32)> {
        let idx = self.index(script, Label::Organization)?;
        let own = self.entries[idx].as_ref().map_or("", |e| e.rest.as_str());
        if !trim_noise(own).is_empty() {
            return Some((trim_noise(own), self.lines[idx].confidence));
        }
        let found = self.below(idx).or_else(|| self.right_of(idx))?;
        Some((trim_noise(&self.lines[found].text), self.lines[found].confidence))
    }

    fn pan(&self, script: Script) -> Option<String> {
        self.candidates(script, Label::Pan).iter().find_map(|(text, _)| {
            let digits: String =
                ascii_digits(text).chars().filter(char::is_ascii_digit).collect();
            (digits.len() >= 8 && digits.len() <= 10).then_some(digits)
        })
    }

    fn date(&self, script: Script, label: Label) -> Option<String> {
        self.candidates(script, label)
            .iter()
            .find_map(|(text, _)| parse_date(&ascii_digits(text)))
    }

    fn id_number(&self, script: Script) -> Option<String> {
        self.candidates(script, Label::IdNo).iter().find_map(|(text, _)| {
            let text = ascii_digits(text);
            ID_RE.find(&text).map(|found| found.as_str().split_whitespace().collect::<String>())
        })
    }

    fn mentions_pan_card(&self) -> bool {
        self.lines.iter().any(|line| {
            let upper = line.text.to_uppercase();
            let compact: String = skeleton(&line.text).split_whitespace().collect();
            upper.contains("PERMANENT ACCOUNT")
                || upper.contains("INLAND REVENUE")
                || compact.contains("सथयलखनमबर") // स्थायी लेखा नम्बर
        })
    }
}

/// `YYYY.MM.DD` -> `YYYY-MM-DD`. The recognizer reads a printed `१` as `९`,
/// which makes some dates impossible (`९३` as a day); only then is one
/// digit repaired.
fn parse_date(text: &str) -> Option<String> {
    let captures = DATE_RE.captures(text).or_else(|| COMPACT_DATE_RE.captures(text))?;
    let (year, month, day) = (&captures[1], &captures[2], &captures[3]);
    let valid = |m: &str, d: &str| {
        matches!(m.parse::<u32>(), Ok(1..=12)) && matches!(d.parse::<u32>(), Ok(1..=32))
    };
    let format = |m: &str, d: &str| format!("{year}-{m:0>2}-{d:0>2}");
    if valid(month, day) {
        return Some(format(month, day));
    }
    let swap_nines = |text: &str| -> Vec<String> {
        text.char_indices()
            .filter(|(_, c)| *c == '9')
            .map(|(i, _)| format!("{}1{}", &text[..i], &text[i + 1..]))
            .collect()
    };
    swap_nines(day)
        .into_iter()
        .find(|d| valid(month, d))
        .map(|d| format(month, &d))
        .or_else(|| {
            swap_nines(month)
                .into_iter()
                .find(|m| valid(m, day))
                .map(|m| format(&m, day))
        })
}

/// Picks the Latin reading, falling back to the Devanagari one, and records
/// a disagreement. `valid` prefers a reading that passes a sanity check.
fn merge(
    field: &'static str,
    english: Option<String>,
    nepali: Option<String>,
    mismatches: &mut Vec<String>,
    valid: impl Fn(&str) -> bool,
) -> String {
    match (english, nepali) {
        (Some(en), Some(ne)) => {
            if en != ne {
                mismatches.push(field.to_owned());
            }
            if valid(&en) || !valid(&ne) { en } else { ne }
        }
        (Some(value), None) | (None, Some(value)) => value,
        (None, None) => String::new(),
    }
}

pub fn parse_pan(lines: &[OcrLine]) -> PanDocument {
    use Label::*;
    use Script::{English, Nepali};
    let page = Page::new(lines);
    let mut script_mismatch = Vec::new();

    let pan_number = merge(
        "pan_number",
        page.pan(English),
        page.pan(Nepali),
        &mut script_mismatch,
        |digits| digits.len() == 9,
    );
    let date_of_birth = merge(
        "date_of_birth",
        page.date(English, Dob),
        page.date(Nepali, Dob),
        &mut script_mismatch,
        |_| true,
    );
    let issued_date = merge(
        "issued_date",
        page.date(English, Issued),
        page.date(Nepali, Issued),
        &mut script_mismatch,
        |_| true,
    );
    let id_number = merge(
        "id_number",
        page.id_number(English),
        page.id_number(Nepali),
        &mut script_mismatch,
        |_| true,
    );

    let english_name = page.text(English, Name).map(|(text, _)| text);
    let english_address = page.text(English, Address).map(|(text, _)| text);
    let nepali_name = page.text(Nepali, Name).map(|(text, _)| text).unwrap_or_default();
    let nepali_address = page.text(Nepali, Address).map(|(text, _)| text).unwrap_or_default();
    // The office is Nepali on both printings; keep the more confident read.
    let organization_ne = [page.organization(English), page.organization(Nepali)]
        .into_iter()
        .flatten()
        .filter(|(text, _)| !text.is_empty())
        .max_by(|a, b| a.1.total_cmp(&b.1))
        .map(|(text, _)| text)
        .unwrap_or_default();

    let english_from_nepali = (english_name.is_none() && !nepali_name.is_empty())
        || (english_address.is_none() && !nepali_address.is_empty());
    let name = english_name.unwrap_or_else(|| transliterate_name(&nepali_name));
    let address = english_address.unwrap_or_else(|| translate_place(&nepali_address));

    let mut languages = Vec::new();
    if page.has_script(English) {
        languages.push("en".to_owned());
    }
    if page.has_script(Nepali) {
        languages.push("ne".to_owned());
    }

    PanDocument {
        is_pan_card: !pan_number.is_empty() || page.mentions_pan_card(),
        languages,
        pan_number_valid: pan_number.len() == 9,
        pan_number,
        name,
        address,
        date_of_birth,
        id_number,
        issued_date,
        organization: translate_place(&organization_ne),
        english_from_nepali,
        script_mismatch,
        nepali: PanNepali {
            name: nepali_name,
            address: nepali_address,
            organization: organization_ne,
        },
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

    /// The English card of the sample screenshot, as the recognizer reads it
    /// (boxes in reading order of the detector, not of the card).
    fn english_card() -> Vec<OcrLine> {
        vec![
            line("Government of Nepal", [305, 325, 525, 347]),
            line("Inland Revenue Department", [270, 352, 562, 376]),
            line("Permanent Account Number Card", [233, 405, 599, 432]),
            line("PAN: 134861115", [36, 500, 184, 524]),
            line("Name : PRAJUL KHATIWADA", [36, 548, 322, 572]),
            line("Kamal-3 Jhapa", [127, 577, 298, 601]),
            line("Address:", [36, 579, 118, 602]),
            line("2057.01.03", [170, 607, 275, 631]),
            line("Date Of Birth:", [36, 609, 160, 633]),
            line("issued Date", [533, 615, 656, 637]),
            line("ID No: 04-02-73-02736", [36, 637, 273, 661]),
            line("2079.07.04", [533, 641, 654, 666]),
            line("Organization:", [530, 673, 659, 695]),
            line("आन्तरिक राजस्व कार्यालय विराटनगर", [320, 698, 686, 725]),
        ]
    }

    fn nepali_card() -> Vec<OcrLine> {
        vec![
            line("नेपाल सरकार", [356, 820, 478, 842]),
            line("आन्तरिक राजस्व विभाग", [313, 848, 520, 872]),
            line("स्थायी लेखा नम्बर परिचय", [290, 903, 541, 930]),
            line("स्था.ले.न. १३४८६१११५", [36, 990, 217, 1014]),
            line("नाम: प्रजुल खतिवडा", [36, 1043, 217, 1067]),
            line("ठेगाना: कमल-३ झापा", [36, 1075, 220, 1100]),
            line("जन्म मिति: २०५७.०१.०३", [36, 1108, 240, 1135]),
            line("परिचय पत्र. न: ०४-०२-७३-०२७३६", [36, 1143, 318, 1170]),
            line("जारटी मितिः", [543, 1112, 629, 1135]),
            line("२०७९.०७.०४", [542, 1143, 646, 1163]),
            line("संस्था:", [570, 1172, 620, 1195]),
            line("आन्तरिक राजस्व कायलिय विटाटनगर", [320, 1198, 686, 1226]),
        ]
    }

    fn both_cards() -> Vec<OcrLine> {
        let mut lines = english_card();
        lines.extend(nepali_card());
        lines
    }

    #[test]
    fn parses_a_page_with_both_printings() {
        let doc = parse_pan(&both_cards());
        assert!(doc.is_pan_card);
        assert_eq!(doc.languages, ["en", "ne"]);
        assert_eq!(doc.pan_number, "134861115");
        assert!(doc.pan_number_valid);
        assert_eq!(doc.name, "PRAJUL KHATIWADA");
        assert_eq!(doc.address, "Kamal-3 Jhapa");
        assert_eq!(doc.date_of_birth, "2057-01-03");
        assert_eq!(doc.id_number, "04-02-73-02736");
        assert_eq!(doc.issued_date, "2079-07-04");
        assert_eq!(doc.organization, "Inland Revenue Office Biratnagar");
        assert!(!doc.english_from_nepali);
        assert!(doc.script_mismatch.is_empty(), "{:?}", doc.script_mismatch);
        assert_eq!(doc.nepali.name, "प्रजुल खतिवडा");
        assert_eq!(doc.nepali.address, "कमल-३ झापा");
        assert!(doc.nepali.organization.starts_with("आन्तरिक राजस्व"));
    }

    #[test]
    fn parses_an_english_only_card() {
        let doc = parse_pan(&english_card());
        assert_eq!(doc.languages, ["en"]);
        assert_eq!(doc.pan_number, "134861115");
        assert_eq!(doc.name, "PRAJUL KHATIWADA");
        assert_eq!(doc.date_of_birth, "2057-01-03");
        assert_eq!(doc.issued_date, "2079-07-04");
        assert_eq!(doc.id_number, "04-02-73-02736");
        assert_eq!(doc.organization, "Inland Revenue Office Biratnagar");
        assert!(!doc.english_from_nepali);
        assert_eq!(doc.nepali.name, "");
    }

    #[test]
    fn parses_a_nepali_only_card_and_says_the_english_is_transliterated() {
        let doc = parse_pan(&nepali_card());
        assert!(doc.is_pan_card);
        assert_eq!(doc.languages, ["ne"]);
        assert_eq!(doc.pan_number, "134861115");
        assert_eq!(doc.date_of_birth, "2057-01-03");
        assert_eq!(doc.issued_date, "2079-07-04");
        assert_eq!(doc.id_number, "04-02-73-02736");
        assert_eq!(doc.name, "Prajul Khatiwada");
        assert_eq!(doc.address, "Kamal-3 Jhapa");
        assert!(doc.english_from_nepali);
        assert_eq!(doc.organization, "Inland Revenue Office Biratnagar");
        assert_eq!(doc.nepali.name, "प्रजुल खतिवडा");
    }

    #[test]
    fn reports_when_the_two_printings_disagree() {
        let mut lines = both_cards();
        // Recognizer misread on the Nepali card: ...२७३६ -> ...२७३९.
        lines.retain(|l| !l.text.starts_with("परिचय"));
        lines.push(line("परिचय पत्र. न: ०४-०२-७३-०२७३९", [36, 1143, 318, 1170]));
        let doc = parse_pan(&lines);
        assert_eq!(doc.id_number, "04-02-73-02736", "the Latin reading wins");
        assert_eq!(doc.script_mismatch, ["id_number"]);
    }

    #[test]
    fn prefers_the_nine_digit_pan_when_one_reading_is_short() {
        let mut lines = both_cards();
        lines.retain(|l| !l.text.starts_with("PAN"));
        lines.push(line("PAN: 13486111", [36, 500, 184, 524]));
        let doc = parse_pan(&lines);
        assert_eq!(doc.pan_number, "134861115");
        assert!(doc.pan_number_valid);
        assert_eq!(doc.script_mismatch, ["pan_number"]);
    }

    #[test]
    fn repairs_an_impossible_date_only() {
        assert_eq!(parse_date("2057.01.03").as_deref(), Some("2057-01-03"));
        assert_eq!(parse_date("2057.09.93").as_deref(), Some("2057-09-13"));
        assert_eq!(parse_date("2057.13.20"), None);
        assert_eq!(parse_date("2057.09.45"), None);
        assert_eq!(parse_date("no date"), None);
        // The recognizer sometimes drops every dot: २०७९.०७.०४ -> २०७९०७०४.
        assert_eq!(parse_date("20790704").as_deref(), Some("2079-07-04"));
        assert_eq!(parse_date("2079 0704").as_deref(), Some("2079-07-04"));
        // ...but never lifts a date out of a longer number.
        assert_eq!(parse_date("1234567890"), None);
        assert_eq!(parse_date("PAN 20790704"), None);
    }

    #[test]
    fn a_short_pan_is_flagged_not_hidden() {
        let lines = vec![
            line("Permanent Account Number Card", [0, 0, 300, 30]),
            line("PAN: 1348611", [0, 40, 200, 70]),
        ];
        let doc = parse_pan(&lines);
        assert!(doc.is_pan_card);
        assert_eq!(doc.pan_number, "");
        assert!(!doc.pan_number_valid);
    }

    #[test]
    fn a_page_that_is_not_a_pan_card_is_flagged() {
        let doc = parse_pan(&[line("GOVERNMENT OF NEPAL", [0, 0, 300, 30])]);
        assert!(!doc.is_pan_card);
        assert_eq!(parse_pan(&[]), PanDocument::default());
    }
}
