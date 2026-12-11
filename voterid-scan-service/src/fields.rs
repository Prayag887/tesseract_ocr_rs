//! Field extraction for the Nepali voter ID card (मतदाता परिचय-पत्र).
//!
//! Deterministic and model-free, like the other services. Every field is a
//! Devanagari `label : value` pair, usually on one OCR line; the date-of-birth
//! line carries two pairs (`जन्म मिति : … लिङ्ग : …`). When the detector splits
//! a pair into two boxes, the value is taken from the box to the right.
//!
//! Labels are matched on their *skeleton*: the text with every vowel sign
//! (matra), virama and nasal mark removed. The recognizer drops and swaps
//! those marks constantly (`बाबु` is read `वावु`, `पत्नीको` loses its `न`),
//! but it rarely misses the consonants, so `मतदाता नम्बर` is `मतदत नमबर`
//! whichever way it was misread.
//!
//! Numbers come out as ASCII digits (`२५३९९०६` -> `2539906`); names, places and
//! the polling station stay in the Devanagari printed on the card.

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

/// Fields not found are empty strings, so the response shape is stable.
#[derive(Debug, Serialize, Default, PartialEq, Clone)]
pub struct VoterIdDocument {
    /// `false` when nothing on the page looks like a voter ID card.
    pub is_voter_id: bool,
    /// मतदाता नम्बर
    pub voter_number: String,
    /// क्र.सं. (serial number on the card)
    pub serial_number: String,
    /// नामथर: given name and surname together, as printed.
    pub name: String,
    /// `YYYY-MM-DD` in the Bikram Sambat calendar, as printed on the card.
    pub date_of_birth: String,
    /// `true` when the printed date was impossible as read (the recognizer
    /// confuses `१` and `९`) and one digit was repaired. Worth a human look.
    pub date_of_birth_corrected: bool,
    /// पुरुष / महिला / अन्य, as printed.
    pub gender: String,
    /// `Male`, `Female` or `Other`.
    pub gender_en: String,
    /// ना.प्र.नं (citizenship number)
    pub citizenship_number: String,
    /// जिल्ला printed next to the citizenship number.
    pub citizenship_district: String,
    pub father_name: String,
    pub mother_name: String,
    /// पति/पत्नीको नाम
    pub spouse_name: String,
    /// ठेगाना, as printed.
    pub address: String,
    /// Anything printed before the municipality, when present.
    pub tole: String,
    /// The local level as printed, e.g. `दक्षिणकाली नगरपालिका`.
    pub municipality: String,
    pub ward: String,
    pub district: String,
    /// मतदान स्थल
    pub polling_station: String,
    /// The Devanagari fields above, in English letters.
    pub english: VoterIdEnglish,
}

/// English rendering of the Devanagari fields. Names are *transliterated*
/// (`दिपक` -> `Dipak`, an approximation, not the person's own spelling);
/// places and terms are *translated* from a dictionary where one exists
/// (`नगरपालिका` -> `Municipality`) and transliterated otherwise.
#[derive(Debug, Serialize, Default, PartialEq, Clone)]
pub struct VoterIdEnglish {
    pub name: String,
    pub father_name: String,
    pub mother_name: String,
    pub spouse_name: String,
    pub citizenship_district: String,
    pub address: String,
    pub tole: String,
    pub municipality: String,
    pub district: String,
    pub polling_station: String,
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
enum Label {
    Voter,
    Serial,
    Name,
    Dob,
    Citizenship,
    Parents,
    Spouse,
    Address,
    Polling,
}

fn re(pattern: &str) -> Regex {
    Regex::new(pattern).expect("static regex is valid")
}

static DATE_RE: LazyLock<Regex> =
    LazyLock::new(|| re(r"(\d{4})\s*[-/.]\s*(\d{1,2})\s*[-/.]\s*(\d{1,2})"));
static SERIAL_LABEL_RE: LazyLock<Regex> = LazyLock::new(|| re(r"^क?\W*र?\W*स\W*$"));

fn ascii_digits(text: &str) -> String {
    text.chars()
        .map(|c| match c {
            '०'..='९' => char::from(b'0' + (c as u32 - '०' as u32) as u8),
            other => other,
        })
        .collect()
}

/// Strips vowel signs, virama, nasal marks and joiners (see module docs).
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

fn classify_label(label: &str) -> Option<Label> {
    let compact: String = skeleton(label).split_whitespace().collect();
    if compact.contains("जलल") {
        Some(Label::Citizenship)
    } else if compact.contains("आमक") {
        Some(Label::Parents)
    } else if compact.contains("मतदतनमबर") {
        Some(Label::Voter)
    } else if compact.contains("मतदनसथल") {
        Some(Label::Polling)
    } else if compact.starts_with("नमथर") {
        Some(Label::Name)
    } else if compact.contains("जनममत") {
        Some(Label::Dob)
    } else if compact.contains("ठगन") {
        Some(Label::Address)
    } else if compact.starts_with("पत") && compact.contains("नम") {
        Some(Label::Spouse)
    } else if SERIAL_LABEL_RE.is_match(&compact) {
        Some(Label::Serial)
    } else {
        None
    }
}

fn is_colon(c: char) -> bool {
    // The recognizer reads the printed colon as `:` or as a visarga `ः`.
    matches!(c, ':' | 'ः' | '：')
}

fn trim_noise(text: &str) -> String {
    text.trim_matches(|c: char| c.is_whitespace() || ":;,_|~.-/".contains(c) || is_colon(c))
        .to_owned()
}

struct Entry {
    label: Label,
    /// Text after the label's colon, up to the next colon (or end of line).
    value: String,
    /// Text after the second colon, for the date-of-birth line.
    extra: String,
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
                let mut segments = line.text.split(is_colon);
                let label = classify_label(segments.next()?)?;
                Some(Entry {
                    label,
                    value: segments.next().unwrap_or("").to_owned(),
                    extra: segments.collect::<Vec<_>>().join(":"),
                })
            })
            .collect();
        Self { lines, entries }
    }

    fn entry_index(&self, wanted: Label) -> Option<usize> {
        self.entries
            .iter()
            .position(|entry| entry.as_ref().is_some_and(|e| e.label == wanted))
    }

    /// The nearest unlabelled line to the right of `idx` on the same row.
    fn right_neighbour(&self, idx: usize) -> Option<usize> {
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
                (gap <= 6 * a.h()).then_some((gap, j))
            })
            .min_by_key(|(gap, _)| *gap)
            .map(|(_, j)| j)
    }

    /// The raw value for `label`: after its colon, or from the box to its
    /// right when the pair was split. Empty when the card has none.
    fn raw(&self, label: Label) -> String {
        let Some(idx) = self.entry_index(label) else {
            return String::new();
        };
        let own = self.entries[idx].as_ref().map_or("", |e| e.value.as_str());
        if !trim_noise(own).is_empty() {
            return own.to_owned();
        }
        self.right_neighbour(idx)
            .map(|j| self.lines[j].text.clone())
            .unwrap_or_default()
    }

    fn text(&self, label: Label) -> String {
        trim_noise(&self.raw(label))
    }

    fn number(&self, label: Label) -> String {
        let digits: String = ascii_digits(&self.raw(label))
            .chars()
            .filter(char::is_ascii_digit)
            .collect();
        if digits.len() >= 2 { digits } else { String::new() }
    }

    /// `(date, corrected)`.
    fn date_of_birth(&self) -> (String, bool) {
        let raw = ascii_digits(&self.raw(Label::Dob));
        let Some(captures) = DATE_RE.captures(&raw) else {
            return (String::new(), false);
        };
        let (year, month, day) = (&captures[1], &captures[2], &captures[3]);
        let valid = |m: &str, d: &str| {
            matches!(m.parse::<u32>(), Ok(1..=12)) && matches!(d.parse::<u32>(), Ok(1..=32))
        };
        let format = |m: &str, d: &str| format!("{year}-{m:0>2}-{d:0>2}");
        if valid(month, day) {
            return (format(month, day), false);
        }
        // The recognizer reads a printed `१` as `९` ("१३" -> "९३"), which
        // makes the date impossible. Repair a single digit, only then.
        let swap_nines = |text: &str| -> Vec<String> {
            text.char_indices()
                .filter(|(_, c)| *c == '9')
                .map(|(i, _)| format!("{}1{}", &text[..i], &text[i + 1..]))
                .collect()
        };
        for fixed_day in swap_nines(day) {
            if valid(month, &fixed_day) {
                return (format(month, &fixed_day), true);
            }
        }
        for fixed_month in swap_nines(month) {
            if valid(&fixed_month, day) {
                return (format(&fixed_month, day), true);
            }
        }
        (String::new(), false)
    }

    /// Gender is the value of the second pair on the date-of-birth line.
    fn gender(&self) -> (String, String) {
        let Some(idx) = self.entry_index(Label::Dob) else {
            return Default::default();
        };
        let extra = self.entries[idx].as_ref().map_or("", |e| e.extra.as_str());
        let key: String = skeleton(extra).split_whitespace().collect();
        let (printed, english) = if key.contains("परष") {
            ("पुरुष", "Male")
        } else if key.contains("महल") {
            ("महिला", "Female")
        } else if key.contains("अनय") {
            ("अन्य", "Other")
        } else {
            return (trim_noise(extra), String::new());
        };
        (printed.to_owned(), english.to_owned())
    }

    /// `38600 / काठमाण्डौ` -> number and district.
    fn citizenship(&self) -> (String, String) {
        let raw = self.raw(Label::Citizenship);
        let (number, district) = raw.split_once('/').unwrap_or((raw.as_str(), ""));
        let number: String = ascii_digits(number)
            .chars()
            .filter(|c| c.is_ascii_digit() || *c == '-')
            .collect();
        (trim_noise(&number), trim_noise(district))
    }

    /// `पिता / माता`: father and mother share one line.
    fn parents(&self) -> (String, String) {
        let raw = self.raw(Label::Parents);
        let (father, mother) = raw.split_once('/').unwrap_or((raw.as_str(), ""));
        (trim_noise(father), trim_noise(mother))
    }

    fn mentions_voter_id(&self) -> bool {
        self.lines.iter().any(|line| {
            let key: String = skeleton(&line.text).split_whitespace().collect();
            key.contains("मतदतपरचय") || line.text.to_uppercase().contains("COMMISSION")
        })
    }
}

/// `[tole,] municipality-ward, district`, from the end.
fn split_address(address: &str) -> (String, String, String, String) {
    let mut parts: Vec<&str> = address
        .split(',')
        .map(str::trim)
        .filter(|part| !part.is_empty())
        .collect();
    let district = if parts.len() > 1 {
        parts.pop().unwrap_or_default().to_owned()
    } else {
        String::new()
    };
    let (mut municipality, mut ward) = (String::new(), String::new());
    if let Some(local) = parts.pop() {
        let local_ascii = ascii_digits(local);
        match local_ascii.rsplit_once(['-', '–']) {
            Some((_, digits)) if !digits.trim().is_empty() && digits.trim().chars().all(|c| c.is_ascii_digit()) => {
                ward = digits.trim().to_owned();
                // Cut the original text, not the ASCII-converted copy.
                let cut = local.rfind(['-', '–']).unwrap_or(local.len());
                municipality = local[..cut].trim().to_owned();
            }
            _ => municipality = local.to_owned(),
        }
    }
    (parts.join(", "), municipality, ward, district)
}

pub fn parse_voter_id(lines: &[OcrLine]) -> VoterIdDocument {
    let page = Page::new(lines);
    let (date_of_birth, date_of_birth_corrected) = page.date_of_birth();
    let (gender, gender_en) = page.gender();
    let (citizenship_number, citizenship_district) = page.citizenship();
    let (father_name, mother_name) = page.parents();
    let address = page.text(Label::Address);
    let (tole, municipality, ward, district) = split_address(&address);
    let voter_number = page.number(Label::Voter);
    let name = page.text(Label::Name);
    let spouse_name = page.text(Label::Spouse);
    let polling_station = page.text(Label::Polling);

    let english = VoterIdEnglish {
        name: transliterate_name(&name),
        father_name: transliterate_name(&father_name),
        mother_name: transliterate_name(&mother_name),
        spouse_name: transliterate_name(&spouse_name),
        citizenship_district: translate_place(&citizenship_district),
        address: translate_place(&address),
        tole: translate_place(&tole),
        municipality: translate_place(&municipality),
        district: translate_place(&district),
        polling_station: translate_place(&polling_station),
    };

    VoterIdDocument {
        is_voter_id: !voter_number.is_empty() || page.mentions_voter_id(),
        voter_number,
        serial_number: page.number(Label::Serial),
        name,
        date_of_birth,
        date_of_birth_corrected,
        gender,
        gender_en,
        citizenship_number,
        citizenship_district,
        father_name,
        mother_name,
        spouse_name,
        address,
        tole,
        municipality,
        ward,
        district,
        polling_station,
        english,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn line(text: &str, [l, t, r, b]: [i32; 4]) -> OcrLine {
        OcrLine {
            text: text.to_owned(),
            confidence: 0.92,
            polygon: [[l, t], [r, t], [r, b], [l, b]],
        }
    }

    /// Real recognizer output for the sample card (one pass).
    fn sample() -> Vec<OcrLine> {
        vec![
            line("मतदाता परिचय-पत्र", [111, 7, 246, 37]),
            line("निर्वाचन आयोग, नेपाल", [300, 0, 467, 22]),
            line("ELESTION COMMISSION. NEPAL", [300, 10, 467, 33]),
            line("मतदाता नम्बर : २५३९९०६", [29, 34, 227, 64]),
            line("नामथर : पिटर लामा", [30, 61, 178, 88]),
            line("क्र.सं.: ३३९", [343, 34, 445, 61]),
            line("जन्म मिति : २०४६-०९-९३ लिङ्ग : पुरुष", [29, 87, 313, 121]),
            line("ना.प्र.न / जिल्ला : ३८६०० / काठमाण्डौ", [31, 119, 314, 148]),
            line("वावु/आमाको नाम : दिपक / पार्वती", [31, 145, 281, 171]),
            line("पति/पत्ीको नाम : शुशिला लोप्चन", [32, 170, 268, 198]),
            line("Sepe", [381, 174, 459, 197]),
            line("ठेगाना : दक्षिणकाली नगरपालिका-९, काठमाण्डौ", [32, 198, 347, 224]),
            line("मतदान स्थल : चम्पादेवि मा.वि. बोसन", [33, 226, 288, 250]),
        ]
    }

    #[test]
    fn parses_the_sample_card() {
        let doc = parse_voter_id(&sample());
        assert!(doc.is_voter_id);
        assert_eq!(doc.voter_number, "2539906");
        assert_eq!(doc.name, "पिटर लामा");
        assert_eq!(doc.date_of_birth, "2046-09-13");
        assert!(doc.date_of_birth_corrected);
        assert_eq!((doc.gender.as_str(), doc.gender_en.as_str()), ("पुरुष", "Male"));
        assert_eq!(doc.citizenship_number, "38600");
        assert_eq!(doc.citizenship_district, "काठमाण्डौ");
        assert_eq!(doc.father_name, "दिपक");
        assert_eq!(doc.mother_name, "पार्वती");
        assert_eq!(doc.spouse_name, "शुशिला लोप्चन");
        assert_eq!(doc.address, "दक्षिणकाली नगरपालिका-९, काठमाण्डौ");
        assert_eq!(doc.municipality, "दक्षिणकाली नगरपालिका");
        assert_eq!(doc.district, "काठमाण्डौ");
        assert_eq!(doc.tole, "");
        assert_eq!(doc.polling_station, "चम्पादेवि मा.वि. बोसन");
        let en = &doc.english;
        assert_eq!(en.name, "Pitar Lama");
        assert_eq!((en.father_name.as_str(), en.mother_name.as_str()), ("Dipak", "Parwati"));
        assert_eq!(en.spouse_name, "Shushila Lopchan");
        assert_eq!(en.citizenship_district, "Kathmandu");
        assert_eq!(en.address, "Dakshinkali Municipality-9, Kathmandu");
        assert_eq!(en.municipality, "Dakshinkali Municipality");
        assert_eq!(en.district, "Kathmandu");
        assert_eq!(en.polling_station, "Champadevi Secondary School Bosan");
        // The card prints this as ३३१; the recognizer reads ३३९ (१ -> ९).
        // The ward has the same confusion, so neither digit is asserted here.
        assert_eq!(doc.serial_number.len(), 3);
        assert!(!doc.ward.is_empty());
    }

    #[test]
    fn matches_labels_the_recognizer_misspelled() {
        // Visarga for colon, क्र lost from क्र.सं., missing न in पत्नी.
        let lines = vec![
            line("मतदाता नम्बर ः २५३९९०६", [29, 58, 221, 83]),
            line("्.सं.: ३३९", [341, 53, 442, 75]),
            line("पति/पत्रीको नाम : शुशिला लो्चन", [32, 188, 260, 213]),
        ];
        let doc = parse_voter_id(&lines);
        assert_eq!(doc.voter_number, "2539906");
        assert_eq!(doc.serial_number, "339");
        assert_eq!(doc.spouse_name, "शुशिला लो्चन");
    }

    #[test]
    fn takes_the_value_from_the_box_to_the_right_when_split() {
        let lines = vec![
            line("मतदाता नम्बर :", [29, 34, 140, 64]),
            line("२५३९९०६", [150, 34, 227, 64]),
            line("नामथर :", [30, 70, 100, 96]),
            line("पिटर लामा", [110, 70, 230, 96]),
        ];
        let doc = parse_voter_id(&lines);
        assert_eq!(doc.voter_number, "2539906");
        assert_eq!(doc.name, "पिटर लामा");
    }

    #[test]
    fn repairs_only_impossible_dates() {
        let dob = |text: &str| {
            let lines = vec![line(text, [0, 0, 300, 30])];
            let doc = parse_voter_id(&lines);
            (doc.date_of_birth, doc.date_of_birth_corrected)
        };
        assert_eq!(dob("जन्म मिति : २०४६-०९-१३"), ("2046-09-13".into(), false));
        assert_eq!(dob("जन्म मिति : २०४६-०९-९३"), ("2046-09-13".into(), true));
        assert_eq!(dob("जन्म मिति : २०४६-९२-१३"), ("2046-12-13".into(), true));
        assert_eq!(dob("जन्म मिति : २०४६-०९-४५"), (String::new(), false));
        assert_eq!(dob("जन्म मिति : २०४६-१३-२०"), (String::new(), false));
    }

    #[test]
    fn reads_other_genders() {
        let gender = |text: &str| {
            parse_voter_id(&[line(text, [0, 0, 300, 30])]).gender_en
        };
        assert_eq!(gender("जन्म मिति : २०५०-०१-०१ लिङ्ग : महिला"), "Female");
        assert_eq!(gender("जन्म मिति : २०५०-०१-०१ लिङ्ग : अन्य"), "Other");
        assert_eq!(gender("जन्म मिति : २०५०-०१-०१"), "");
    }

    #[test]
    fn splits_addresses_with_a_tole() {
        let (tole, municipality, ward, district) =
            split_address("बानेश्वर, काठमाडौँ महानगरपालिका-१०, काठमाडौँ");
        assert_eq!(tole, "बानेश्वर");
        assert_eq!(municipality, "काठमाडौँ महानगरपालिका");
        assert_eq!(ward, "10");
        assert_eq!(district, "काठमाडौँ");

        let (tole, municipality, ward, district) = split_address("बेसीशहर नगरपालिका-१");
        assert_eq!((tole.as_str(), municipality.as_str(), ward.as_str(), district.as_str()), ("", "बेसीशहर नगरपालिका", "1", ""));
        assert_eq!(split_address(""), Default::default());
    }

    #[test]
    fn a_page_that_is_not_a_voter_id_is_flagged() {
        let doc = parse_voter_id(&[line("GOVERNMENT OF NEPAL", [0, 0, 300, 30])]);
        assert!(!doc.is_voter_id);
        assert_eq!(parse_voter_id(&[]), VoterIdDocument::default());
    }
}
