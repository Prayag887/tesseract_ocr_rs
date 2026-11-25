//! OCR lines (reading order) -> [`BirthCertificateDocument`]. Values come from each row's English
//! copy (OCR reads it far more reliably than the Devanagari); dates are cross-checked between the
//! two scripts. A number whose copies disagree is left `None` for `reader` to re-read.

use super::document::BirthCertificateDocument;
use super::numbers::BirthNumber;
use crate::fields::{Bounds, OcrLine, bs_date, contains_keyword, devanagari_digits_to_ascii, find_keyword, normalize_gender, ward_number};

/// Text after `keyword`'s colon on the first line containing it (1 edit allowed from 4 chars;
/// at 1 edit "Sex" would match inside any word).
pub(super) fn value_after<'a>(lines: &'a [OcrLine], keyword: &str) -> Option<(usize, &'a str)> {
    let tolerance = if keyword.chars().count() < 4 { 0 } else { 1 };
    lines.iter().enumerate().find_map(|(index, line)| {
        let (_, keyword_end) = find_keyword(&line.text, keyword, tolerance)?;
        let rest = &line.text[keyword_end..];
        let value = rest.find(':').map_or(rest, |colon| &rest[colon + ':'.len_utf8()..]);
        Some((index, value))
    })
}

/// `(BS, AD)` from `वि.स. 2082-09-22 (06-01-2026 A.D.)`: BS is Y-M-D before the parenthesis, AD
/// D-M-Y inside it. Both dropped if their years aren't 56-57 apart (one of them is misread).
pub(super) fn dual_date(value: &str) -> (Option<String>, Option<String>) {
    let (devanagari, english) = match value.find('(') {
        Some(open) => (&value[..open], &value[open + 1..]),
        None => (value, ""),
    };
    let numbers = |text: &str| -> Vec<String> {
        devanagari_digits_to_ascii(text)
            .split(|c: char| !c.is_ascii_digit())
            .filter(|part| !part.is_empty())
            .map(str::to_owned)
            .collect()
    };
    let bs = match numbers(devanagari).as_slice() {
        [year, month, day] if year.len() == 4 => bs_date(year, month, day),
        _ => None,
    };
    let ad = match numbers(english).as_slice() {
        [day, month, year] if year.len() == 4 => ad_date(year, month, day),
        _ => None,
    };
    if let (Some(bs), Some(ad)) = (&bs, &ad) {
        let bs_year: i32 = bs[..4].parse().unwrap_or(0);
        let ad_year: i32 = ad[..4].parse().unwrap_or(0);
        if !(56..=57).contains(&(bs_year - ad_year)) {
            return (None, None);
        }
    }
    (bs, ad)
}

fn ad_date(year: &str, month: &str, day: &str) -> Option<String> {
    let month: u32 = month.parse().ok()?;
    let day: u32 = day.parse().ok()?;
    if !(1..=12).contains(&month) || !(1..=31).contains(&day) {
        return None;
    }
    Some(format!("{year}/{month:02}/{day:02}"))
}

/// A person's name: Latin letters, spaces, dots and apostrophes only, at least 2 letters.
fn clean_name(raw: &str) -> Option<String> {
    let name: String = raw
        .trim()
        .trim_end_matches(|c: char| !c.is_ascii_alphabetic())
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ");
    let valid = name.chars().all(|c| c.is_ascii_alphabetic() || matches!(c, ' ' | '.' | '\''))
        && name.chars().filter(char::is_ascii_alphabetic).count() >= 2;
    valid.then_some(name)
}

/// Clans written as a two-word surname with their caste ("Thapa Magar"); checked against the
/// word before a trailing [`COMPOUND_SURNAME_CASTES`] word so "Ram Bahadur Magar" stays split.
const COMPOUND_SURNAME_CLANS: &[&str] = &[
    "Thapa", "Rana", "Pun", "Ale", "Budha", "Gharti", "Roka", "Shris", "Sinjali", "Saru", "Rokaya",
    "Khadka", "Karki", "Basnet", "Bista", "Rawal", "Kunwar", "Bohara",
];
const COMPOUND_SURNAME_CASTES: &[&str] = &["Magar", "Chhetri", "Thakuri"];

/// `(first, middle, last)`. Middle covers every word between; a two-word surname
/// ("Thapa Magar") is kept together.
pub(super) fn split_name(full: &str) -> (Option<String>, Option<String>, Option<String>) {
    let words: Vec<&str> = full.split_whitespace().collect();
    let eq = |a: &str, b: &str| a.eq_ignore_ascii_case(b);
    let surname_words = match words.as_slice() {
        [.., clan, caste]
            if words.len() >= 3
                && COMPOUND_SURNAME_CASTES.iter().any(|c| eq(c, caste))
                && COMPOUND_SURNAME_CLANS.iter().any(|c| eq(c, clan)) =>
        {
            2
        }
        _ => 1,
    };
    if words.len() <= surname_words {
        return (None, None, None);
    }
    let first = words[0].to_owned();
    let middle = words[1..words.len() - surname_words].join(" ");
    let last = words[words.len() - surname_words..].join(" ");
    (Some(first), (!middle.is_empty()).then_some(middle), Some(last))
}

/// "Full Name" rows, top to bottom: the child, then father, mother, informant.
fn full_name_rows(lines: &[OcrLine]) -> Vec<(Bounds, String)> {
    let mut rows: Vec<(Bounds, String)> = lines
        .iter()
        .filter_map(|line| {
            let (_, end) = find_keyword(&line.text, "Full Name", 1)?;
            let rest = &line.text[end..];
            let value = rest.find(':').map_or(rest, |colon| &rest[colon + 1..]);
            Some((Bounds::from_line(line), clean_name(value)?))
        })
        .collect();
    rows.sort_by_key(|(bounds, _)| bounds.top);
    rows
}

/// Name in the section whose left-column header contains `section` ("Father"): the "Full Name"
/// row nearest the header vertically, within a few line heights. `rows` from [`full_name_rows`].
fn section_name(lines: &[OcrLine], rows: &[(Bounds, String)], section: &str, ordinal: usize) -> Option<String> {
    let Some(header) = lines.iter().find(|line| contains_keyword(&line.text, section)) else {
        // Header unread: fall back to position, only when every section's row was read.
        return (rows.len() == 4).then(|| rows[ordinal].1.clone());
    };
    let header = Bounds::from_line(header);
    let centre = |b: Bounds| (b.top + b.bottom) / 2;
    rows.iter()
        .map(|(bounds, name)| ((centre(*bounds) - centre(header)).abs(), bounds.height(), name))
        .filter(|(distance, height, _)| *distance <= height * 3)
        .min_by_key(|(distance, ..)| *distance)
        .map(|(.., name)| name.clone())
}

const PROVINCES: &[&str] = &["Koshi", "Madhesh", "Bagmati", "Gandaki", "Lumbini", "Karnali", "Sudurpashchim"];

/// Snaps a province to its canonical spelling (1 edit per 3 letters; "rn" for "m" is 2); unknown names kept as read.
pub(super) fn snap_province(raw: &str) -> String {
    let lower = raw.to_lowercase();
    PROVINCES
        .iter()
        .find(|province| {
            let tolerance = (province.len() + 1) / 3;
            find_keyword(&lower, &province.to_lowercase(), tolerance)
                .is_some_and(|(start, end)| lower[..start].trim().is_empty() && lower[end..].trim().is_empty())
        })
        .map_or_else(|| raw.to_owned(), |province| (*province).to_owned())
}

/// English "Permanent Address" value, with a wrapped second line appended when "Province" is
/// missing (the wrap must sit right below and isn't another label or a closing parenthesis).
fn permanent_address(lines: &[OcrLine]) -> Option<String> {
    let (index, value) = value_after(lines, "Permanent Address")?;
    let mut address = value.trim().to_owned();
    if find_keyword(&address, "Province", 1).is_none() {
        let label = Bounds::from_line(&lines[index]);
        let wrap = lines.iter().find(|line| {
            let bounds = Bounds::from_line(line);
            bounds.top >= label.top + label.height() / 2
                && bounds.top <= label.bottom + label.height()
                && (bounds.left - label.left).abs() <= label.height() * 2
                && line.text.is_ascii()
                && !line.text.contains(':')
                && !line.text.trim_end().ends_with(')')
        });
        if let Some(wrap) = wrap {
            address = format!("{address} {}", wrap.text.trim());
        }
    }
    Some(address)
}

pub(super) struct Address {
    pub(super) province: Option<String>,
    pub(super) district: Option<String>,
    pub(super) municipal: Option<String>,
    pub(super) ward: Option<String>,
}

/// "Kathmandu Metropolitan City-Ward No.9, Kathmandu District, Bagmati Province".
pub(super) fn parse_address(address: &str) -> Address {
    let mut parsed = Address { province: None, district: None, municipal: None, ward: None };
    let tidy = |text: &str| {
        let text = text.trim().trim_matches(|c: char| matches!(c, '-' | ',' | '.' | ')' | '(') || c.is_whitespace());
        (text.chars().filter(char::is_ascii_alphabetic).count() >= 2).then(|| text.to_owned())
    };
    for part in address.split(',') {
        if let Some((start, end)) = find_keyword(part, "Province", 1) {
            let name = if part[..start].trim().is_empty() { &part[end..] } else { &part[..start] };
            parsed.province = parsed.province.or(tidy(name).map(|name| snap_province(&name)));
        } else if let Some((start, _)) = find_keyword(part, "District", 1) {
            parsed.district = parsed.district.or(tidy(&part[..start]));
        } else if let Some((start, end)) = find_keyword(part, "Ward", 0) {
            parsed.ward = parsed.ward.or(ward_number(&part[end..]));
            parsed.municipal = parsed.municipal.or(tidy(&part[..start]));
        } else if parsed.municipal.is_none() {
            parsed.municipal = tidy(part);
        }
    }
    parsed
}

/// "MALE" in the English copy, else the Devanagari word.
fn gender(lines: &[OcrLine]) -> Option<String> {
    let (_, value) = value_after(lines, "Sex")?;
    if let Some(open) = value.find('(') {
        let english: String = value[open + 1..].chars().filter(char::is_ascii_alphabetic).collect();
        match english.to_uppercase().as_str() {
            "MALE" => return Some("Male".to_owned()),
            "FEMALE" => return Some("Female".to_owned()),
            "OTHER" | "OTHERS" => return Some("Other".to_owned()),
            _ => {}
        }
    }
    let devanagari = value.split('(').next().unwrap_or_default();
    normalize_gender(devanagari.trim())
}

/// Fields from one page's OCR lines (reading order).
pub(super) fn parse(lines: &[OcrLine]) -> BirthCertificateDocument {
    let mut doc = BirthCertificateDocument {
        registration_number: BirthNumber::Registration
            .line(lines)
            .and_then(|index| BirthNumber::Registration.from_row(&lines[index].text)),
        nid_number: BirthNumber::Nin.line(lines).and_then(|index| BirthNumber::Nin.from_row(&lines[index].text)),
        gender: gender(lines),
        ..Default::default()
    };

    if let Some((_, value)) = value_after(lines, "Registration Date") {
        (doc.issue_date_bs, doc.issue_date_ad) = dual_date(value);
    }
    if let Some((_, value)) = value_after(lines, "Date of Birth") {
        (doc.date_of_birth_bs, doc.date_of_birth_ad) = dual_date(value);
    }

    let rows = full_name_rows(lines);
    // The child's row is the topmost, above every section header.
    let first_header_top = ["Father", "Mother"]
        .iter()
        .filter_map(|section| lines.iter().find(|line| contains_keyword(&line.text, section)))
        .map(|line| Bounds::from_line(line).top)
        .min()
        .unwrap_or(i32::MAX);
    if let Some((bounds, name)) = rows.first()
        && bounds.bottom < first_header_top
    {
        doc.full_name = Some(name.clone());
        (doc.first_name, doc.middle_name, doc.last_name) = split_name(name);
    }
    doc.father_name = section_name(lines, &rows, "Father", 1);
    doc.mother_name = section_name(lines, &rows, "Mother", 2);

    if let Some(address) = permanent_address(lines) {
        let address = parse_address(&address);
        doc.permanent_province = address.province;
        doc.permanent_district = address.district;
        doc.permanent_municipal = address.municipal;
        doc.permanent_ward = address.ward;
    }
    doc
}
