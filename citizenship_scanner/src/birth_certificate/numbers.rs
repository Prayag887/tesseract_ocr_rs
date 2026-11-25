//! Registration and NID numbers. Each is printed twice, Devanagari then English in parentheses
//! (`०८१-३९२-९२३-२(081-392-923-2)`); a value is accepted only when both copies read the same
//! digits ([`BirthNumber::from_row`]), else re-read from tighter crops and voted ([`reread_number`];
//! [`reread_missing_row`] when the detector found no box for the row).

use opencv::core::{Mat, Rect};
use opencv::imgproc;
use opencv::prelude::*;

use crate::error::AppError;
use crate::fields::{Bounds, OcrLine, devanagari_digits_to_ascii, find_keyword};
use crate::ocr::OcrEngine;

/// Numbers printed in both scripts on their own labelled row.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(super) enum BirthNumber {
    Registration,
    Nin,
}

impl BirthNumber {
    pub(super) const ALL: [Self; 2] = [Self::Registration, Self::Nin];

    fn keyword(self) -> &'static str {
        match self {
            Self::Registration => "Registration No",
            Self::Nin => "(NIN)",
        }
    }

    /// Exact for "(NIN)": at 1 edit it matches the parents' "(NIN or Citizenship ..." rows.
    fn tolerance(self) -> usize {
        match self {
            Self::Registration => 1,
            Self::Nin => 0,
        }
    }

    /// Index of this number's row.
    pub(super) fn line(self, lines: &[OcrLine]) -> Option<usize> {
        lines.iter().position(|line| find_keyword(&line.text, self.keyword(), self.tolerance()).is_some())
    }

    /// Byte offset in the row's text where the value starts (after the label's colon).
    pub(super) fn value_start(self, text: &str) -> Option<usize> {
        let (_, keyword_end) = find_keyword(text, self.keyword(), self.tolerance())?;
        let colon = text[keyword_end..].find(':').map_or(keyword_end, |pos| keyword_end + pos + 1);
        Some(colon)
    }

    fn is_valid(self, digits: &str) -> bool {
        match self {
            // Ward/year-prefixed serial; length varies by local body, so only a floor.
            Self::Registration => digits.len() >= 6,
            Self::Nin => digits.len() == 10,
        }
    }

    fn format(self, digits: &str) -> String {
        match self {
            Self::Registration => digits.to_owned(),
            Self::Nin => format!("{}-{}-{}-{}", &digits[0..3], &digits[3..6], &digits[6..9], &digits[9..]),
        }
    }

    /// Value when the Devanagari and English copies in `text` read the same digits; else `None`.
    pub(super) fn from_row(self, text: &str) -> Option<String> {
        let value = &text[self.value_start(text)?..];
        let copies = script_digits(value);
        let [(false, devanagari), (true, english)] = copies.as_slice() else { return None };
        (devanagari == english && self.is_valid(devanagari)).then(|| self.format(devanagari))
    }

    /// Vote over re-reads of the value, counting the Devanagari and English copies separately.
    /// Re-reads of one copy share its damage (a stamp stroke over a digit misreads the same way
    /// every time), so repeats within a script prove little; the two copies are independent.
    /// - Winner: the value read in both scripts with the most total votes, strictly ahead.
    /// - Only when no Devanagari read is valid at all (too small/blurred to read): the English
    ///   majority, with 3+ votes and a strict lead.
    /// Reads may start inside the label; only text after its last colon counts.
    pub(super) fn vote(self, reads: &[String]) -> Option<String> {
        // (digits, devanagari votes, english votes)
        let mut tally: Vec<(String, usize, usize)> = Vec::new();
        for read in reads {
            let value = read.rfind(':').map_or(read.as_str(), |colon| &read[colon + 1..]);
            for (is_english, digits) in script_digits(value) {
                if !self.is_valid(&digits) {
                    continue;
                }
                let entry = match tally.iter_mut().position(|(existing, ..)| *existing == digits) {
                    Some(index) => &mut tally[index],
                    None => {
                        tally.push((digits, 0, 0));
                        tally.last_mut().expect("just pushed")
                    }
                };
                if is_english { entry.2 += 1 } else { entry.1 += 1 }
            }
        }

        let best = |scores: Vec<(&String, usize)>, min_votes: usize| -> Option<String> {
            let mut scores = scores;
            scores.sort_by(|a, b| b.1.cmp(&a.1));
            let (digits, count) = scores.first()?;
            let runner_up = scores.get(1).map_or(0, |entry| entry.1);
            (*count >= min_votes && *count > runner_up).then(|| self.format(digits))
        };
        let cross_script: Vec<(&String, usize)> = tally
            .iter()
            .filter(|(_, devanagari, english)| *devanagari > 0 && *english > 0)
            .map(|(digits, devanagari, english)| (digits, devanagari + english))
            .collect();
        if !cross_script.is_empty() {
            return best(cross_script, 2);
        }
        if tally.iter().all(|(_, devanagari, _)| *devanagari == 0) {
            return best(tally.iter().map(|(digits, _, english)| (digits, *english)).collect(), 3);
        }
        None
    }
}

/// Digits of each copy in `value`: `(is_english, digits)`. The copies are split at the first `(`
/// and each is attributed by its digit glyphs, not position — a crop can start past the
/// Devanagari copy and hold only `82082902889)`.
pub(super) fn script_digits(value: &str) -> Vec<(bool, String)> {
    let parts = match value.find('(') {
        Some(open) => vec![&value[..open], &value[open + 1..]],
        None => vec![value],
    };
    parts
        .into_iter()
        .filter_map(|part| {
            let devanagari = part.chars().filter(|c| ('०'..='९').contains(c)).count();
            let english = part.chars().filter(char::is_ascii_digit).count();
            let digits = number_digits(part);
            (!digits.is_empty()).then_some((english > devanagari, digits))
        })
        .collect()
}

/// ASCII digits of a number, mapping glyphs OCR confuses with digits ("०8।" -> "081").
/// Separators are dropped; a letter inside the number poisons it (empty result), since dropping
/// it would shift the remaining digits into a wrong-but-valid number.
pub(super) fn number_digits(text: &str) -> String {
    let converted = devanagari_digits_to_ascii(text);
    let mut digits = String::new();
    for c in converted.chars() {
        match c {
            '0'..='9' => digits.push(c),
            // Before the first digit these are label residue ("No.)"), not part of the number.
            _ if digits.is_empty() => {}
            '।' | '|' | 'l' | 'I' => digits.push('1'),
            'O' | 'o' => digits.push('0'),
            '-' | '/' | ' ' | '.' | ',' => {}
            ')' => break,
            _ => return String::new(),
        }
    }
    digits
}

/// Re-reads the value part of a number row from several tighter crops and votes
/// ([`BirthNumber::vote`]). The whole row squeezed to model height blurs the digits; the value
/// alone keeps more pixels per glyph.
pub(super) fn reread_number(engine: &OcrEngine, image: &Mat, line: &OcrLine, number: BirthNumber) -> Result<Option<String>, AppError> {
    let reads = value_reads(engine, image, line, number)?;
    let voted = number.vote(&reads);
    log_vote(number, &reads, &voted, "row");
    Ok(voted)
}

/// Reads of the row's value from tighter crops, plus the row's own read.
fn value_reads(engine: &OcrEngine, image: &Mat, line: &OcrLine, number: BirthNumber) -> Result<Vec<String>, AppError> {
    let size = image.size()?;
    let left = line.polygon.iter().map(|p| p[0]).min().unwrap_or(0).clamp(0, size.width - 1);
    let right = line.polygon.iter().map(|p| p[0]).max().unwrap_or(0).clamp(left + 1, size.width);
    let top = line.polygon.iter().map(|p| p[1]).min().unwrap_or(0).clamp(0, size.height - 1);
    let bottom = line.polygon.iter().map(|p| p[1]).max().unwrap_or(0).clamp(top + 1, size.height);
    let (width, height) = (right - left, bottom - top);

    // Value start from its char position, scaled down: Devanagari combining marks inflate the
    // label's char count. Starting early is harmless — the vote drops text before the colon.
    let value_start = number.value_start(&line.text).unwrap_or(0);
    let fraction = line.text[..value_start].chars().count() as f32 / line.text.chars().count().max(1) as f32;

    let mut crops = Vec::new();
    for start_scale in [0.6_f32, 0.75, 0.9] {
        let x0 = left + (width as f32 * fraction * start_scale) as i32;
        for trim in [0.0_f32, 0.05, 0.1, 0.15] {
            let y0 = top + (height as f32 * trim) as i32;
            let y1 = bottom - (height as f32 * trim) as i32;
            if right - x0 < 8 || y1 - y0 < 8 {
                continue;
            }
            crops.push(image.roi(Rect::new(x0, y0, right - x0, y1 - y0))?.try_clone()?);
        }
    }
    let mut reads: Vec<String> = engine.recognize(&crops)?.into_iter().map(|(text, _)| text).collect();
    reads.push(line.text.clone());
    Ok(reads)
}

fn log_vote(number: BirthNumber, reads: &[String], voted: &Option<String>, label: &str) {
    if std::env::var("OCR_DEBUG_LINES").is_ok() {
        tracing::info!(?number, ?reads, label, "birth certificate number re-read candidates");
    }
    tracing::info!(?number, ?voted, reads = reads.len(), label, "birth certificate number re-read");
}

/// Re-reads a number row the detector missed (stamp ink over it merged or dropped its box). The
/// row sits one row pitch from the "Registration Date" row: Registration above it, NIN below.
/// Full-width crops jittered around that prediction locate it (the read that shows the label);
/// then the located row gets the same value crops as [`reread_number`]. All reads are voted.
pub(super) fn reread_missing_row(engine: &OcrEngine, image: &Mat, lines: &[OcrLine], number: BirthNumber) -> Result<Option<String>, AppError> {
    let Some(anchor) = lines.iter().find(|line| find_keyword(&line.text, "Registration Date", 1).is_some()) else {
        return Ok(None);
    };
    let anchor = Bounds::from_line(anchor);
    let height = anchor.height();
    // Pitch from the other number row when it was read, else a typical line spacing.
    let other = match number {
        BirthNumber::Registration => BirthNumber::Nin,
        BirthNumber::Nin => BirthNumber::Registration,
    };
    let pitch = other
        .line(lines)
        .map(|index| (Bounds::from_line(&lines[index]).top - anchor.top).abs())
        .filter(|pitch| (height..=height * 3).contains(pitch))
        .unwrap_or(height * 3 / 2);
    let top = match number {
        BirthNumber::Registration => anchor.top - pitch,
        BirthNumber::Nin => anchor.top + pitch,
    };

    let size = image.size()?;
    let left = anchor.left.clamp(0, size.width - 1);
    // The number rows run past the date row's end; take the rest of the line.
    let right = size.width;
    let mut bands = Vec::new();
    let mut crops = Vec::new();
    for shift in [-0.4_f32, -0.2, 0.0, 0.2, 0.4] {
        let y0 = ((top as f32 + height as f32 * shift) as i32).clamp(0, size.height - 1);
        let y1 = ((top as f32 + height as f32 * (1.0 + shift)) as i32).clamp(0, size.height);
        if y1 - y0 < 8 {
            continue;
        }
        bands.push((y0, y1));
        crops.push(image.roi(Rect::new(left, y0, right - left, y1 - y0))?.try_clone()?);
    }
    let mut reads: Vec<String> = Vec::new();
    let mut located: Option<(usize, OcrLine)> = None;
    for ((text, _), (y0, y1)) in engine.recognize(&crops)?.into_iter().zip(bands) {
        // Best-centred band: the label read and the most digits.
        let digits = devanagari_digits_to_ascii(&text).chars().filter(char::is_ascii_digit).count();
        if number.value_start(&text).is_some() && located.as_ref().is_none_or(|(best, _)| digits > *best) {
            let end = ink_end(&image.roi(Rect::new(left, y0, right - left, y1 - y0))?.try_clone()?, y1 - y0)?;
            let polygon = [[left, y0], [left + end, y0], [left + end, y1], [left, y1]];
            located = Some((digits, OcrLine { text: text.clone(), confidence: 0.0, polygon }));
        }
        reads.push(text);
    }
    if let Some((_, line)) = located {
        reads.extend(value_reads(engine, image, &line, number)?);
    }
    let voted = number.vote(&reads);
    log_vote(number, &reads, &voted, "missing-row");
    Ok(voted)
}

/// Width of the text line starting at the band's left edge: the last inked column before a blank
/// gap wider than two line heights (the page margin, or unrelated text further right).
fn ink_end(band: &Mat, line_height: i32) -> Result<i32, AppError> {
    let mut gray = Mat::default();
    imgproc::cvt_color_def(band, &mut gray, imgproc::COLOR_BGR2GRAY)?;
    let mut ink = Mat::default();
    imgproc::threshold(&gray, &mut ink, 0.0, 1.0, imgproc::THRESH_BINARY_INV | imgproc::THRESH_OTSU)?;
    let mut columns = Mat::default();
    // Per-column ink pixel count.
    opencv::core::reduce(&ink, &mut columns, 0, opencv::core::REDUCE_SUM, opencv::core::CV_32S)?;
    let counts = columns.data_typed::<i32>()?;
    let max_gap = line_height * 2;
    let mut end = counts.len() as i32;
    let mut last_ink = None;
    for (x, &count) in counts.iter().enumerate() {
        let x = x as i32;
        if count >= 2 {
            last_ink = Some(x);
        } else if let Some(last) = last_ink
            && x - last > max_gap
        {
            end = last + 1;
            break;
        }
    }
    Ok(end.max(1))
}
