//! Nepali birth registration certificate (bilingual, one page) -> [`BirthCertificateDocument`].
//! Separate from the citizenship pipeline (`extraction`, `fields`); shares only the OCR models
//! ([`crate::ocr::OcrEngine`]) and the text helpers in `fields`.
//!
//! - `reader` — [`BirthCertificateReader`]: image -> document, all OCR retry policy
//! - `parser` — OCR lines -> document (names, dates, gender, address)
//! - `numbers` — registration/NID numbers: cross-script check, re-read vote
//! - `document` — [`BirthCertificateDocument`], the API output type

mod document;
mod numbers;
mod parser;
mod reader;
#[cfg(test)]
mod tests;

pub use document::BirthCertificateDocument;
pub use reader::BirthCertificateReader;
