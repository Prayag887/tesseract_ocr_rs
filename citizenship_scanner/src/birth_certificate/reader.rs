//! Image -> [`BirthCertificateDocument`]; all OCR retry policy for this document.
//!
//! Built for speed: one detect (lighter model, [`OcrEngine::detect_fast`]) + read of the raw crop.
//! No watermark cleanup (plain paper) and no orientation classifier (the crop is upright unless
//! the photo was upside down). Extra work only when needed:
//! - low yield: re-read the same boxes flipped 180°;
//! - a number whose Devanagari and English copies disagree: re-read from tighter crops and voted
//!   ([`numbers::reread_number`]); an inconclusive vote leaves it `None`;
//! - still low yield and the crop isn't the whole photo (bad corner detection): the original
//!   upload, kept only if it strictly beats the crop.

use std::sync::Arc;

use opencv::core::Vector;
use opencv::imgcodecs;
use opencv::prelude::*;

use super::document::BirthCertificateDocument;
use super::numbers::{self, BirthNumber};
use super::parser;
use crate::error::AppError;
use crate::ocr::{OcrEngine, Orientation, draw_debug_bboxes};

/// Below this many fields the crop counts as failed. A readable certificate fills 15+.
const LOW_YIELD_FIELDS: usize = 6;

pub struct BirthCertificateReader {
    engine: Arc<OcrEngine>,
}

impl BirthCertificateReader {
    pub fn new(engine: Arc<OcrEngine>) -> Self {
        Self { engine }
    }

    /// Synchronous and CPU-bound. Pass `original` only when the crop isn't the full frame.
    pub fn extract(
        &self,
        crop: &[u8],
        original: Option<&[u8]>,
    ) -> Result<BirthCertificateDocument, AppError> {
        let mut document = self.read(crop)?;
        let populated = document.populated_fields();
        if populated < LOW_YIELD_FIELDS
            && let Some(original) = original
        {
            let from_original = self.read(original)?;
            let count = from_original.populated_fields();
            tracing::info!(count, crop = populated, "low-yield birth certificate fallback on original upload");
            if count > populated {
                document = from_original;
            }
        }
        Ok(document)
    }

    fn read(&self, image: &[u8]) -> Result<BirthCertificateDocument, AppError> {
        let debug = std::env::var("OCR_DEBUG_TIMING").is_ok();
        let t0 = std::time::Instant::now();
        let bgr = imgcodecs::imdecode(&Vector::<u8>::from_slice(image), imgcodecs::IMREAD_COLOR)
            .map_err(AppError::Decode)?;
        if bgr.empty() {
            return Err(AppError::EmptyImage);
        }

        let quads = self.engine.detect_fast(&bgr, debug, "birth")?;
        let (mut lines, _) = self.engine.read_quads(&bgr, &quads, debug, "birth", Orientation::Upright)?;
        let mut document = parser::parse(&lines);
        let populated = document.populated_fields();
        if populated < LOW_YIELD_FIELDS {
            let (flipped_lines, _) = self.engine.read_quads(&bgr, &quads, debug, "birth-flipped", Orientation::Flipped)?;
            let flipped = parser::parse(&flipped_lines);
            let count = flipped.populated_fields();
            tracing::info!(count, upright = populated, "low-yield birth certificate retry, flipped");
            if count > populated {
                (document, lines) = (flipped, flipped_lines);
            }
        }

        for number in BirthNumber::ALL {
            let slot = match number {
                BirthNumber::Registration => &mut document.registration_number,
                BirthNumber::Nin => &mut document.nid_number,
            };
            if slot.is_none() {
                *slot = match number.line(&lines) {
                    Some(index) => numbers::reread_number(&self.engine, &bgr, &lines[index], number)?,
                    None => numbers::reread_missing_row(&self.engine, &bgr, &lines, number)?,
                };
            }
        }

        if let Ok(annotated) = draw_debug_bboxes(&bgr, &lines) {
            let mut bytes = Vector::<u8>::new();
            let params = Vector::<i32>::from_slice(&[imgcodecs::IMWRITE_JPEG_QUALITY, 90]);
            if imgcodecs::imencode(".jpg", &annotated, &mut bytes, &params).is_ok() {
                let _ = std::fs::write(self.engine.output_dir().join("bboxed_birth.jpg"), bytes.as_slice());
            }
        }
        if std::env::var("OCR_DEBUG_LINES").is_ok() {
            for (i, line) in lines.iter().enumerate() {
                tracing::info!("line {i}: {:?} conf={:.3} poly={:?}", line.text, line.confidence, line.polygon);
            }
        }
        if debug {
            eprintln!("[ocr_timing] birth certificate total: {:?}", t0.elapsed());
        }
        Ok(document)
    }
}
