//! The API output type.

use serde::{Deserialize, Serialize};

#[derive(Debug, Serialize, Deserialize, Default, Clone, PartialEq)]
#[serde(default)]
pub struct BirthCertificateDocument {
    /// Digits only.
    pub registration_number: Option<String>,
    /// National identity number, `NNN-NNN-NNN-N`.
    pub nid_number: Option<String>,
    /// Registration date (`YYYY/MM/DD`), Bikram Sambat.
    pub issue_date_bs: Option<String>,
    /// Registration date (`YYYY/MM/DD`), Gregorian.
    pub issue_date_ad: Option<String>,
    /// English, as printed.
    pub full_name: Option<String>,
    pub first_name: Option<String>,
    pub middle_name: Option<String>,
    pub last_name: Option<String>,
    pub father_name: Option<String>,
    pub mother_name: Option<String>,
    /// `YYYY/MM/DD` Bikram Sambat.
    pub date_of_birth_bs: Option<String>,
    /// `YYYY/MM/DD` Gregorian.
    pub date_of_birth_ad: Option<String>,
    /// Exactly "Male", "Female" or "Other".
    pub gender: Option<String>,
    /// Province name without "Province" ("Bagmati").
    pub permanent_province: Option<String>,
    /// District name without "District".
    pub permanent_district: Option<String>,
    /// Name plus local-body type ("Kathmandu Metropolitan City").
    pub permanent_municipal: Option<String>,
    pub permanent_ward: Option<String>,
}

impl BirthCertificateDocument {
    /// Number of non-`None` fields.
    pub fn populated_fields(&self) -> usize {
        [
            &self.registration_number,
            &self.nid_number,
            &self.issue_date_bs,
            &self.issue_date_ad,
            &self.full_name,
            &self.first_name,
            &self.middle_name,
            &self.last_name,
            &self.father_name,
            &self.mother_name,
            &self.date_of_birth_bs,
            &self.date_of_birth_ad,
            &self.gender,
            &self.permanent_province,
            &self.permanent_district,
            &self.permanent_municipal,
            &self.permanent_ward,
        ]
        .iter()
        .filter(|field| field.is_some())
        .count()
    }
}
