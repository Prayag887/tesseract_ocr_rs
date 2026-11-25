//! Parser and number tests on real OCR lines of a certificate.

use super::document::BirthCertificateDocument;
use super::numbers::{BirthNumber, number_digits};
use super::parser::{dual_date, parse, parse_address, snap_province, split_name};
use crate::fields::OcrLine;

fn line(text: &str, left: i32, top: i32) -> OcrLine {
    OcrLine { text: text.to_owned(), confidence: 0.9, polygon: [[left, top], [left + 800, top], [left + 800, top + 20], [left, top + 20]] }
}

/// Real OCR of a Kathmandu certificate (crop), reading order; includes its misreads.
fn real_lines() -> Vec<OcrLine> {
    vec![
        line("ज\u{947}पाल सका (Governnent of Nepal)", 358, 61),
        line("Ward No.9, Kathmandi Metropolitan City", 300, 167),
        line("Kathmanda District Bagmati Province", 313, 194),
        line("(Birth Registration Certificate)", 252, 281),
        line("दत\u{94d}\u{902} नम\u{94d}यर (Registration N०.): २०८२०८२९२८८९ (2082082902885)", 25, 332),
        line("दर\u{94d}त मिति (Registration Date): वि.स. २०८२-०९-२२ (06-01-2०26 A.D.)", 27, 380),
        line("राष\u{94d}टिय परिचिय नम\u{94d}वर (NIN): ०८१-३९२-९२३-२(०8।-392-923-2)", 30, 429),
        line("प\u{942}रा नाम : अनित थापा मगर", 36, 480),
        line("Full Name : Anvit Thapa Magar", 39, 518),
        line("जन\u{94d}म मिति /Date of Birth: बि.स. २०८२-०८-२९ (15-12-2०२5 A.D.)", 38, 555),
        line("लिड\u{93c}ग/Sex: प\u{941}र\u{942}ष (MALE)", 38, 593),
        line("स\u{94d}थायी ठ\u{947}गाना: काठमाडौ महानगरपालिका-वडा न.९, काठमाण\u{94d}डौी जिल\u{94d}ला, बागमती प\u{94d}रद\u{947}श", 39, 632),
        line("Permanent Address: Kathmandu Metropolitan City-Ward No.9, Kathmandu District, Bagmati Province", 39, 668),
        line("Lalitpur District, Bagmati Province)", 39, 724),
        line("जन\u{94d}म स\u{94d}थान/Birth Place: ललितप\u{941}र महानगरपालिका-बडा ज. ५, ललितपर जिल\u{94d}ला, बागमती प\u{94d}रद\u{947}ग (Lalitpur Metropolitan City-Ward No.5,", 40, 705),
        line("बाब\u{941}को विवरण", 37, 760),
        line("(Father's", 37, 779),
        line("प\u{941}रा नाम: अबिनाश वापा गर", 172, 755),
        line("Details)", 36, 797),
        line("Full Name: Abinash Thapa Magar", 171, 791),
        line("No.:२५१०६०-९९८६ (27१०6०-9986)", 170, 848),
        line("(Mother's", 35, 907),
        line("आमाको विवरण", 36, 886),
        line("प\u{941}रा नाम: छ\u{947}ता त\u{941}लाधर", 167, 883),
        line("Details)", 32, 924),
        line("Full Name: Shweta Tuladhar", 169, 923),
        line("No.: २७१०६०-११५४५८ (271०06०-115458)", 169, 983),
        line("सचकको विवरण", 33, 1017),
        line("(nformant's", 33, 1037),
        line("परा नाम: अविनाश थापा मगर", 170, 1018),
        line("Details)", 32, 1056),
        line("Full Name: Abinash Thapa Magar", 169, 1054),
        line("Name of Local Registrar:", 35, 1235),
    ]
}

#[test]
fn extracts_real_certificate() {
    let doc = parse(&real_lines());
    assert_eq!(
        doc,
        BirthCertificateDocument {
            // Copies disagree (…2889 vs …2885): left for the re-read.
            registration_number: None,
            nid_number: Some("081-392-923-2".into()),
            issue_date_bs: Some("2082/09/22".into()),
            issue_date_ad: Some("2026/01/06".into()),
            full_name: Some("Anvit Thapa Magar".into()),
            first_name: Some("Anvit".into()),
            middle_name: None,
            last_name: Some("Thapa Magar".into()),
            father_name: Some("Abinash Thapa Magar".into()),
            mother_name: Some("Shweta Tuladhar".into()),
            date_of_birth_bs: Some("2082/08/29".into()),
            date_of_birth_ad: Some("2025/12/15".into()),
            gender: Some("Male".into()),
            permanent_province: Some("Bagmati".into()),
            permanent_district: Some("Kathmandu".into()),
            permanent_municipal: Some("Kathmandu Metropolitan City".into()),
            permanent_ward: Some("9".into()),
        }
    );
}

#[test]
fn number_needs_both_copies_to_agree() {
    let nin = BirthNumber::Nin;
    assert_eq!(nin.from_row("(NIN): ०८१-३९२-९२३-२(081-392-923-2)").as_deref(), Some("081-392-923-2"));
    assert_eq!(nin.from_row("(NIN): ०८१-३९२-९२३-२(081-392-928-2)"), None);
    assert_eq!(nin.from_row("(NIN): ०८१-३९२-९२३-२"), None);
    let reg = BirthNumber::Registration;
    assert_eq!(reg.from_row("(Registration No.): २०८२०८२९०२८८९ (2082082902889)").as_deref(), Some("2082082902889"));
    // A letter inside a number poisons it rather than shifting digits.
    assert_eq!(number_digits("२५१०६c-९९g"), "");
}

#[test]
fn vote_prefers_values_both_scripts_agree_on() {
    let reg = BirthNumber::Registration;
    // Real re-reads: a stamp stroke makes the English copy read ...2885 most of the time, but
    // only ...2889 is ever read the same in both copies.
    let reads = [
        "२०८२०८२१०२८८९ (2082082902885)",
        "२०८२०८२९०२८८९ (208208290288९)",
        "(2082082902885)",
        "२०८२०८२१०२८८९ (2082082902885)",
        "82082902889)",
    ]
    .map(str::to_owned);
    assert_eq!(reg.vote(&reads).as_deref(), Some("2082082902889"));
    // No cross-script agreement while the Devanagari copy is readable: no answer.
    assert_eq!(reg.vote(&[reads[0].clone(), reads[2].clone(), reads[3].clone()]), None);
    // Devanagari copy unreadable: English majority, needs 3 votes.
    let english = ["(2082082902889)", "x (2082082902889)", "2082082902889"].map(str::to_owned);
    assert_eq!(reg.vote(&english).as_deref(), Some("2082082902889"));
    assert_eq!(reg.vote(&english[..2]), None);
}

#[test]
fn dates_need_consistent_years() {
    assert_eq!(dual_date(" वि.स. २०८२-०९-२२ (06-01-2026 A.D.)"), (Some("2082/09/22".into()), Some("2026/01/06".into())));
    assert_eq!(dual_date(" वि.स. २०८२-०९-२२ (06-01-2096 A.D.)"), (None, None));
    assert_eq!(dual_date(" वि.स. २०८२-१९-२२ (06-01-2026 A.D.)"), (None, Some("2026/01/06".into())));
}

#[test]
fn splits_names() {
    assert_eq!(split_name("Anvit Thapa Magar"), (Some("Anvit".into()), None, Some("Thapa Magar".into())));
    assert_eq!(split_name("Ram Bahadur Magar"), (Some("Ram".into()), Some("Bahadur".into()), Some("Magar".into())));
    assert_eq!(split_name("Shweta Tuladhar"), (Some("Shweta".into()), None, Some("Tuladhar".into())));
    assert_eq!(split_name("Anvit"), (None, None, None));
}

#[test]
fn parses_addresses() {
    let address = parse_address("Pokhara Metropolitan City-Ward No.12, Kaski District, Gandaki Province");
    assert_eq!(address.municipal.as_deref(), Some("Pokhara Metropolitan City"));
    assert_eq!(address.ward.as_deref(), Some("12"));
    assert_eq!(address.district.as_deref(), Some("Kaski"));
    assert_eq!(address.province.as_deref(), Some("Gandaki"));
    assert_eq!(snap_province("Bagrnati"), "Bagmati");
    assert_eq!(parse_address("Koshi Province").province.as_deref(), Some("Koshi"));
}
