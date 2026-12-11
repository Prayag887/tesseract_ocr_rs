//! Devanagari -> English for the voter ID card, fully offline.
//!
//! Two different jobs, deliberately kept apart:
//!
//! * **Names of people** are *transliterated* (`दिपक` -> `Dipak`): a name has
//!   no English meaning to translate, and a dictionary lookup could only
//!   mangle one that happens to match a place.
//! * **Places and terms** are *translated* from a built-in dictionary where
//!   one exists (`नगरपालिका` -> `Municipality`, `मोरङ` -> `Morang`), and fall
//!   back to transliteration for anything unknown (a tole, a school's name).
//!
//! Transliteration is rule-based and approximate: it gives a readable
//! romanization (`पिटर लामा` -> `Pitar Lama`), not the person's own spelling
//! of their name.

use std::collections::HashMap;
use std::sync::LazyLock;

fn consonant(c: char) -> Option<&'static str> {
    Some(match c {
        'क' => "k",
        'ख' => "kh",
        'ग' => "g",
        'घ' => "gh",
        'ङ' => "ng",
        'च' => "ch",
        'छ' => "chh",
        'ज' => "j",
        'झ' => "jh",
        'ञ' => "ny",
        'ट' => "t",
        'ठ' => "th",
        'ड' => "d",
        'ढ' => "dh",
        'ण' => "n",
        'त' => "t",
        'थ' => "th",
        'द' => "d",
        'ध' => "dh",
        'न' => "n",
        'प' => "p",
        'फ' => "ph",
        'ब' => "b",
        'भ' => "bh",
        'म' => "m",
        'य' => "y",
        'र' => "r",
        'ल' | 'ळ' => "l",
        'व' => "v",
        'श' | 'ष' => "sh",
        'स' => "s",
        'ह' => "h",
        _ => return None,
    })
}

fn independent_vowel(c: char) -> Option<&'static str> {
    Some(match c {
        'अ' | 'आ' => "a",
        'इ' | 'ई' => "i",
        'उ' | 'ऊ' => "u",
        'ऋ' => "ri",
        'ए' => "e",
        'ऐ' => "ai",
        'ओ' => "o",
        'औ' => "au",
        _ => return None,
    })
}

fn matra(c: char) -> Option<&'static str> {
    Some(match c {
        'ा' => "a",
        'ि' | 'ी' => "i",
        'ु' | 'ू' => "u",
        'ृ' => "ri",
        'े' => "e",
        'ै' => "ai",
        'ो' => "o",
        'ौ' => "au",
        _ => return None,
    })
}

const VIRAMA: char = '्';

fn is_devanagari_digit(c: char) -> bool {
    ('०'..='९').contains(&c)
}

#[derive(PartialEq)]
enum Vowel {
    /// The consonant's built-in `a`, which Nepali often does not pronounce.
    Inherent,
    Explicit(&'static str),
    /// A consonant closed by a virama (`सम्राट्`).
    None,
}

struct Syllable {
    onset: String,
    vowel: Vowel,
    /// Part of a consonant cluster (`र्व`), whose `a` is always pronounced.
    conjunct: bool,
    coda: String,
}

fn syllables(word: &[char]) -> Vec<Syllable> {
    let mut out: Vec<Syllable> = Vec::new();
    let mut i = 0;
    while i < word.len() {
        let c = word[i];
        if let Some(roman) = consonant(c) {
            let mut cluster = vec![roman];
            i += 1;
            while i + 1 < word.len() && word[i] == VIRAMA && consonant(word[i + 1]).is_some() {
                cluster.push(consonant(word[i + 1]).unwrap_or(""));
                i += 2;
            }
            let mut onset = cluster.concat();
            if onset.contains("jny") {
                onset = onset.replace("jny", "gy"); // ज्ञ
            }
            let vowel = if i < word.len() && word[i] == VIRAMA {
                i += 1;
                Vowel::None
            } else if let Some(m) = word.get(i).copied().and_then(matra) {
                i += 1;
                Vowel::Explicit(m)
            } else {
                Vowel::Inherent
            };
            out.push(Syllable { onset, vowel, conjunct: cluster.len() > 1, coda: String::new() });
        } else if let Some(v) = independent_vowel(c) {
            out.push(Syllable { onset: String::new(), vowel: Vowel::Explicit(v), conjunct: false, coda: String::new() });
            i += 1;
        } else {
            match c {
                'ं' | 'ँ' => {
                    if let Some(last) = out.last_mut() {
                        last.coda.push('n');
                    }
                }
                'ः' => {
                    if let Some(last) = out.last_mut() {
                        last.coda.push('h');
                    }
                }
                _ => {}
            }
            i += 1;
        }
    }
    out
}

/// Consonants that can close a syllable in the middle of a word (`सुन-सरी`,
/// `दक्षिण-काली`). Any other consonant keeps its `a` there: `खतिवडा` is
/// `Khatiwada`, never `Khatiwda`.
fn can_close_syllable(onset: &str) -> bool {
    matches!(onset, "n" | "m" | "ng" | "r" | "l")
}

/// Which inherent `a`s are silent. Right to left, so each decision sees its
/// right-hand neighbour's final state. The last syllable's `a` is always
/// dropped (`दिपक` -> `Dipak`). A middle one is dropped only on a consonant
/// that can close a syllable, between two pronounced vowels
/// (`दक्षिणकाली` -> `Dakshinkali`, `सुनसरी` -> `Sunsari`). The first syllable
/// and clusters keep theirs (`पार्वती` -> `Parwati`, `लोप्चन` -> `Lopchan`).
fn silent_schwas(syllables: &[Syllable]) -> Vec<bool> {
    let n = syllables.len();
    let mut silent = vec![false; n];
    for i in (1..n).rev() {
        let s = &syllables[i];
        if s.vowel != Vowel::Inherent || s.conjunct || !s.coda.is_empty() {
            continue;
        }
        silent[i] = if i == n - 1 {
            true
        } else if !can_close_syllable(&s.onset) {
            false
        } else {
            let prev_has_vowel = syllables[i - 1].vowel != Vowel::None;
            let next_has_vowel = !silent[i + 1] && syllables[i + 1].vowel != Vowel::None;
            prev_has_vowel && next_has_vowel
        };
    }
    silent
}

fn transliterate_word(word: &[char]) -> String {
    let syllables = syllables(word);
    let silent = silent_schwas(&syllables);
    let mut out = String::new();
    for (syllable, silent) in syllables.iter().zip(silent) {
        // `व` is `w` before a back/open vowel (`Khatiwada`, `Swagat`) and `v`
        // before a front one (`Devi`, `Vivek`) or when it closes a word
        // (`Shiv`).
        let back_vowel = match &syllable.vowel {
            Vowel::Inherent => !silent,
            Vowel::Explicit(v) => matches!(*v, "a" | "u" | "o" | "au"),
            Vowel::None => false,
        };
        match syllable.onset.strip_suffix('v') {
            Some(head) if back_vowel => {
                out.push_str(head);
                out.push('w');
            }
            _ => out.push_str(&syllable.onset),
        }
        match &syllable.vowel {
            Vowel::Inherent if !silent => out.push('a'),
            Vowel::Explicit(v) => out.push_str(v),
            _ => {}
        }
        out.push_str(&syllable.coda);
    }
    out
}

fn capitalize(text: &str) -> String {
    let mut chars = text.chars();
    chars
        .next()
        .map(|first| first.to_uppercase().collect::<String>() + chars.as_str())
        .unwrap_or_default()
}

fn is_word_char(c: char) -> bool {
    ('\u{0900}'..='\u{097F}').contains(&c) && !is_devanagari_digit(c) && c != '।'
}

/// Applies `convert` to every Devanagari word in `text`, converts Devanagari
/// digits to ASCII, and leaves everything else (Latin, `-`, `,`) alone. A `.`
/// inside a run belongs to the word, so abbreviations like `मा.वि.` stay whole.
fn map_words(text: &str, convert: impl Fn(&str) -> String) -> String {
    let chars: Vec<char> = text.chars().collect();
    let mut out = String::new();
    let mut i = 0;
    while i < chars.len() {
        let c = chars[i];
        if is_devanagari_digit(c) {
            out.push(char::from(b'0' + (c as u32 - '०' as u32) as u8));
            i += 1;
        } else if is_word_char(c) {
            let start = i;
            while i < chars.len()
                && (is_word_char(chars[i]) || (chars[i] == '.' && i > start))
            {
                i += 1;
            }
            // A dot that ends the run is only part of it if it closes an
            // abbreviation (`मा.वि.`), not a sentence.
            let word: String = chars[start..i].iter().collect();
            out.push_str(&convert(&word));
        } else {
            out.push(c);
            i += 1;
        }
    }
    out
}

/// Names of people: transliteration only, each word capitalised.
pub fn transliterate_name(text: &str) -> String {
    map_words(text, |word| {
        let letters: Vec<char> = word.chars().filter(|c| *c != '.').collect();
        capitalize(&transliterate_word(&letters))
    })
}

/// Places and terms: dictionary first, transliteration for the rest.
pub fn translate_place(text: &str) -> String {
    map_words(text, |word| {
        let key = dictionary_key(word);
        if let Some(english) = DICTIONARY.get(key.as_str()) {
            return (*english).to_owned();
        }
        let letters: Vec<char> = word.chars().filter(|c| *c != '.').collect();
        capitalize(&transliterate_word(&letters))
    })
}

/// Consonant skeleton, so a misread vowel sign still finds the entry.
fn dictionary_key(word: &str) -> String {
    word.chars()
        .filter(|c| {
            is_word_char(*c)
                && !matches!(c,
                    '\u{0900}'..='\u{0903}' | '\u{093A}'..='\u{094F}' | '\u{0951}'..='\u{0957}'
                    | '\u{0962}' | '\u{0963}' | '\u{200C}' | '\u{200D}')
        })
        .collect()
}

static DICTIONARY: LazyLock<HashMap<String, &'static str>> = LazyLock::new(|| {
    ENTRIES
        .iter()
        .map(|(nepali, english)| (dictionary_key(nepali), *english))
        .collect()
});

/// `(Nepali, English)`. Several spellings of one place are listed because the
/// card, the recognizer and the official gazette do not agree (`काठमाडौं` /
/// `काठमाण्डौ`). Lookup ignores vowel signs, so only consonants must match.
const ENTRIES: &[(&str, &str)] = &[
    // Local-level and address terms.
    ("महानगरपालिका", "Metropolitan City"),
    ("उपमहानगरपालिका", "Sub-Metropolitan City"),
    ("नगरपालिका", "Municipality"),
    ("गाउँपालिका", "Rural Municipality"),
    ("गाउपालिका", "Rural Municipality"),
    ("वडा", "Ward"),
    ("टोल", "Tole"),
    // Schools and buildings (polling stations).
    ("मा.वि.", "Secondary School"),
    ("नि.मा.वि.", "Lower Secondary School"),
    ("उ.मा.वि.", "Higher Secondary School"),
    ("प्रा.वि.", "Primary School"),
    ("आ.वि.", "Basic School"),
    ("माध्यमिक", "Secondary"),
    ("निम्नमाध्यमिक", "Lower Secondary"),
    ("उच्चमाध्यमिक", "Higher Secondary"),
    ("प्राथमिक", "Primary"),
    ("आधारभूत", "Basic"),
    ("विद्यालय", "School"),
    ("क्याम्पस", "Campus"),
    ("कार्यालय", "Office"),
    ("कायलिय", "Office"), // as the recognizer often reads कार्यालय
    ("आन्तरिक", "Inland"),
    ("राजस्व", "Revenue"),
    ("विभाग", "Department"),
    ("विराटनगर", "Biratnagar"),
    ("विटाटनगर", "Biratnagar"), // recognizer misread of विराटनगर
    ("बिराटनगर", "Biratnagar"),
    ("भवन", "Building"),
    ("सामुदायिक", "Community"),
    ("बहुमुखी", "Multipurpose"),
    // Provinces.
    ("कोशी", "Koshi"),
    ("मधेश", "Madhesh"),
    ("बागमती", "Bagmati"),
    ("गण्डकी", "Gandaki"),
    ("लुम्बिनी", "Lumbini"),
    ("कर्णाली", "Karnali"),
    ("सुदूरपश्चिम", "Sudurpashchim"),
    ("प्रदेश", "Province"),
    ("नेपाल", "Nepal"),
    // Districts.
    ("ताप्लेजुङ", "Taplejung"),
    ("पाँचथर", "Panchthar"),
    ("इलाम", "Ilam"),
    ("झापा", "Jhapa"),
    ("मोरङ", "Morang"),
    ("सुनसरी", "Sunsari"),
    ("धनकुटा", "Dhankuta"),
    ("तेह्रथुम", "Terhathum"),
    ("संखुवासभा", "Sankhuwasabha"),
    ("भोजपुर", "Bhojpur"),
    ("खोटाङ", "Khotang"),
    ("ओखलढुङ्गा", "Okhaldhunga"),
    ("उदयपुर", "Udayapur"),
    ("सोलुखुम्बु", "Solukhumbu"),
    ("सप्तरी", "Saptari"),
    ("सिराहा", "Siraha"),
    ("धनुषा", "Dhanusha"),
    ("महोत्तरी", "Mahottari"),
    ("सर्लाही", "Sarlahi"),
    ("रौतहट", "Rautahat"),
    ("बारा", "Bara"),
    ("पर्सा", "Parsa"),
    ("दोलखा", "Dolakha"),
    ("रामेछाप", "Ramechhap"),
    ("सिन्धुली", "Sindhuli"),
    ("काभ्रेपलाञ्चोक", "Kavrepalanchok"),
    ("काभ्रे", "Kavrepalanchok"),
    ("ललितपुर", "Lalitpur"),
    ("भक्तपुर", "Bhaktapur"),
    ("काठमाडौं", "Kathmandu"),
    ("काठमाडौँ", "Kathmandu"),
    ("काठमाण्डौ", "Kathmandu"),
    ("काठमान्डु", "Kathmandu"),
    ("काठमाडौ", "Kathmandu"),
    ("नुवाकोट", "Nuwakot"),
    ("रसुवा", "Rasuwa"),
    ("धादिङ", "Dhading"),
    ("मकवानपुर", "Makwanpur"),
    ("चितवन", "Chitwan"),
    ("सिन्धुपाल्चोक", "Sindhupalchok"),
    ("गोरखा", "Gorkha"),
    ("लमजुङ", "Lamjung"),
    ("तनहुँ", "Tanahun"),
    ("तनहुं", "Tanahun"),
    ("स्याङ्जा", "Syangja"),
    ("कास्की", "Kaski"),
    ("मनाङ", "Manang"),
    ("मुस्ताङ", "Mustang"),
    ("म्याग्दी", "Myagdi"),
    ("पर्वत", "Parbat"),
    ("बाग्लुङ", "Baglung"),
    ("नवलपुर", "Nawalpur"),
    ("नवलपरासी", "Nawalparasi"),
    ("परासी", "Parasi"),
    ("रुपन्देही", "Rupandehi"),
    ("कपिलवस्तु", "Kapilvastu"),
    ("पाल्पा", "Palpa"),
    ("अर्घाखाँची", "Arghakhanchi"),
    ("गुल्मी", "Gulmi"),
    ("प्युठान", "Pyuthan"),
    ("रोल्पा", "Rolpa"),
    ("रुकुम", "Rukum"),
    ("दाङ", "Dang"),
    ("बाँके", "Banke"),
    ("बर्दिया", "Bardiya"),
    ("सल्यान", "Salyan"),
    ("सुर्खेत", "Surkhet"),
    ("दैलेख", "Dailekh"),
    ("जाजरकोट", "Jajarkot"),
    ("डोल्पा", "Dolpa"),
    ("जुम्ला", "Jumla"),
    ("कालिकोट", "Kalikot"),
    ("मुगु", "Mugu"),
    ("हुम्ला", "Humla"),
    ("बाजुरा", "Bajura"),
    ("बझाङ", "Bajhang"),
    ("अछाम", "Achham"),
    ("डोटी", "Doti"),
    ("कैलाली", "Kailali"),
    ("कञ्चनपुर", "Kanchanpur"),
    ("डडेल्धुरा", "Dadeldhura"),
    ("बैतडी", "Baitadi"),
    ("दार्चुला", "Darchula"),
    // Old zones, still printed on older cards.
    ("जनकपुर", "Janakpur"),
    ("मेची", "Mechi"),
    ("सगरमाथा", "Sagarmatha"),
    ("नारायणी", "Narayani"),
    ("धौलागिरी", "Dhaulagiri"),
    ("राप्ती", "Rapti"),
    ("भेरी", "Bheri"),
    ("सेती", "Seti"),
    ("महाकाली", "Mahakali"),
];

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn transliterates_the_sample_names() {
        assert_eq!(transliterate_name("पिटर लामा"), "Pitar Lama");
        assert_eq!(transliterate_name("दिपक"), "Dipak");
        assert_eq!(transliterate_name("पार्वती"), "Parwati");
        assert_eq!(transliterate_name("शुशिला लोप्चन"), "Shushila Lopchan");
    }

    #[test]
    fn silent_schwa_rules() {
        assert_eq!(transliterate_name("राम"), "Ram");
        assert_eq!(transliterate_name("कमल"), "Kamal");
        assert_eq!(transliterate_name("सुजन"), "Sujan");
        assert_eq!(transliterate_name("प्रेम"), "Prem");
        assert_eq!(transliterate_name("दक्षिणकाली"), "Dakshinkali");
        assert_eq!(transliterate_name("ज्ञान"), "Gyan");
        assert_eq!(transliterate_name("सुनसरी"), "Sunsari");
        assert_eq!(transliterate_name("खतिवडा"), "Khatiwada");
        assert_eq!(transliterate_name("प्रजुल खतिवडा"), "Prajul Khatiwada");
        assert_eq!(transliterate_name("गुरुङ"), "Gurung");
        assert_eq!(transliterate_name("शिव"), "Shiv");
        assert_eq!(transliterate_name("विवेक"), "Vivek");
        assert_eq!(transliterate_name("देवी"), "Devi");
        assert_eq!(transliterate_name("स्वागत"), "Swagat");
        assert_eq!(transliterate_name("धनबहादुर"), "Dhanbahadur");
    }

    #[test]
    fn translates_places_from_the_dictionary() {
        assert_eq!(translate_place("काठमाण्डौ"), "Kathmandu");
        assert_eq!(translate_place("काठमाडौं"), "Kathmandu");
        assert_eq!(translate_place("मोरङ"), "Morang");
        assert_eq!(translate_place("सर्लाही"), "Sarlahi");
    }

    #[test]
    fn translates_the_pan_issuing_office() {
        assert_eq!(
            translate_place("आन्तरिक राजस्व कार्यालय विराटनगर"),
            "Inland Revenue Office Biratnagar"
        );
        assert_eq!(
            translate_place("आन्तरिक राजस्व कायलिय विटाटनगर"),
            "Inland Revenue Office Biratnagar"
        );
    }

    #[test]
    fn translates_a_whole_address_and_polling_station() {
        assert_eq!(
            translate_place("दक्षिणकाली नगरपालिका-९, काठमाण्डौ"),
            "Dakshinkali Municipality-9, Kathmandu"
        );
        assert_eq!(
            translate_place("चम्पादेवि मा.वि. बोसन"),
            "Champadevi Secondary School Bosan"
        );
    }

    #[test]
    fn dictionary_survives_misread_vowel_signs() {
        // Only the consonants have to be right.
        assert_eq!(translate_place("नगरपालीका"), "Municipality");
        assert_eq!(translate_place("गाउपालिका"), "Rural Municipality");
    }

    #[test]
    fn names_never_hit_the_dictionary() {
        // `बारा` is a district, but as a person's name it is just letters.
        assert_eq!(transliterate_name("बारा"), "Bara");
        assert_eq!(translate_place("बारा"), "Bara");
        assert_eq!(transliterate_name("पर्वत"), "Parwat");
    }

    #[test]
    fn leaves_latin_and_punctuation_alone_and_converts_digits() {
        assert_eq!(translate_place("Ward ३, काठमाडौं"), "Ward 3, Kathmandu");
        assert_eq!(translate_place(""), "");
    }
}
