//! The Morse alphabet (ITU-R M.1677 letters, figures and punctuation, plus
//! the usual amateur procedure signs) as a lookup on element patterns.
//!
//! A pattern is kept as `(bits, len)`: element `i` (first sent = bit
//! `len - 1 - i`) is 1 for a dash, 0 for a dot.

/// Longest pattern that can still be a sign (the error sign has 8 dots).
pub const MAX_ELEMENTS: u8 = 9;

/// Shown for an element pattern that is no sign: never guessed.
pub const UNKNOWN: &str = "*";

/// (pattern as dots and dashes, text shown). Procedure signs whose pattern
/// is also a punctuation mark are shown as the procedure sign, the meaning
/// they have in amateur traffic (`-.--.` is KN, not "(").
const TABLE: &[(&str, &str)] = &[
    (".-", "A"),
    ("-...", "B"),
    ("-.-.", "C"),
    ("-..", "D"),
    (".", "E"),
    ("..-.", "F"),
    ("--.", "G"),
    ("....", "H"),
    ("..", "I"),
    (".---", "J"),
    ("-.-", "K"),
    (".-..", "L"),
    ("--", "M"),
    ("-.", "N"),
    ("---", "O"),
    (".--.", "P"),
    ("--.-", "Q"),
    (".-.", "R"),
    ("...", "S"),
    ("-", "T"),
    ("..-", "U"),
    ("...-", "V"),
    (".--", "W"),
    ("-..-", "X"),
    ("-.--", "Y"),
    ("--..", "Z"),
    ("-----", "0"),
    (".----", "1"),
    ("..---", "2"),
    ("...--", "3"),
    ("....-", "4"),
    (".....", "5"),
    ("-....", "6"),
    ("--...", "7"),
    ("---..", "8"),
    ("----.", "9"),
    (".-.-.-", "."),
    ("--..--", ","),
    ("..--..", "?"),
    (".----.", "'"),
    ("-.-.--", "!"),
    ("-..-.", "/"),
    ("-.--.-", ")"),
    ("---...", ":"),
    ("-.-.-.", ";"),
    ("-...-", "="),
    (".-.-.", "+"),
    ("-....-", "-"),
    ("..--.-", "_"),
    (".-..-.", "\""),
    ("...-..-", "$"),
    (".--.-.", "@"),
    ("-.--.", "<KN>"),
    (".-...", "<AS>"),
    ("...-.-", "<SK>"),
    ("...-.", "<SN>"),
    ("-.-.-", "<KA>"),
    ("...---...", "<SOS>"),
    ("........", "<HH>"),
];

fn index(bits: u16, len: u8) -> usize {
    ((1u16 << len) | bits) as usize
}

/// Lookup table indexed by `(1 << len) | bits`.
pub struct Alphabet {
    by_code: Vec<Option<&'static str>>,
}

impl Default for Alphabet {
    fn default() -> Self {
        Self::new()
    }
}

impl Alphabet {
    pub fn new() -> Self {
        let mut by_code = vec![None; 1 << (MAX_ELEMENTS + 1)];
        for &(p, t) in TABLE {
            let (bits, len) = parse(p);
            by_code[index(bits, len)] = Some(t);
        }
        Alphabet { by_code }
    }

    /// The sign for a pattern, `None` if it is no sign.
    pub fn lookup(&self, bits: u16, len: u8) -> Option<&'static str> {
        if len == 0 || len > MAX_ELEMENTS {
            return None;
        }
        self.by_code[index(bits, len)]
    }
}

/// Pattern of a dot/dash string.
pub fn parse(p: &str) -> (u16, u8) {
    let mut bits = 0u16;
    for c in p.chars() {
        bits = (bits << 1) | u16::from(c == '-');
    }
    (bits, p.len() as u8)
}

/// Dot/dash string of a character (upper case), for the generator.
pub fn pattern_of(c: char) -> Option<&'static str> {
    let mut b = [0u8; 4];
    let s: &str = c.to_ascii_uppercase().encode_utf8(&mut b);
    TABLE.iter().find(|(_, t)| *t == s).map(|(p, _)| *p)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn table_has_no_duplicate_patterns_and_round_trips() {
        let a = Alphabet::new();
        for (i, &(p, t)) in TABLE.iter().enumerate() {
            assert!(TABLE[..i].iter().all(|(q, _)| *q != p), "duplicate {p}");
            let (b, l) = parse(p);
            assert_eq!(a.lookup(b, l), Some(t));
        }
        assert_eq!(pattern_of('q'), Some("--.-"));
        assert_eq!(pattern_of('/'), Some("-..-."));
        let (b, l) = parse("..--");
        assert_eq!(a.lookup(b, l), None);
    }
}
