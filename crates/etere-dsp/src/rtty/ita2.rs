//! ITA2 (Baudot-Murray) code: 5 bits, letters and figures cases switched by
//! LTRS (11111) and FIGS (11011). Figures as in ITA2; the national-use
//! positions (F, G, H) and "who are you" (D) are shown as in the common
//! amateur teleprinter tables.

pub const LTRS: u8 = 0x1F;
pub const FIGS: u8 = 0x1B;
pub const SPACE: u8 = 0x04;
pub const CR: u8 = 0x08;
pub const LF: u8 = 0x02;
pub const NUL: u8 = 0x00;

/// (code, letter, figure).
const TABLE: &[(u8, char, &str)] = &[
    (0x03, 'A', "-"),
    (0x19, 'B', "?"),
    (0x0E, 'C', ":"),
    (0x09, 'D', "$"),
    (0x01, 'E', "3"),
    (0x0D, 'F', "!"),
    (0x1A, 'G', "&"),
    (0x14, 'H', "#"),
    (0x06, 'I', "8"),
    (0x0B, 'J', "<BEL>"),
    (0x0F, 'K', "("),
    (0x12, 'L', ")"),
    (0x1C, 'M', "."),
    (0x0C, 'N', ","),
    (0x18, 'O', "9"),
    (0x16, 'P', "0"),
    (0x17, 'Q', "1"),
    (0x0A, 'R', "4"),
    (0x05, 'S', "'"),
    (0x10, 'T', "5"),
    (0x07, 'U', "7"),
    (0x1E, 'V', "="),
    (0x13, 'W', "2"),
    (0x1D, 'X', "/"),
    (0x15, 'Y', "6"),
    (0x11, 'Z', "+"),
];

/// Text of a code in a case; None for the controls handled by the caller.
pub fn text(code: u8, figures: bool) -> Option<&'static str> {
    match code {
        SPACE => Some(" "),
        LF => Some("\n"),
        CR | NUL | LTRS | FIGS => None,
        _ => TABLE.iter().find(|e| e.0 == code).map(|e| if figures { e.2 } else { letter_str(e.1) }),
    }
}

fn letter_str(c: char) -> &'static str {
    const L: [&str; 26] = [
        "A", "B", "C", "D", "E", "F", "G", "H", "I", "J", "K", "L", "M", "N", "O", "P", "Q", "R", "S", "T", "U", "V", "W", "X", "Y", "Z",
    ];
    L[(c as u8 - b'A') as usize]
}

/// Code and case of a character for the generator (letters, digits, the
/// figures above and space).
pub fn encode(c: char) -> Option<(u8, Option<bool>)> {
    if c == ' ' {
        return Some((SPACE, None));
    }
    let up = c.to_ascii_uppercase();
    if up.is_ascii_uppercase() {
        return TABLE.iter().find(|e| e.1 == up).map(|e| (e.0, Some(false)));
    }
    let mut b = [0u8; 4];
    let s: &str = c.encode_utf8(&mut b);
    TABLE.iter().find(|e| e.2 == s).map(|e| (e.0, Some(true)))
}

/// Letters/figures state machine.
#[derive(Clone, Copy, Debug, Default)]
pub struct Shift {
    pub figures: bool,
    /// Unshift on space (amateur option): a space returns to letters.
    pub usos: bool,
}

impl Shift {
    /// Text of a received code, updating the case.
    pub fn feed(&mut self, code: u8) -> Option<&'static str> {
        match code {
            LTRS => {
                self.figures = false;
                None
            }
            FIGS => {
                self.figures = true;
                None
            }
            _ => {
                let t = text(code, self.figures);
                if code == SPACE && self.usos {
                    self.figures = false;
                }
                t
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn codes_are_unique_and_round_trip() {
        for (i, e) in TABLE.iter().enumerate() {
            assert!(TABLE[..i].iter().all(|f| f.0 != e.0));
            assert_eq!(encode(e.1), Some((e.0, Some(false))));
            assert_eq!(text(e.0, false), Some(letter_str(e.1)));
        }
        assert_eq!(encode('7'), Some((0x07, Some(true))));
        let mut s = Shift::default();
        assert_eq!(s.feed(FIGS), None);
        assert_eq!(s.feed(0x10), Some("5"));
        assert_eq!(s.feed(LTRS), None);
        assert_eq!(s.feed(0x10), Some("T"));
    }
}
