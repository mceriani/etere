//! Character sets of the labels and of the station text: EBU Latin (ETSI
//! TS 101 756 annex C, charset 0), UCS-2 (6), UTF-8 (15).

/// EBU Latin based repertoire (ETSI TS 101 756 annex C): the Unicode code
/// point of each byte, 0 where the byte is not a character (0x00, 0x0A, 0x0B,
/// 0x1F). Generated from the table of the norm, not typed by hand.
pub(crate) const EBU_LATIN: [u16; 256] = [
    0x0000, 0x0118, 0x012E, 0x0172, 0x0102, 0x0116, 0x010E, 0x0218,
    0x021A, 0x010A, 0x0000, 0x0000, 0x0120, 0x0139, 0x017B, 0x0143,
    0x0105, 0x0119, 0x012F, 0x0173, 0x0103, 0x0117, 0x010F, 0x0219,
    0x021B, 0x010B, 0x0147, 0x011A, 0x0121, 0x013A, 0x017C, 0x0000,
    0x0020, 0x0021, 0x0022, 0x0023, 0x0142, 0x0025, 0x0026, 0x0027,
    0x0028, 0x0029, 0x002A, 0x002B, 0x002C, 0x002D, 0x002E, 0x002F,
    0x0030, 0x0031, 0x0032, 0x0033, 0x0034, 0x0035, 0x0036, 0x0037,
    0x0038, 0x0039, 0x003A, 0x003B, 0x003C, 0x003D, 0x003E, 0x003F,
    0x0040, 0x0041, 0x0042, 0x0043, 0x0044, 0x0045, 0x0046, 0x0047,
    0x0048, 0x0049, 0x004A, 0x004B, 0x004C, 0x004D, 0x004E, 0x004F,
    0x0050, 0x0051, 0x0052, 0x0053, 0x0054, 0x0055, 0x0056, 0x0057,
    0x0058, 0x0059, 0x005A, 0x005B, 0x016E, 0x005D, 0x0141, 0x005F,
    0x0104, 0x0061, 0x0062, 0x0063, 0x0064, 0x0065, 0x0066, 0x0067,
    0x0068, 0x0069, 0x006A, 0x006B, 0x006C, 0x006D, 0x006E, 0x006F,
    0x0070, 0x0071, 0x0072, 0x0073, 0x0074, 0x0075, 0x0076, 0x0077,
    0x0078, 0x0079, 0x007A, 0x00AB, 0x016F, 0x00BB, 0x013D, 0x0126,
    0x00E1, 0x00E0, 0x00E9, 0x00E8, 0x00ED, 0x00EC, 0x00F3, 0x00F2,
    0x00FA, 0x00F9, 0x00D1, 0x00C7, 0x015E, 0x00DF, 0x00A1, 0x0178,
    0x00E2, 0x00E4, 0x00EA, 0x00EB, 0x00EE, 0x00EF, 0x00F4, 0x00F6,
    0x00FB, 0x00FC, 0x00F1, 0x00E7, 0x015F, 0x011F, 0x0131, 0x00FF,
    0x0136, 0x0145, 0x00A9, 0x0122, 0x011E, 0x011B, 0x0148, 0x0151,
    0x0150, 0x20AC, 0x00A3, 0x0024, 0x0100, 0x0112, 0x012A, 0x016A,
    0x0137, 0x0146, 0x013B, 0x0123, 0x013C, 0x0130, 0x0144, 0x0171,
    0x0170, 0x00BF, 0x013E, 0x00B0, 0x0101, 0x0113, 0x012B, 0x016B,
    0x00C1, 0x00C0, 0x00C9, 0x00C8, 0x00CD, 0x00CC, 0x00D3, 0x00D2,
    0x00DA, 0x00D9, 0x0158, 0x010C, 0x0160, 0x017D, 0x00D0, 0x013F,
    0x00C2, 0x00C4, 0x00CA, 0x00CB, 0x00CE, 0x00CF, 0x00D4, 0x00D6,
    0x00DB, 0x00DC, 0x0159, 0x010D, 0x0161, 0x017E, 0x0111, 0x0140,
    0x00C3, 0x00C5, 0x00C6, 0x0152, 0x0177, 0x00DD, 0x00D5, 0x00D8,
    0x00DE, 0x014A, 0x0154, 0x0106, 0x015A, 0x0179, 0x0164, 0x00F0,
    0x00E3, 0x00E5, 0x00E6, 0x0153, 0x0175, 0x00FD, 0x00F5, 0x00F8,
    0x00FE, 0x014B, 0x0155, 0x0107, 0x015B, 0x017A, 0x0165, 0x0127,
];

/// The character of one EBU Latin byte; U+FFFD for the four bytes that are
/// not characters (0x00, 0x0A, 0x0B, 0x1F: their meaning depends on where
/// they are, see [`decode_label`] and [`decode_text`]).
pub fn ebu_latin(b: u8) -> char {
    match EBU_LATIN[b as usize] {
        0 => char::REPLACEMENT_CHARACTER,
        u => char::from_u32(u as u32).unwrap_or(char::REPLACEMENT_CHARACTER),
    }
}

/// Characters of `bytes` in `charset` (other character sets: as EBU Latin);
/// `ctl(byte)` decides what the four special bytes give.
fn decode(bytes: &[u8], charset: u8, ctl: fn(u8) -> Option<char>) -> String {
    let special = |b: u8| matches!(b, 0x00 | 0x0A | 0x0B | 0x1F);
    match charset {
        15 => {
            let mut s = String::with_capacity(bytes.len());
            for c in String::from_utf8_lossy(bytes).chars() {
                if (c as u32) < 0x80 && special(c as u8) {
                    s.extend(ctl(c as u8));
                } else {
                    s.push(c);
                }
            }
            s
        }
        6 => {
            let units: Vec<u16> = bytes.as_chunks::<2>().0.iter().map(|p| u16::from_be_bytes(*p)).collect();
            let mut s = String::with_capacity(units.len());
            for c in char::decode_utf16(units.iter().copied()).map(|r| r.unwrap_or(char::REPLACEMENT_CHARACTER)) {
                if (c as u32) < 0x80 && special(c as u8) {
                    s.extend(ctl(c as u8));
                } else {
                    s.push(c);
                }
            }
            s
        }
        _ => {
            let mut s = String::with_capacity(bytes.len());
            for &b in bytes {
                if special(b) {
                    s.extend(ctl(b));
                } else {
                    s.push(ebu_latin(b));
                }
            }
            s
        }
    }
}

/// A label of the FIC (16 bytes): the four special bytes are spaces; the
/// trailing spaces go.
pub fn decode_label(bytes: &[u8], charset: u8) -> String {
    decode(bytes, charset, |_| Some(' ')).trim_end().to_string()
}

/// A station text (dynamic label): line break and end of headline are
/// spaces, the word break and 0x00 nothing.
pub fn decode_text(bytes: &[u8], charset: u8) -> String {
    decode(bytes, charset, |b| if b == 0x0A || b == 0x0B { Some(' ') } else { None })
}

/// `n` characters of a station text from the character `from`, counted as
/// sent (the control characters count, and are then treated as in
/// [`decode_text`]). `None` if they are not all inside the text.
pub fn cut_text(bytes: &[u8], charset: u8, from: usize, n: usize) -> Option<String> {
    let all: Vec<char> = decode(bytes, charset, |b| Some(b as char)).chars().collect();
    let piece: String = all.get(from..from + n)?.iter().collect();
    Some(piece.replace(['\n', '\u{b}'], " ").replace(['\0', '\u{1f}'], ""))
}

/// Encodes ASCII-only text as EBU Latin (the synthetic transmitter).
pub fn ebu_encode_ascii(s: &str) -> Vec<u8> {
    s.bytes().collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ebu_latin_table() {
        assert_eq!(ebu_latin(0x24), '\u{0142}');
        assert_eq!(ebu_latin(0x81), '\u{00E0}');
        assert_eq!(ebu_latin(0x83), '\u{00E8}');
        assert_eq!(ebu_latin(0xA9), '\u{20AC}');
        assert_eq!(ebu_latin(0xAB), '\u{0024}');
        assert_eq!(ebu_latin(0x7F), '\u{0126}');
        assert_eq!(ebu_latin(0x41), 'A');
        let defined = (0..=255u8).filter(|&b| ebu_latin(b) != char::REPLACEMENT_CHARACTER).count();
        assert_eq!(defined, 252);
        for b in [0x00u8, 0x0A, 0x0B, 0x1F] {
            assert_eq!(ebu_latin(b), char::REPLACEMENT_CHARACTER);
        }
    }

    #[test]
    fn labels_and_texts() {
        assert_eq!(decode_label(b"RADIO\x00\x00\x00", 0), "RADIO");
        assert_eq!(decode_label(b"A\x0AB\x1FC\x0BD   ", 0), "A B C D");
        assert_eq!(decode_text(b"A\x0AB\x1FC\x0BD\x00", 0), "A BC D");
        assert_eq!(decode_text(&[b'C', b'i', b't', b't', 0x81, b' ', 0x83], 0), "Citt\u{e0} \u{e8}");
        assert_eq!(decode_text("Caff\u{e8}\n!".as_bytes(), 15), "Caff\u{e8} !");
        assert_eq!(decode_text(&[0x00, 0x41, 0x00, 0xE8], 6), "A\u{e8}");
        // By characters, not octets; control characters count.
        assert_eq!(cut_text("Caff\u{e8} - \u{1f}T\u{ec}tolo".as_bytes(), 15, 0, 5).as_deref(), Some("Caff\u{e8}"));
        assert_eq!(cut_text("Caff\u{e8} - \u{1f}T\u{ec}tolo".as_bytes(), 15, 8, 7).as_deref(), Some("T\u{ec}tolo"));
        assert_eq!(cut_text(b"Short", 0, 3, 3), None);
    }
}
