//! The 77-bit FT8 message: unpacking of the supported types into text and
//! packing (used by the synthetic transmitter and the tests).
//!
//! Supported: standard messages (i3 = 1 with /R, i3 = 2 with /P: two
//! 28-bit call fields, a grid or report, R, RRR, RR73, 73), free text
//! (i3 = 0, n3 = 0), telemetry (i3 = 0, n3 = 5, shown as hexadecimal) and
//! non-standard call signs (i3 = 4). Every other type is reported as not
//! decoded, with its 77 bits in hexadecimal.
//!
//! Bit layout (first bit = bit 76 of the integer):
//! * i3 = 1/2: c28 r1 c28 r1 R1 g15 i3
//! * i3 = 4:   h12 c58 h1 r2 c1 i3
//! * i3 = 0:   f71 n3 i3

use std::fmt::Write as _;

/// Tokens before the hashed and the standard call signs in a c28 field.
pub const NTOKENS: u32 = 2_063_592;
/// Number of 22-bit hash values.
pub const MAX22: u32 = 4_194_304;
/// Number of 4-character grids.
pub const MAXGRID4: u32 = 32_400;
/// Multiplier of the call-sign hash.
const HASH_MUL: u64 = 47_055_833_459;

/// Character tables.
const ALNUM_SPACE_SLASH: &[u8; 38] = b" 0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ/";
const ALNUM_SPACE: &[u8; 37] = b" 0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ";
const ALNUM: &[u8; 36] = b"0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ";
const LETTERS_SPACE: &[u8; 27] = b" ABCDEFGHIJKLMNOPQRSTUVWXYZ";
const FREE_TEXT: &[u8; 42] = b" 0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ+-./?";

const MASK77: u128 = (1u128 << 77) - 1;

fn field(p: u128, start: u32, width: u32) -> u128 {
    (p >> (77 - start - width)) & ((1u128 << width) - 1)
}

fn idx(table: &[u8], c: u8) -> Option<usize> {
    table.iter().position(|&t| t == c)
}

/// 22-bit hash of a call sign (up to 11 characters of the 38-symbol table,
/// left-aligned, padded with spaces).
pub fn hash22(call: &str) -> Option<u32> {
    let b = call.trim().as_bytes();
    if b.is_empty() || b.len() > 11 {
        return None;
    }
    let mut n: u64 = 0;
    for i in 0..11 {
        let c = b.get(i).copied().unwrap_or(b' ');
        n = n * 38 + idx(ALNUM_SPACE_SLASH, c)? as u64;
    }
    Some((n.wrapping_mul(HASH_MUL) >> 42) as u32 & 0x3F_FFFF)
}

/// Call signs heard in plain text during a run, by 22-bit hash (the 12-
/// and 10-bit hashes are its top bits).
#[derive(Default, Clone)]
pub struct HashBook {
    calls: Vec<(u32, String)>,
}

impl HashBook {
    pub fn learn(&mut self, call: &str) {
        let call = call.trim();
        if call.len() < 3 || call.starts_with('<') {
            return;
        }
        if let Some(h) = hash22(call) {
            if let Some(e) = self.calls.iter_mut().find(|e| e.0 == h) {
                e.1 = call.to_string();
            } else {
                self.calls.push((h, call.to_string()));
            }
        }
    }
    pub fn len(&self) -> usize {
        self.calls.len()
    }
    pub fn is_empty(&self) -> bool {
        self.calls.is_empty()
    }
    fn find(&self, hash: u32, bits: u32) -> Option<&str> {
        let shift = 22 - bits;
        let mut it = self.calls.iter().filter(|e| e.0 >> shift == hash);
        let first = it.next()?;
        // Two learned calls with the same short hash: not shown as known.
        if it.next().is_some() {
            return None;
        }
        Some(&first.1)
    }
    fn show(&self, hash: u32, bits: u32) -> String {
        match self.find(hash, bits) {
            Some(c) => format!("<{c}>"),
            None => "<...>".to_string(),
        }
    }
}

/// What a 77-bit message says.
#[derive(Clone, Debug, PartialEq)]
pub struct Unpacked {
    /// The text, or for a type not decoded the label with the bits.
    pub text: String,
    /// False for types not decoded (the text is then the label + hex).
    pub decoded: bool,
    pub i3: u8,
    pub n3: u8,
}

fn not_decoded(p: u128, i3: u8, n3: u8) -> Unpacked {
    let label = if i3 == 0 { format!("i3=0 n3={n3}") } else { format!("i3={i3}") };
    Unpacked { text: format!("type not decoded ({label}): {:020X}", p & MASK77), decoded: false, i3, n3 }
}

/// Result of a 28-bit call field.
enum C28 {
    Token(String),
    Hashed(u32),
    Call(String),
}

fn unpack_c28(n: u32) -> Option<C28> {
    match n {
        0 => Some(C28::Token("DE".into())),
        1 => Some(C28::Token("QRZ".into())),
        2 => Some(C28::Token("CQ".into())),
        3..=1002 => Some(C28::Token(format!("CQ {:03}", n - 3))),
        _ if n < NTOKENS => {
            let mut m = n - 1003;
            if m >= 27u32.pow(4) {
                return None;
            }
            let mut s = [b' '; 4];
            for k in (0..4).rev() {
                s[k] = LETTERS_SPACE[(m % 27) as usize];
                m /= 27;
            }
            let letters = std::str::from_utf8(&s).ok()?.trim().to_string();
            if letters.is_empty() || letters.contains(' ') {
                return None;
            }
            Some(C28::Token(format!("CQ {letters}")))
        }
        _ if n < NTOKENS + MAX22 => Some(C28::Hashed(n - NTOKENS)),
        _ => {
            let mut m = n - NTOKENS - MAX22;
            let mut s = [b' '; 6];
            for k in (3..6).rev() {
                s[k] = LETTERS_SPACE[(m % 27) as usize];
                m /= 27;
            }
            s[2] = b'0' + (m % 10) as u8;
            m /= 10;
            s[1] = ALNUM[(m % 36) as usize];
            m /= 36;
            if m >= 37 {
                return None;
            }
            s[0] = ALNUM_SPACE[m as usize];
            let raw = std::str::from_utf8(&s).ok()?;
            let t = raw.trim();
            // Spaces inside the call (e.g. "A1 B C") are not a call sign.
            if t.len() < 3 || t.contains(' ') {
                return None;
            }
            let call = if let Some(rest) = t.strip_prefix("3D0") {
                format!("3DA0{rest}")
            } else if t.len() > 1 && t.as_bytes()[0] == b'Q' && t.as_bytes()[1].is_ascii_uppercase() {
                format!("3X{}", &t[1..])
            } else {
                t.to_string()
            };
            Some(C28::Call(call))
        }
    }
}

/// Unpacks a 77-bit message; call signs read in plain text are added to
/// `book`, hashed ones are looked up in it.
pub fn unpack(p: u128, book: &mut HashBook) -> Unpacked {
    let p = p & MASK77;
    let i3 = field(p, 74, 3) as u8;
    let n3 = field(p, 71, 3) as u8;
    match i3 {
        1 | 2 => unpack_standard(p, i3, book).unwrap_or_else(|| not_decoded(p, i3, 0)),
        4 => unpack_nonstandard(p, book).unwrap_or_else(|| not_decoded(p, 4, 0)),
        0 if n3 == 0 => {
            let mut v = field(p, 0, 71);
            let mut s = [b' '; 13];
            for k in (0..13).rev() {
                s[k] = FREE_TEXT[(v % 42) as usize];
                v /= 42;
            }
            let text = String::from_utf8_lossy(&s).trim().to_string();
            if v != 0 || text.is_empty() {
                return not_decoded(p, 0, 0);
            }
            Unpacked { text, decoded: true, i3: 0, n3: 0 }
        }
        0 if n3 == 5 => Unpacked { text: format!("telemetry {:018X}", field(p, 0, 71)), decoded: true, i3: 0, n3: 5 },
        _ => not_decoded(p, i3, if i3 == 0 { n3 } else { 0 }),
    }
}

fn unpack_standard(p: u128, i3: u8, book: &mut HashBook) -> Option<Unpacked> {
    let c1 = field(p, 0, 28) as u32;
    let r1 = field(p, 28, 1) == 1;
    let c2 = field(p, 29, 28) as u32;
    let r2 = field(p, 57, 1) == 1;
    let rr = field(p, 58, 1) == 1;
    let g = field(p, 59, 15) as u32;
    let suffix = if i3 == 1 { "/R" } else { "/P" };
    let mut learned = Vec::new();
    let mut word = |c: C28, r: bool| -> Option<String> {
        Some(match c {
            C28::Token(t) => {
                if r {
                    return None;
                }
                t
            }
            C28::Hashed(h) => {
                if r {
                    return None;
                }
                book.show(h, 22)
            }
            C28::Call(c) => {
                let full = if r { format!("{c}{suffix}") } else { c };
                learned.push(full.clone());
                full
            }
        })
    };
    let a = word(unpack_c28(c1)?, r1)?;
    let b2 = unpack_c28(c2)?;
    if matches!(b2, C28::Token(_)) {
        // The second field never carries DE/QRZ/CQ.
        return None;
    }
    let b = word(b2, r2)?;
    let extra = if g < MAXGRID4 {
        let mut m = g;
        let d2 = m % 10;
        m /= 10;
        let d1 = m % 10;
        m /= 10;
        let l2 = m % 18;
        let l1 = m / 18;
        let grid = format!("{}{}{}{}", (b'A' + l1 as u8) as char, (b'A' + l2 as u8) as char, d1, d2);
        if rr {
            format!("R {grid}")
        } else {
            grid
        }
    } else {
        match g - MAXGRID4 {
            0 => return None,
            1 => String::new(),
            2 => "RRR".into(),
            3 => "RR73".into(),
            4 => "73".into(),
            x => {
                let dd = x as i32 - 35;
                let r = if rr { "R" } else { "" };
                if dd >= 0 {
                    format!("{r}+{dd:02}")
                } else {
                    format!("{r}-{:02}", -dd)
                }
            }
        }
    };
    for c in &learned {
        book.learn(c);
        if let Some(base) = c.strip_suffix(suffix) {
            book.learn(base);
        }
    }
    let mut text = format!("{a} {b}");
    if !extra.is_empty() {
        text.push(' ');
        text.push_str(&extra);
    }
    Some(Unpacked { text, decoded: true, i3, n3: 0 })
}

fn unpack_nonstandard(p: u128, book: &mut HashBook) -> Option<Unpacked> {
    let h12 = field(p, 0, 12) as u32;
    let mut v = field(p, 12, 58) as u64;
    let flip = field(p, 70, 1) == 1;
    let rpt = field(p, 71, 2) as u8;
    let cq = field(p, 73, 1) == 1;
    let mut s = [b' '; 11];
    for k in (0..11).rev() {
        s[k] = ALNUM_SPACE_SLASH[(v % 38) as usize];
        v /= 38;
    }
    if v != 0 {
        return None;
    }
    let plain = std::str::from_utf8(&s).ok()?.trim().to_string();
    if plain.len() < 3 || plain.contains(' ') {
        return None;
    }
    book.learn(&plain);
    let text = if cq {
        if flip || rpt != 0 {
            return None;
        }
        format!("CQ {plain}")
    } else {
        let hashed = book.show(h12, 12);
        let (a, b) = if flip { (plain, hashed) } else { (hashed, plain) };
        let r = ["", " RRR", " RR73", " 73"][rpt as usize];
        format!("{a} {b}{r}")
    };
    Some(Unpacked { text, decoded: true, i3: 4, n3: 0 })
}

// ---------------------------------------------------------------- packing

/// Base call sign (no suffix) -> its value among the standard calls.
fn pack_basecall(call: &str) -> Option<u32> {
    let c = call.as_bytes();
    let norm: Vec<u8> = if call.starts_with("3DA0") && (5..=7).contains(&c.len()) {
        let mut v = b"3D0".to_vec();
        v.extend_from_slice(&c[4..]);
        v
    } else if call.starts_with("3X") && c.len() > 2 && c[2].is_ascii_uppercase() && c.len() <= 7 {
        let mut v = b"Q".to_vec();
        v.extend_from_slice(&c[2..]);
        v
    } else {
        c.to_vec()
    };
    let mut s = [b' '; 6];
    let n = norm.len();
    if (3..=6).contains(&n) && norm[2].is_ascii_digit() {
        s[..n].copy_from_slice(&norm);
    } else if (2..=5).contains(&n) && norm[1].is_ascii_digit() {
        s[1..=n].copy_from_slice(&norm);
    } else {
        return None;
    }
    let i0 = idx(ALNUM_SPACE, s[0])? as u32;
    let i1 = idx(ALNUM, s[1])? as u32;
    let i2 = (s[2] as char).to_digit(10)?;
    let i3 = idx(LETTERS_SPACE, s[3])? as u32;
    let i4 = idx(LETTERS_SPACE, s[4])? as u32;
    let i5 = idx(LETTERS_SPACE, s[5])? as u32;
    // Trailing letters only: no space followed by a letter.
    let tail = &s[3..];
    if let Some(sp) = tail.iter().position(|&x| x == b' ') {
        if tail[sp..].iter().any(|&x| x != b' ') {
            return None;
        }
    }
    Some(((((i0 * 36 + i1) * 10 + i2) * 27 + i3) * 27 + i4) * 27 + i5)
}

/// A word of a standard message -> (c28, suffix flag, suffix kind:
/// 0 none, 1 /R, 2 /P).
fn pack_c28(w: &str, book_hash: bool) -> Option<(u32, u8)> {
    match w {
        "DE" => return Some((0, 0)),
        "QRZ" => return Some((1, 0)),
        "CQ" => return Some((2, 0)),
        _ => {}
    }
    if let Some(rest) = w.strip_prefix("CQ_") {
        if rest.len() == 3 && rest.bytes().all(|b| b.is_ascii_digit()) {
            return Some((3 + rest.parse::<u32>().ok()?, 0));
        }
        if (1..=4).contains(&rest.len()) && rest.bytes().all(|b| b.is_ascii_uppercase()) {
            let m = rest.bytes().fold(0u32, |acc, b| acc * 27 + (b - b'A' + 1) as u32);
            return Some((1003 + m, 0));
        }
        return None;
    }
    if book_hash {
        if let Some(inner) = w.strip_prefix('<').and_then(|x| x.strip_suffix('>')) {
            return Some((NTOKENS + hash22(inner)?, 0));
        }
    }
    let (base, kind) = if let Some(b) = w.strip_suffix("/R") {
        (b, 1)
    } else if let Some(b) = w.strip_suffix("/P") {
        (b, 2)
    } else {
        (w, 0)
    };
    Some((NTOKENS + MAX22 + pack_basecall(base)?, kind))
}

fn pack_grid_or_report(w: Option<&str>, r_prefix: bool) -> Option<(u32, bool)> {
    let Some(w) = w else { return Some((MAXGRID4 + 1, false)) };
    match w {
        "RRR" => return Some((MAXGRID4 + 2, false)),
        "RR73" => return Some((MAXGRID4 + 3, false)),
        "73" => return Some((MAXGRID4 + 4, false)),
        _ => {}
    }
    let b = w.as_bytes();
    if b.len() == 4 && (b'A'..=b'R').contains(&b[0]) && (b'A'..=b'R').contains(&b[1]) && b[2].is_ascii_digit() && b[3].is_ascii_digit() {
        let g = (((b[0] - b'A') as u32 * 18 + (b[1] - b'A') as u32) * 10 + (b[2] - b'0') as u32) * 10 + (b[3] - b'0') as u32;
        return Some((g, r_prefix));
    }
    let (rr, num) = if let Some(x) = w.strip_prefix('R') { (true, x) } else { (false, w) };
    if r_prefix && rr {
        return None;
    }
    if (num.starts_with('+') || num.starts_with('-')) && num.len() >= 3 {
        let dd: i32 = num.parse().ok()?;
        if (-30..=99).contains(&dd) {
            return Some((MAXGRID4 + (dd + 35) as u32, rr));
        }
    }
    None
}

/// Packs a standard message (i3 = 1 or 2). CQ with a number or letters is
/// written "CQ 123" / "CQ DX"; a hashed call as "<CALL>".
pub fn pack_standard(text: &str) -> Option<u128> {
    let mut words: Vec<String> = text.split_whitespace().map(|s| s.to_string()).collect();
    if words.len() >= 3 && words[0] == "CQ" && words.len() <= 4 {
        let w1 = &words[1];
        let is_mod = (w1.len() == 3 && w1.bytes().all(|b| b.is_ascii_digit())) || ((1..=4).contains(&w1.len()) && w1.bytes().all(|b| b.is_ascii_uppercase()) && pack_basecall(w1).is_none());
        if is_mod && (words.len() == 4 || pack_grid_or_report(Some(&words[2]), false).is_none()) {
            let m = format!("CQ_{}", words.remove(1));
            words[0] = m;
        }
    }
    if words.len() < 2 || words.len() > 4 {
        return None;
    }
    let (c1, k1) = pack_c28(&words[0], true)?;
    let (c2, k2) = pack_c28(&words[1], true)?;
    if c2 < NTOKENS {
        return None;
    }
    let (r_prefix, rest) = match words.len() {
        4 if words[2] == "R" => (true, Some(words[3].as_str())),
        4 => return None,
        3 => (false, Some(words[2].as_str())),
        _ => (false, None),
    };
    let (g, rr) = pack_grid_or_report(rest, r_prefix)?;
    if r_prefix && g >= MAXGRID4 {
        return None;
    }
    let i3: u128 = if k1 == 2 || k2 == 2 {
        if k1 == 1 || k2 == 1 {
            return None;
        }
        2
    } else {
        1
    };
    let mut p: u128 = c1 as u128;
    p = (p << 1) | (k1 != 0) as u128;
    p = (p << 28) | c2 as u128;
    p = (p << 1) | (k2 != 0) as u128;
    p = (p << 1) | rr as u128;
    p = (p << 15) | g as u128;
    p = (p << 3) | i3;
    Some(p)
}

/// Packs a non-standard message (i3 = 4): `hashed` is sent as its 12-bit
/// hash, `plain` (up to 11 characters) in full; `flip` puts the plain call
/// first; `rpt` 0..3 = none, RRR, RR73, 73; `cq` sends "CQ plain".
pub fn pack_nonstandard(hashed: &str, plain: &str, flip: bool, rpt: u8, cq: bool) -> Option<u128> {
    let b = plain.as_bytes();
    if b.len() < 3 || b.len() > 11 || rpt > 3 {
        return None;
    }
    let mut v: u128 = 0;
    for i in 0..11 {
        // Right-aligned in the 11 characters.
        let c = if i + b.len() >= 11 { b[i + b.len() - 11] } else { b' ' };
        v = v * 38 + idx(ALNUM_SPACE_SLASH, c)? as u128;
    }
    let h12 = if cq { 0 } else { hash22(hashed)? >> 10 };
    let mut p: u128 = h12 as u128;
    p = (p << 58) | v;
    p = (p << 1) | flip as u128;
    p = (p << 2) | if cq { 0 } else { rpt as u128 };
    p = (p << 1) | cq as u128;
    p = (p << 3) | 4;
    Some(p)
}

/// Packs free text (i3 = 0, n3 = 0): up to 13 characters of the 42-symbol
/// table, right-aligned like a number.
pub fn pack_free_text(text: &str) -> Option<u128> {
    let b = text.as_bytes();
    if b.is_empty() || b.len() > 13 {
        return None;
    }
    let mut v: u128 = 0;
    for i in 0..13 {
        let c = b.get(i).copied().unwrap_or(b' ');
        v = v * 42 + idx(FREE_TEXT, c)? as u128;
    }
    Some(v << 6)
}

/// Packs telemetry (i3 = 0, n3 = 5): 71 bits given as up to 18 hex digits.
pub fn pack_telemetry(hex: &str) -> Option<u128> {
    let v = u128::from_str_radix(hex, 16).ok()?;
    if hex.len() > 18 || v >> 71 != 0 {
        return None;
    }
    Some((v << 6) | (5 << 3))
}

/// The 77 bits as 20 hexadecimal digits.
pub fn hex77(p: u128) -> String {
    let mut s = String::new();
    let _ = write!(s, "{:020X}", p & MASK77);
    s
}

#[cfg(test)]
mod tests {
    use super::*;

    fn round(text: &str) -> String {
        let p = pack_standard(text).unwrap_or_else(|| panic!("pack {text}"));
        let mut book = HashBook::default();
        unpack(p, &mut book).text
    }

    #[test]
    fn standard_messages_round_trip() {
        for t in [
            "CQ Q1ABC JN45",
            "CQ Q1ABC",
            "CQ DX Q1ABC JN45",
            "CQ 123 Q2XYZ IO91",
            "CQ TEST Q9Z AA00",
            "Q2XYZ Q1ABC -12",
            "Q1ABC Q2XYZ R+05",
            "Q1ABC Q2XYZ R-30",
            "Q1ABC Q2XYZ +99",
            "Q1ABC Q2XYZ RRR",
            "Q1ABC Q2XYZ RR73",
            "Q1ABC Q2XYZ 73",
            "Q1ABC Q2XYZ R RR99",
            "Q1ABC/R Q2XYZ JO22",
            "Q1ABC Q2XYZ/P R JO22",
            "QRZ Q1ABC JO22",
            "DE Q1ABC",
            "Q1ABC Q2XYZ",
            "Q0Q Q9ZZZ",
        ] {
            assert_eq!(round(t), t);
        }
        // Type: /P gives i3 = 2, /R i3 = 1; both together cannot be sent.
        assert_eq!(pack_standard("Q1ABC Q2XYZ/P 73").unwrap() & 7, 2);
        assert_eq!(pack_standard("Q1ABC/R Q2XYZ 73").unwrap() & 7, 1);
        assert!(pack_standard("Q1ABC/R Q2XYZ/P 73").is_none());
        // 3DA0 and 3X prefixes are rewritten and restored.
        assert_eq!(round("3DA0XY Q1ABC"), "3DA0XY Q1ABC");
        assert_eq!(round("3XA0BC Q1ABC"), "3XA0BC Q1ABC");
    }

    #[test]
    fn hashed_calls_show_when_learned() {
        let p = pack_standard("<QX9/Q1ABCD> Q2XYZ RR73").unwrap();
        let mut book = HashBook::default();
        assert_eq!(unpack(p, &mut book).text, "<...> Q2XYZ RR73");
        book.learn("QX9/Q1ABCD");
        assert_eq!(unpack(p, &mut book).text, "<QX9/Q1ABCD> Q2XYZ RR73");
    }

    #[test]
    fn nonstandard_messages_round_trip() {
        let mut book = HashBook::default();
        let p = pack_nonstandard("", "QX9/Q1ABCD", false, 0, true).unwrap();
        assert_eq!(unpack(p, &mut book).text, "CQ QX9/Q1ABCD");
        // The plain call was learned: its hash is now known in later messages.
        let p = pack_nonstandard("Q1ABC", "QX9/Q1ABCD", true, 2, false).unwrap();
        assert_eq!(unpack(p, &mut book).text, "QX9/Q1ABCD <...> RR73");
        book.learn("Q1ABC");
        assert_eq!(unpack(p, &mut book).text, "QX9/Q1ABCD <Q1ABC> RR73");
        let p = pack_nonstandard("QX9/Q1ABCD", "Q7XYZ/MM", false, 1, false).unwrap();
        assert_eq!(unpack(p, &mut book).text, "<QX9/Q1ABCD> Q7XYZ/MM RRR");
        let p = pack_nonstandard("QX9/Q1ABCD", "Q7XYZ/MM", false, 3, false).unwrap();
        assert_eq!(unpack(p, &mut book).text, "<QX9/Q1ABCD> Q7XYZ/MM 73");
        // A hashed call in a standard message learned from an i3 = 4 message.
        let p = pack_standard("Q2XYZ <QX9/Q1ABCD> -07").unwrap();
        assert_eq!(unpack(p, &mut book).text, "Q2XYZ <QX9/Q1ABCD> -07");
    }

    #[test]
    fn free_text_and_telemetry_round_trip() {
        let mut book = HashBook::default();
        for t in ["TNX 73 GL", "HELLO WORLD", "A+B-C./?", "1234567890123"] {
            let u = unpack(pack_free_text(t).unwrap(), &mut book);
            assert_eq!(u.text, t);
            assert!(u.decoded);
            assert_eq!((u.i3, u.n3), (0, 0));
        }
        assert!(pack_free_text("lowercase").is_none());
        assert!(pack_free_text("FOURTEEN CHARS").is_none());
        let u = unpack(pack_telemetry("123456789ABCDEF012").unwrap(), &mut book);
        assert_eq!(u.text, "telemetry 123456789ABCDEF012");
        assert_eq!((u.i3, u.n3), (0, 5));
        assert!(pack_telemetry("823456789ABCDEF012").is_none());
    }

    #[test]
    fn other_types_are_labelled_not_decoded() {
        let mut book = HashBook::default();
        for (i3, n3) in [(3u128, 0u128), (5, 0), (6, 0), (7, 0), (0, 1), (0, 2), (0, 3), (0, 4), (0, 6), (0, 7)] {
            let p = (0x1234_5678_9ABC_DEF0u128 << 6) | (n3 << 3) | i3;
            let u = unpack(p, &mut book);
            assert!(!u.decoded, "i3={i3} n3={n3}");
            assert!(u.text.starts_with("type not decoded"));
            assert!(u.text.ends_with(&hex77(p)));
        }
        // All-zero message (13 spaces of free text): not presented as text.
        assert!(!unpack(0, &mut book).decoded);
    }

    #[test]
    fn hash_uses_the_top_bits() {
        let h = hash22("Q1ABC").unwrap();
        assert!(h < 1 << 22);
        assert_ne!(h, hash22("Q1ABD").unwrap());
        // Padding with spaces does not change the hash.
        assert_eq!(hash22("Q1ABC"), hash22("Q1ABC   "));
    }
}
