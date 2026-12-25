//! WSPR: receive only (G4JNT, "The WSPR Coding Process", 2009, and the
//! brief of the round).
//!
//! - 50 bits: call sign N (28 bits; the third character a digit, padded to
//!   six), locator and power M (22 bits: M = M1 * 128 + dBm + 64 with
//!   M1 = (179 - 10 L1 - L3) * 180 + 10 L2 + L4);
//! - convolutional code K = 32, rate 1/2, polynomials 0xF2D05351 and
//!   0xE4613C47, 81 bits in (the 50 and 31 zeros), 162 out;
//! - interleaving by bit reversal of 8-bit addresses; symbol = sync + 2 *
//!   data with the 162-bit sync vector [`SYNC`];
//! - 4-FSK, tones 12000/8192 Hz apart, symbols of 8192/12000 s, 110.6 s per
//!   transmission starting 1 s after an even UTC minute.

pub mod decode;
pub mod fano;

pub use decode::{WsprDecode, WsprReceiver};

/// The sync vector (G4JNT's table).
pub const SYNC: [u8; 162] = [
    1, 1, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 1, 1, 1, 0, 0, 0, 1, 0, 0, 1, 0, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 1, 0, 1, 0, 0, //
    0, 0, 0, 0, 1, 0, 1, 1, 0, 0, 1, 1, 0, 1, 0, 0, 0, 1, 1, 0, 1, 0, 0, 0, 0, 1, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 0, 1, 0, 0, 1, 0, //
    1, 1, 0, 0, 0, 1, 1, 0, 1, 0, 1, 0, 0, 0, 1, 0, 0, 0, 0, 0, 1, 0, 0, 1, 0, 0, 1, 1, 1, 0, 1, 1, 0, 0, 1, 1, 0, 1, 0, 0, 0, 1, //
    1, 1, 0, 0, 0, 0, 0, 1, 0, 1, 0, 0, 1, 1, 0, 0, 0, 0, 0, 0, 0, 1, 1, 0, 1, 0, 1, 1, 0, 0, 0, 1, 1, 0, 0, 0,
];
/// Generator polynomials of the two parity bits.
pub const POLY: [u32; 2] = [0xF2D0_5351, 0xE461_3C47];
/// Symbols per transmission.
pub const NSYM: usize = 162;
/// Bits into the encoder (50 + 31 zeros).
pub const NBITS: usize = 81;
/// Tone spacing (Hz) and symbol duration (s).
pub const TONE_HZ: f64 = 12000.0 / 8192.0;
pub const SYMBOL_S: f64 = 8192.0 / 12000.0;
/// Start of a transmission after the even minute (s).
pub const START_S: f64 = 1.0;
/// Slot length (s).
pub const SLOT_S: f64 = 120.0;
/// The powers of a type-1 message (dBm).
pub const POWERS: [u8; 19] = [0, 3, 7, 10, 13, 17, 20, 23, 27, 30, 33, 37, 40, 43, 47, 50, 53, 57, 60];

fn char_value(c: u8) -> Option<u32> {
    match c {
        b'0'..=b'9' => Some((c - b'0') as u32),
        b'A'..=b'Z' => Some((c - b'A') as u32 + 10),
        b' ' => Some(36),
        _ => None,
    }
}

/// The call sign as six characters, the third a digit ("K1ABC" ->
/// " K1ABC"); None when it does not fit.
pub fn call6(call: &str) -> Option<[u8; 6]> {
    let c = call.trim().to_ascii_uppercase();
    let b = c.as_bytes();
    let s: Vec<u8> = if b.len() >= 2 && b[1].is_ascii_digit() && !(b.len() > 2 && b[2].is_ascii_digit()) {
        std::iter::once(b' ').chain(b.iter().copied()).collect()
    } else {
        b.to_vec()
    };
    if s.len() > 6 || s.len() < 3 || !s[2].is_ascii_digit() {
        return None;
    }
    let mut out = [b' '; 6];
    out[..s.len()].copy_from_slice(&s);
    Some(out)
}

/// N of a call sign (G4JNT's formulas).
pub fn pack_call(call: &str) -> Option<u32> {
    let c = call6(call)?;
    let v1 = char_value(c[0])?;
    let v2 = char_value(c[1]).filter(|&v| v < 36)?;
    let v3 = char_value(c[2]).filter(|&v| v < 10)?;
    let mut n = (v1 * 36 + v2) * 10 + v3;
    for &ch in &c[3..] {
        let v = char_value(ch).filter(|&v| v >= 10)?;
        n = n * 27 + (v - 10);
    }
    Some(n)
}

/// M1 of a four-character locator.
pub fn pack_locator(loc: &str) -> Option<u32> {
    let l = loc.to_ascii_uppercase();
    let b = l.as_bytes();
    if b.len() != 4 || !(b'A'..=b'R').contains(&b[0]) || !(b'A'..=b'R').contains(&b[1]) || !b[2].is_ascii_digit() || !b[3].is_ascii_digit() {
        return None;
    }
    let (l1, l2, l3, l4) = ((b[0] - b'A') as u32, (b[1] - b'A') as u32, (b[2] - b'0') as u32, (b[3] - b'0') as u32);
    Some((179 - 10 * l1 - l3) * 180 + 10 * l2 + l4)
}

/// M of a locator and a power (dBm, 0-60).
pub fn pack_m(loc: &str, dbm: u8) -> Option<u32> {
    (dbm <= 60).then_some(())?;
    Some(pack_locator(loc)? * 128 + dbm as u32 + 64)
}

/// The 50 message bits as an integer (N in the top 28).
pub fn message_bits(call: &str, loc: &str, dbm: u8) -> Option<u64> {
    Some(((pack_call(call)? as u64) << 22) | pack_m(loc, dbm)? as u64)
}

/// Parity of a word.
#[inline]
pub fn parity(x: u32) -> u8 {
    (x.count_ones() & 1) as u8
}

/// The 162 code bits of 50 message bits (before interleaving).
pub fn encode(msg50: u64) -> [u8; NSYM] {
    let mut out = [0u8; NSYM];
    let mut reg: u32 = 0;
    for i in 0..NBITS {
        let b = if i < 50 { ((msg50 >> (49 - i)) & 1) as u32 } else { 0 };
        reg = (reg << 1) | b;
        out[2 * i] = parity(reg & POLY[0]);
        out[2 * i + 1] = parity(reg & POLY[1]);
    }
    out
}

/// Interleaving order: code bit `p` goes to symbol `ORDER[p]`.
pub fn order() -> [u8; NSYM] {
    let mut o = [0u8; NSYM];
    let mut p = 0;
    for i in 0u32..256 {
        let j = (i as u8).reverse_bits() as usize;
        if j < NSYM {
            o[p] = j as u8;
            p += 1;
        }
    }
    o
}

/// The 162 channel symbols (0-3) of a message.
pub fn symbols(msg50: u64) -> [u8; NSYM] {
    let s = encode(msg50);
    let o = order();
    let mut d = [0u8; NSYM];
    for (p, &j) in o.iter().enumerate() {
        d[j as usize] = s[p];
    }
    let mut out = [0u8; NSYM];
    for i in 0..NSYM {
        out[i] = SYNC[i] + 2 * d[i];
    }
    out
}

/// A decoded message.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Message {
    /// Type 1: call sign, locator, power (dBm).
    Standard { call: String, locator: String, dbm: u8 },
    /// Anything else (types 2 and 3, or not well formed): counted only.
    Other,
}

/// The message of 50 bits, checked: a well-formed call sign, a valid
/// locator and one of the type-1 powers.
pub fn unpack(msg50: u64) -> Message {
    let n = (msg50 >> 22) as u32;
    let m = (msg50 & 0x3F_FFFF) as u32;
    let pw = (m % 128) as i32 - 64;
    let m1 = m / 128;
    let Some(call) = unpack_call(n) else { return Message::Other };
    let Some(locator) = unpack_locator(m1) else { return Message::Other };
    if !(0..=60).contains(&pw) || !POWERS.contains(&(pw as u8)) {
        return Message::Other;
    }
    Message::Standard { call, locator, dbm: pw as u8 }
}

const ALNUM_SP: &[u8; 37] = b"0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ ";

/// The call sign of N, only when well formed: one or two prefix characters
/// with a letter, the digit, one to three letters, spaces only at the end.
pub fn unpack_call(n: u32) -> Option<String> {
    if n >= 37 * 36 * 10 * 27 * 27 * 27 {
        return None;
    }
    let mut n = n;
    let mut c = [b' '; 6];
    for i in (3..6).rev() {
        c[i] = ALNUM_SP[(n % 27 + 10) as usize];
        n /= 27;
    }
    c[2] = b'0' + (n % 10) as u8;
    n /= 10;
    c[1] = ALNUM_SP[(n % 36) as usize];
    n /= 36;
    c[0] = ALNUM_SP[n as usize];
    // Suffix: letters, then only spaces; at least one letter.
    let suffix = &c[3..];
    let letters = suffix.iter().take_while(|&&x| x != b' ').count();
    if letters == 0 || suffix[letters..].iter().any(|&x| x != b' ') {
        return None;
    }
    if !c[..2].iter().any(|x| x.is_ascii_uppercase()) {
        return None;
    }
    let s = String::from_utf8_lossy(&c).trim().to_string();
    Some(s)
}

/// The locator of M1, only when valid (AA00-RR99).
pub fn unpack_locator(m1: u32) -> Option<String> {
    if !(179..=32220).contains(&m1) {
        return None;
    }
    let q = m1 / 180;
    let r = m1 % 180;
    if q > 179 {
        return None;
    }
    let (l2, l4) = (r / 10, r % 10);
    let (l1, l3) = ((179 - q) / 10, (179 - q) % 10);
    if l1 > 17 || l2 > 17 {
        return None;
    }
    Some(format!("{}{}{}{}", (b'A' + l1 as u8) as char, (b'A' + l2 as u8) as char, l3, l4))
}

/// Power in watts as text: "5 W", "200 mW", "1 mW".
pub fn watts_text(dbm: u8) -> String {
    let w = 10f64.powf(dbm as f64 / 10.0) / 1000.0;
    if w >= 1.0 {
        let r = if w >= 10.0 { format!("{}", w.round()) } else { format!("{}", (w * 10.0).round() / 10.0) };
        format!("{r} W")
    } else {
        let mw = w * 1000.0;
        let r = if mw >= 10.0 { format!("{}", mw.round()) } else { format!("{}", (mw * 10.0).round() / 10.0) };
        format!("{r} mW")
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// N and M computed by hand from G4JNT's formulas.
    #[test]
    fn n_and_m_by_hand() {
        // " K1ABC": [sp]=36, K=20, 1, A=10, B=11, C=12.
        // N = ((((36*36 + 20)*10 + 1)*27 + 0)*27 + 1)*27 + 2
        let n = ((((36 * 36 + 20) * 10 + 1) * 27) * 27 + 1) * 27 + 2;
        assert_eq!(n, 259_047_992);
        assert_eq!(pack_call("K1ABC"), Some(n));
        // "PA9XYZ": P=25, A=10, 9, X=33, Y=34, Z=35.
        let n2 = (((25 * 36 + 10) * 10 + 9) * 27 + 23) * 27 * 27 + 24 * 27 + 25;
        assert_eq!(pack_call("PA9XYZ"), Some(n2));
        // FN42: L1 = F = 5, L2 = N = 13, L3 = 4, L4 = 2.
        // M1 = (179 - 50 - 4) * 180 + 130 + 2 = 22632; M = M1 * 128 + 37 + 64.
        assert_eq!(pack_locator("FN42"), Some(22_632));
        assert_eq!(pack_m("FN42", 37), Some(22_632 * 128 + 101));
        assert_eq!(pack_locator("AA00"), Some(32_220));
        assert_eq!(pack_locator("RR99"), Some(179));
        assert_eq!(unpack(message_bits("K1ABC", "FN42", 37).unwrap()), Message::Standard { call: "K1ABC".into(), locator: "FN42".into(), dbm: 37 });
        assert_eq!(unpack(message_bits("PA9XYZ", "IO91", 0).unwrap()), Message::Standard { call: "PA9XYZ".into(), locator: "IO91".into(), dbm: 0 });
        assert_eq!(unpack(message_bits("G4ABC", "RR99", 60).unwrap()), Message::Standard { call: "G4ABC".into(), locator: "RR99".into(), dbm: 60 });
        // A power outside the type-1 list is not shown.
        assert_eq!(unpack(message_bits("W9XYZ", "EM10", 11).unwrap()), Message::Other);
    }

    #[test]
    fn interleaving_examples_and_sync() {
        // G4JNT: I = 1 gives J = 128, I = 13 gives J = 176 (> 161: skipped).
        assert_eq!(1u8.reverse_bits(), 128);
        assert_eq!(13u8.reverse_bits(), 176);
        let o = order();
        let mut seen = [false; NSYM];
        for &j in &o {
            assert!(!seen[j as usize]);
            seen[j as usize] = true;
        }
        assert_eq!(o[0], 0);
        assert_eq!(o[1], 128);
        assert_eq!(SYNC.iter().filter(|&&s| s == 1).count() + SYNC.iter().filter(|&&s| s == 0).count(), 162);
        let s = symbols(message_bits("K1ABC", "FN42", 37).unwrap());
        for i in 0..NSYM {
            assert_eq!(s[i] & 1, SYNC[i]);
        }
    }

    #[test]
    fn encoder_first_bits_by_hand() {
        // The first message bit of " K1ABC" ... is N's top bit; the first two
        // code bits are that bit times the polynomials' lowest bits (both 1).
        let m = message_bits("K1ABC", "FN42", 37).unwrap();
        let c = encode(m);
        let b0 = ((m >> 49) & 1) as u8;
        assert_eq!(c[0], b0 & (POLY[0] & 1) as u8);
        assert_eq!(c[1], b0 & (POLY[1] & 1) as u8);
        // After the flush the register holds only zeros' effect: the last
        // pair depends on the 31 bits before it.
        let mut reg: u32 = 0;
        for i in 0..NBITS {
            reg = (reg << 1) | if i < 50 { ((m >> (49 - i)) & 1) as u32 } else { 0 };
        }
        assert_eq!(c[160], parity(reg & POLY[0]));
        assert_eq!(c[161], parity(reg & POLY[1]));
    }

    #[test]
    fn watts() {
        assert_eq!(watts_text(37), "5 W");
        assert_eq!(watts_text(30), "1 W");
        assert_eq!(watts_text(23), "200 mW");
        assert_eq!(watts_text(0), "1 mW");
        assert_eq!(watts_text(40), "10 W");
    }
}
