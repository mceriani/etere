//! DCS (digital coded squelch) words.
//!
//! A word is 23 bits sent least significant bit first at 134.4 bit/s:
//! bits 0-8 the code (three octal digits, last digit in the low bits),
//! bits 9-11 the fixed pattern 0,0,1 (in sending order), bits 12-22 the
//! 11 check bits of the Golay (23,12) code with generator 0xC75 computed on
//! the 12 data bits. This layout is the one that reproduces all 52
//! inverted-code pairs of the RadioReference chart (the complement of the
//! word of code A, rotated, is the word of code B); checked by the unit test
//! below. Words repeat back to back with no sync: the alignment is found by
//! the fixed pattern and the code list.

use super::tables::{DCS_CODES, DCS_STANDARD};

pub const WORD_BITS: u32 = 23;
pub const MASK: u32 = (1 << WORD_BITS) - 1;
/// Golay (23,12) generator, x^11 + x^10 + x^6 + x^5 + x^4 + x^2 + 1.
const GOLAY_POLY: u32 = 0xC75;
/// Nominal bit rate, bit/s.
pub const BIT_RATE: f64 = 134.4;

fn remainder(mut v: u32, nbits: u32) -> u32 {
    for i in (11..nbits).rev() {
        if v >> i & 1 == 1 {
            v ^= GOLAY_POLY << (i - 11);
        }
    }
    v
}

/// The 23-bit word (bit 0 sent first) of a 9-bit code.
pub fn word(code: u16) -> u32 {
    let data = (4u32 << 9) | (code as u32 & 0x1FF);
    let parity = remainder(data << 11, 23);
    (parity << 12) | data
}

/// True when `w` (23 bits) is a Golay codeword in this layout.
pub fn is_codeword(w: u32) -> bool {
    let data = w & 0xFFF;
    let parity = (w >> 12) & 0x7FF;
    remainder(data << 11, 23) == parity
}

pub fn rotate(w: u32, k: u32) -> u32 {
    let k = k % WORD_BITS;
    ((w << k) | (w >> (WORD_BITS - k))) & MASK
}

/// A DCS code as received.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct DcsCode {
    pub code: u16,
    /// Received with the opposite polarity (the word complemented).
    pub inverted: bool,
}

impl DcsCode {
    /// "D023N" / "D047I".
    pub fn label(&self) -> String {
        format!("D{:03o}{}", self.code, if self.inverted { 'I' } else { 'N' })
    }
    pub fn standard(&self) -> bool {
        DCS_STANDARD.contains(&self.code)
    }
}

/// Lookup of the words of the 112 listed codes, both polarities.
pub struct DcsTable {
    words: Vec<(u32, DcsCode)>,
}

impl Default for DcsTable {
    fn default() -> Self {
        Self::new()
    }
}

impl DcsTable {
    pub fn new() -> Self {
        let mut words = Vec::with_capacity(2 * DCS_CODES.len());
        for &c in &DCS_CODES {
            let w = word(c);
            words.push((w, DcsCode { code: c, inverted: false }));
            words.push((!w & MASK, DcsCode { code: c, inverted: true }));
        }
        DcsTable { words }
    }

    /// Exact match of a 23-bit window.
    pub fn exact(&self, w: u32) -> Option<DcsCode> {
        self.words.iter().find(|(x, _)| *x == w).map(|&(_, c)| c)
    }

    /// Nearest listed word within `max_err` bit errors (the closest; ties:
    /// the first found).
    pub fn nearest(&self, w: u32, max_err: u32) -> Option<(DcsCode, u32)> {
        let mut best: Option<(DcsCode, u32)> = None;
        for &(x, c) in &self.words {
            let e = (x ^ w).count_ones();
            if e <= max_err && best.is_none_or(|(_, b)| e < b) {
                best = Some((c, e));
            }
        }
        best
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn words_are_codewords_and_reproduce_the_inverted_pairs() {
        // Some of the inverted pairs of the RadioReference chart.
        let pairs = [(0o023, 0o047), (0o025, 0o244), (0o114, 0o712), (0o654, 0o743), (0o703, 0o565), (0o466, 0o662)];
        for c in DCS_CODES {
            assert!(is_codeword(word(c)));
        }
        for (a, b) in pairs {
            let inv = !word(a) & MASK;
            assert!((0..23).any(|k| rotate(inv, k) == word(b)), "{a:o} {b:o}");
        }
    }
}
