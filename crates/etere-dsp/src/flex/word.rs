//! FLEX code words: BCH(31,21) with an even parity bit, the code of POCSAG
//! ([`crate::pocsag::BchTable`]), read with soft decisions.
//!
//! Besides the correction of POCSAG (at most two wrong bits, parity
//! included), the least reliable bits are also tried the other way round and
//! the nearest code word is kept. It is *sure* when changing the received
//! bits into it costs little, and every other code word (at least
//! [`DISTANCE`] bits away) costs much more; otherwise the plain correction
//! is given, for what has a check of its own.

use crate::pocsag::BchTable;

/// Bits of a word on the air.
pub const BITS: usize = 32;
/// Distance between two code words, parity bit included.
const DISTANCE: usize = 6;
/// Least reliable bits tried the other way round.
const TRIED: usize = 5;
/// A word is sure when the log-likelihood lost on the bits changed is at
/// most `MAX_COST`, and any other code word loses at least `MIN_MARGIN` more.
const MAX_COST: f32 = 14.0;
const MIN_MARGIN: f32 = 16.0;

/// One word read.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Word {
    /// The 21 data bits, the first one sent = bit 0.
    pub data: u32,
    /// The bits changed, the first one sent = bit 31.
    pub changed: u32,
    /// Proven by the reliability of its bits (see the module): good enough
    /// where nothing else protects the content (addresses, the messages held
    /// in a vector).
    pub sure: bool,
}

/// Data bits of a code word held as POCSAG's (first bit sent = bit 31).
fn data(cw: u32) -> u32 {
    cw.reverse_bits() & 0x1F_FFFF
}

/// The code word (first bit sent = bit 31) of 21 data bits.
#[cfg(test)]
pub fn encode(data: u32) -> u32 {
    crate::pocsag::encode((data << 11).reverse_bits())
}

/// Reads a word from its bits in order of transmission: positive = 1, the
/// size is the log-likelihood ratio.
pub fn read(bch: &BchTable, llr: &[f32; BITS]) -> Option<Word> {
    let cw = llr.iter().fold(0u32, |a, &l| a << 1 | (l > 0.0) as u32);
    let plain = bch.correct(cw);
    // Likelihood lost by reading `c`.
    let cost = |c: u32| -> f32 { (0..BITS).filter(|k| (c ^ cw) >> (31 - k) & 1 != 0).map(|k| llr[k].abs()).sum() };
    let mut best = plain.map(|(c, _)| (c, cost(c)));
    if !matches!(plain, Some((_, 0))) {
        // The least reliable bits, as masks.
        let mut order: [usize; BITS] = std::array::from_fn(|i| i);
        order.select_nth_unstable_by(TRIED - 1, |&a, &b| llr[a].abs().total_cmp(&llr[b].abs()));
        for p in 1u32..1 << TRIED {
            let flip = (0..TRIED).filter(|k| p >> k & 1 != 0).fold(0u32, |a, k| a | 1 << (31 - order[k]));
            if let Some((c, _)) = bch.correct(cw ^ flip) {
                let w = cost(c);
                if best.is_none_or(|b| w < b.1) {
                    best = Some((c, w));
                }
            }
        }
    }
    // The cheapest way from a reading to any other code word.
    let margin = |c: u32| -> f32 {
        let mut r: [f32; BITS] = std::array::from_fn(|k| if (c ^ cw) >> (31 - k) & 1 != 0 { -llr[k].abs() } else { llr[k].abs() });
        r.select_nth_unstable_by(DISTANCE - 1, |a, b| a.total_cmp(b));
        r[..DISTANCE].iter().sum()
    };
    let word = |c: u32, sure: bool| Word { data: data(c), changed: c ^ cw, sure };
    match best {
        Some((c, w)) if w <= MAX_COST && margin(c) >= MIN_MARGIN => Some(word(c, true)),
        _ => plain.map(|(c, _)| word(c, false)),
    }
}

/// Sum of the 4-bit groups: 15 in a good frame information, block
/// information or vector word.
pub fn check4(v: u32) -> bool {
    (0..6).map(|k| v >> (4 * k) & 15).sum::<u32>() & 15 == 15
}

/// Contribution of a word to the check character of a message.
pub fn groups(v: u32) -> u32 {
    (v & 255) + (v >> 8 & 255) + (v >> 16)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn llr(cw: u32) -> [f32; BITS] {
        std::array::from_fn(|k| if cw >> (31 - k) & 1 != 0 { 9.2 } else { -9.2 })
    }

    #[test]
    fn data_bits_first_sent_is_the_least_significant() {
        assert_eq!(encode(1) >> 31, 1);
        assert_eq!(encode(0x10_0000) >> 11, 1);
        // The idle words are code words.
        assert_eq!((encode(0), encode(0x1F_FFFF)), (0, u32::MAX));
        let bch = BchTable::new();
        for v in [0x12345u32, 0x1F_0F0F, 1, 0] {
            assert_eq!(read(&bch, &llr(encode(v))), Some(Word { data: v, changed: 0, sure: true }));
        }
    }

    #[test]
    fn one_reliable_error_is_corrected_two_are_not_proven() {
        let bch = BchTable::new();
        let mut l = llr(encode(0x0A_5A5A));
        l[3] = -l[3];
        let w = read(&bch, &l).expect("one error");
        assert_eq!((w.data, w.changed, w.sure), (0x0A_5A5A, 1 << 28, true));
        l[17] = -l[17];
        let w = read(&bch, &l).expect("two errors");
        assert_eq!((w.data, w.changed.count_ones(), w.sure), (0x0A_5A5A, 2, false));
        l[29] = -l[29];
        assert!(read(&bch, &l).is_none_or(|w| !w.sure));
    }

    #[test]
    fn unreliable_errors_corrected_beyond_two() {
        let bch = BchTable::new();
        let mut l = llr(encode(0x15_0123));
        for k in [2, 9, 20, 31] {
            l[k] *= -0.05;
        }
        let w = read(&bch, &l).expect("four errors");
        assert_eq!((w.data, w.changed.count_ones(), w.sure), (0x15_0123, 4, true));
        // Nothing is proven when another word is as near.
        assert!(read(&bch, &l.map(|v| v * 0.1)).is_none_or(|w| !w.sure));
    }

    #[test]
    fn check_of_four_bits() {
        // 0b0000_0000_0011_0001_0111: 7 + 1 + 3 = 11, plus 4 = 15.
        assert!(check4(0x0317 | 4 << 12));
        assert!(!check4(0x0317 | 5 << 12));
        assert_eq!(groups(0x1F_FFFF), 255 + 255 + 31);
    }
}
