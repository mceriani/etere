//! File formats of the EN 300 395-2 reference package's programs, so that
//! what Etere recovers can be checked with, or decoded by, the official
//! programs (compiled elsewhere: there is no C compiler on this machine).
//!
//! * Speech decoder input ("serial" file): per speech frame 138 16-bit
//!   little-endian words, the bad frame indicator (0 = good) and the 137
//!   bits as 0/1. The decoder writes 240 16-bit samples at 8 kHz per frame.
//! * Channel decoder input: per full slot 690 16-bit words in six blocks of
//!   115, each a marker 0x6B21..0x6B26 and 114 words; the first 432 words of
//!   the payload are the type-4 soft bits (+127 = surely 0, -127 = surely
//!   1), the rest zero. That program has no frame stealing input, so only
//!   full slots belong in such a file.

use crate::channel::{FRAME_BITS, SLOT_BITS};

/// Bytes of one speech decoder input frame.
pub const SERIAL_FRAME_BYTES: usize = 2 * (FRAME_BITS + 1);
/// Bytes of one channel decoder input slot.
pub const SOFT_SLOT_BYTES: usize = 2 * 690;

/// One speech decoder input frame.
pub fn serial_frame(bfi: bool, bits: &[u8; FRAME_BITS]) -> [u8; SERIAL_FRAME_BYTES] {
    let mut out = [0u8; SERIAL_FRAME_BYTES];
    out[0] = bfi as u8;
    for (i, &b) in bits.iter().enumerate() {
        out[2 * (i + 1)] = b & 1;
    }
    out
}

/// One channel decoder input slot from soft values (positive = 0), scaled
/// so that `full_scale` maps to 127.
pub fn soft_slot(soft: &[f32; SLOT_BITS], full_scale: f32) -> Vec<u8> {
    let mut words = vec![0i16; 690];
    for k in 0..6 {
        words[k * 115] = 0x6B21 + k as i16;
    }
    for (i, &v) in soft.iter().enumerate() {
        let w = (v / full_scale * 127.0).round().clamp(-127.0, 127.0) as i16;
        words[(i / 114) * 115 + 1 + i % 114] = w;
    }
    words.iter().flat_map(|w| w.to_le_bytes()).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn serial_layout() {
        let mut bits = [0u8; FRAME_BITS];
        bits[0] = 1;
        bits[136] = 1;
        let f = serial_frame(true, &bits);
        assert_eq!(&f[..4], &[1, 0, 1, 0]);
        assert_eq!(&f[SERIAL_FRAME_BYTES - 2..], &[1, 0]);
    }

    #[test]
    fn soft_layout_matches_the_reader() {
        // The reference reader copies words 1..115, 116..230, 231..345 and
        // 346..436 of the block.
        let soft: [f32; SLOT_BITS] = std::array::from_fn(|i| if i % 2 == 0 { 1.0 } else { -1.0 });
        let b = soft_slot(&soft, 1.0);
        let w: Vec<i16> = b.chunks(2).map(|c| i16::from_le_bytes([c[0], c[1]])).collect();
        assert_eq!(w.len(), 690);
        let mut got = Vec::new();
        for (start, n) in [(1, 114), (116, 114), (231, 114), (346, 90)] {
            got.extend_from_slice(&w[start..start + n]);
        }
        let want: Vec<i16> = soft.iter().map(|&v| if v > 0.0 { 127 } else { -127 }).collect();
        assert_eq!(got, want);
        assert_eq!((w[0], w[115], w[575]), (0x6B21, 0x6B22, 0x6B26));
    }
}
