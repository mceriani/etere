//! FT4: receive only. The 77-bit message, its CRC-14 and the LDPC(174,91)
//! code are FT8's (see [`crate::ft8`]); what differs (QEX July/August 2020,
//! "The FT4 and FT8 Communication Protocols", and the brief of the round):
//!
//! - before the CRC and the code the 77 message bits are XORed with
//!   [`RVEC`] (and again after decoding);
//! - 4-tone CPFSK, h = 1, symbols of 0.048 s (20.833 Bd), tones 20.833 Hz
//!   apart, Gaussian-smoothed frequency pulse with BT = 1; bit pairs to
//!   tones through the Gray map 00 -> 0, 01 -> 1, 11 -> 2, 10 -> 3;
//! - 105 symbols: R, S1, MA, S2, MB, S3, MC, S4, R, where R is a ramp
//!   symbol (tone 0, raised-cosine amplitude over the whole symbol), S1-S4
//!   the four sync arrays of [`COSTAS`] and MA, MB, MC 29 data symbols each;
//! - slots of 7.5 s, a transmission starting 0.5 s into its slot.

pub mod decode;
pub mod synth;

pub use decode::{Ft4Decode, Ft4Receiver, Params};

use crate::ft8::{crc14, ldpc};

/// The four sync arrays (S1..S4).
pub const COSTAS: [[u8; 4]; 4] = [[0, 1, 3, 2], [1, 0, 2, 3], [2, 3, 1, 0], [3, 2, 0, 1]];
/// Two code bits (first bit most significant) -> tone.
pub const GRAY: [u8; 4] = [0, 1, 3, 2];
/// Symbol duration (s).
pub const SYMBOL_S: f64 = 0.048;
/// Tone spacing (Hz) = 1 / SYMBOL_S.
pub const TONE_HZ: f64 = 1.0 / SYMBOL_S;
/// Channel symbols per transmission.
pub const NN: usize = 105;
/// Data symbols per transmission.
pub const ND: usize = 87;
/// First symbol of each sync array.
pub const SYNC_POS: [usize; 4] = [1, 34, 67, 100];
/// Slot length (s).
pub const SLOT_S: f64 = 7.5;
/// Nominal start of a transmission after the slot start (s).
pub const START_S: f64 = 0.5;

/// The 77-bit vector XORed with the message (first bit most significant).
pub const RVEC: u128 = {
    let s = b"01001010010111101000100110110100101100001000101001111001010101011011111000101";
    let mut v: u128 = 0;
    let mut i = 0;
    while i < 77 {
        v = (v << 1) | (s[i] - b'0') as u128;
        i += 1;
    }
    v
};

/// Inverse of [`GRAY`]: tone -> two code bits.
pub const INV_GRAY: [u8; 4] = [0, 1, 3, 2];

/// Channel symbol index of data symbol `d` (0..87).
pub fn data_symbol_pos(d: usize) -> usize {
    match d {
        0..=28 => 5 + d,
        29..=57 => 38 + (d - 29),
        _ => 71 + (d - 58),
    }
}

/// The 105 tones of a 174-bit codeword (bits as 0/1, transmission order).
pub fn tones_of_codeword(cw: &[u8; ldpc::N]) -> [u8; NN] {
    let mut t = [0u8; NN];
    for (b, &pos) in SYNC_POS.iter().enumerate() {
        t[pos..pos + 4].copy_from_slice(&COSTAS[b]);
    }
    for d in 0..ND {
        let v = (cw[2 * d] << 1) | cw[2 * d + 1];
        t[data_symbol_pos(d)] = GRAY[v as usize];
    }
    t
}

/// The codeword of a 77-bit message (scrambled with [`RVEC`] first).
pub fn codeword(payload: u128) -> [u8; ldpc::N] {
    let x = (payload ^ RVEC) & ((1u128 << 77) - 1);
    ldpc::encode((x << 14) | crc14(x) as u128)
}

/// The 105 tones of a 77-bit message.
pub fn tones(payload: u128) -> [u8; NN] {
    tones_of_codeword(&codeword(payload))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ft8::message::pack_standard;

    /// The tones of a known message built step by step from the brief's
    /// description, against [`tones`].
    #[test]
    fn symbols_of_a_known_message_by_hand() {
        let p = pack_standard("CQ K1ABC FN42").expect("packs");
        // 1. XOR with the vector, written out as text here.
        let rv = "01001010010111101000100110110100101100001000101001111001010101011011111000101";
        let mut bits: Vec<u8> = (0..77).map(|i| ((p >> (76 - i)) & 1) as u8).collect();
        for (b, c) in bits.iter_mut().zip(rv.bytes()) {
            *b ^= c - b'0';
        }
        // 2. CRC-14 over the scrambled bits, then the LDPC parity.
        let x = bits.iter().fold(0u128, |a, &b| (a << 1) | b as u128);
        let cw = ldpc::encode((x << 14) | crc14(x) as u128);
        assert_eq!(ldpc::syndrome_weight(&cw), 0);
        // 3. Bit pairs to tones: 00->0, 01->1, 11->2, 10->3.
        let map = |a: u8, b: u8| match (a, b) {
            (0, 0) => 0u8,
            (0, 1) => 1,
            (1, 1) => 2,
            _ => 3,
        };
        let data: Vec<u8> = (0..87).map(|i| map(cw[2 * i], cw[2 * i + 1])).collect();
        // 4. R S1 MA S2 MB S3 MC S4 R.
        let mut want = vec![0u8];
        want.extend([0, 1, 3, 2]);
        want.extend(&data[..29]);
        want.extend([1, 0, 2, 3]);
        want.extend(&data[29..58]);
        want.extend([2, 3, 1, 0]);
        want.extend(&data[58..]);
        want.extend([3, 2, 0, 1]);
        want.push(0);
        assert_eq!(want.len(), 105);
        assert_eq!(tones(p).to_vec(), want);
        // The vector really is the brief's.
        assert_eq!(RVEC >> 76, 0);
        assert_eq!((RVEC >> 75) & 1, 1);
        assert_eq!(RVEC & 1, 1);
    }

    #[test]
    fn gray_and_positions() {
        for v in 0..4 {
            assert_eq!(INV_GRAY[GRAY[v] as usize] as usize, v);
        }
        let mut seen = [false; NN];
        for d in 0..ND {
            seen[data_symbol_pos(d)] = true;
        }
        for &p in &SYNC_POS {
            for s in 0..4 {
                assert!(!seen[p + s]);
                seen[p + s] = true;
            }
        }
        assert!(!seen[0] && !seen[NN - 1]);
        assert_eq!(seen.iter().filter(|&&s| s).count(), NN - 2);
    }
}
