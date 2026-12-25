//! FT8 (phase 1: library and command-line test only): a slot decoder on a
//! narrow complex slice above the dial frequency, the LDPC(174,91) code with
//! its CRC-14, the 77-bit message formats and a synthetic transmitter for
//! the tests.
//!
//! Protocol facts (from public
//! descriptions): 8-FSK, 6.25 Hz tone spacing, 0.16 s symbols, 79
//! symbols = 7 Costas sync + 29 data + 7 sync + 29 data + 7 sync, Costas
//! pattern 3 1 4 0 6 5 2, three code bits per data symbol (first bit most
//! significant) through the Gray map 0 1 3 2 5 6 4 7; 77 message bits + a
//! CRC-14 (polynomial 0x2757 over the message zero-extended to 82 bits) +
//! 83 LDPC parity bits; transmissions start 0.5 s after a 15 s UTC slot.
//!
//! Only tables of constants were taken from the public sources (the
//! parity-check matrix, character tables, numeric offsets); every function
//! is written for Etere from the facts, and the encoder's generator is
//! derived from the parity-check matrix by elimination.

pub mod decode;
pub mod ldpc;
pub mod message;
pub mod synth;

pub use decode::{Ft8Decode, Ft8Receiver, Params};
pub use message::{HashBook, Unpacked};

/// Tones of each 7-symbol sync block.
pub const COSTAS: [usize; 7] = [3, 1, 4, 0, 6, 5, 2];
/// Three code bits (first bit most significant) -> tone.
pub const GRAY: [u8; 8] = [0, 1, 3, 2, 5, 6, 4, 7];
/// Symbol duration (s).
pub const SYMBOL_S: f64 = 0.16;
/// Tone spacing (Hz) = 1 / SYMBOL_S.
pub const TONE_HZ: f64 = 6.25;
/// Channel symbols per transmission.
pub const NN: usize = 79;
/// Data symbols per transmission.
pub const ND: usize = 58;
/// First symbol of each sync block.
pub const SYNC_POS: [usize; 3] = [0, 36, 72];
/// Slot length (s).
pub const SLOT_S: f64 = 15.0;
/// Nominal start of a transmission after the slot start (s).
pub const START_S: f64 = 0.5;
/// CRC-14 polynomial without its leading 1.
pub const CRC_POLY: u32 = 0x2757;

/// Inverse of [`GRAY`]: tone -> three code bits.
pub const fn inv_gray() -> [u8; 8] {
    let mut inv = [0u8; 8];
    let mut v = 0;
    while v < 8 {
        inv[GRAY[v] as usize] = v as u8;
        v += 1;
    }
    inv
}

/// Channel symbol index of data symbol `d` (0..58).
pub fn data_symbol_pos(d: usize) -> usize {
    if d < 29 {
        7 + d
    } else {
        43 + (d - 29)
    }
}

/// CRC-14 of a 77-bit message (bit 76 of `payload` is the first bit),
/// computed over the message zero-extended to 82 bits, most significant
/// bit first, initial value 0.
pub fn crc14(payload: u128) -> u16 {
    let v = (payload & ((1u128 << 77) - 1)) << 5;
    let mut r: u32 = 0;
    for i in (0..82).rev() {
        let bit = ((v >> i) & 1) as u32;
        let top = (r >> 13) & 1;
        r = (r << 1) & 0x3FFF;
        if top ^ bit == 1 {
            r ^= CRC_POLY;
        }
    }
    r as u16
}

/// The 91 systematic bits (message then CRC) as an integer, first bit most
/// significant.
pub fn with_crc(payload: u128) -> u128 {
    let p = payload & ((1u128 << 77) - 1);
    (p << 14) | crc14(p) as u128
}

/// The 79 tones of a 174-bit codeword (bits as 0/1, transmission order).
pub fn tones_of_codeword(cw: &[u8; ldpc::N]) -> [u8; NN] {
    let mut t = [0u8; NN];
    for &pos in &SYNC_POS {
        for (s, &c) in COSTAS.iter().enumerate() {
            t[pos + s] = c as u8;
        }
    }
    for d in 0..ND {
        let v = (cw[3 * d] << 2) | (cw[3 * d + 1] << 1) | cw[3 * d + 2];
        t[data_symbol_pos(d)] = GRAY[v as usize];
    }
    t
}

/// The 79 tones of a 77-bit message.
pub fn tones(payload: u128) -> [u8; NN] {
    tones_of_codeword(&ldpc::encode(with_crc(payload)))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gray_inverse_round_trips() {
        let inv = inv_gray();
        for v in 0..8 {
            assert_eq!(inv[GRAY[v] as usize] as usize, v);
        }
    }

    #[test]
    fn crc_detects_every_single_bit_error_and_is_linear() {
        let p: u128 = 0x1_2345_6789_ABCD_EF01_2345 & ((1u128 << 77) - 1);
        let c = crc14(p);
        for i in 0..77 {
            assert_ne!(crc14(p ^ (1u128 << i)), c, "bit {i}");
        }
        // Linear with initial value 0: crc(a ^ b) = crc(a) ^ crc(b).
        let q: u128 = 0x0_F0F0_0F0F_1234_4321_AAAA & ((1u128 << 77) - 1);
        assert_eq!(crc14(p ^ q), crc14(p) ^ crc14(q));
        assert_eq!(crc14(0), 0);
        // Residual check: the 96-bit (82 + 14) block divided by the
        // polynomial leaves 0 when the CRC is appended.
        let full = (p << 19) | c as u128;
        let mut r: u32 = 0;
        for i in (0..96).rev() {
            let bit = ((full >> i) & 1) as u32;
            let top = (r >> 13) & 1;
            r = (r << 1) & 0x3FFF;
            if top ^ bit == 1 {
                r ^= CRC_POLY;
            }
        }
        assert_eq!(r, 0);
    }

    #[test]
    fn tones_carry_the_costas_blocks() {
        let t = tones(12345);
        for &p in &SYNC_POS {
            for s in 0..7 {
                assert_eq!(t[p + s] as usize, COSTAS[s]);
            }
        }
        assert!(t.iter().all(|&x| x < 8));
    }
}
