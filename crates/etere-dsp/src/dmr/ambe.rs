//! AMBE+2 half-rate voice frames of a DMR voice burst: the 72-bit channel
//! frame to the 49 parameter bits (no synthesis here).
//!
//! A voice burst carries three 72-bit frames: payload bits 0..72,
//! 72..108 + 156..192 (around the sync/EMB field) and 192..264 (TS 102
//! 361-1 clause 6.1, figure 6.5). Inside a frame the bits are interleaved
//! over the four code vectors c0 (24 bits, extended Golay (24,12)), c1 (23
//! bits, Golay (23,12) under a pseudo-random mask seeded by the 12 data bits
//! of c0), c2 (11 bits) and c3 (14 bits), all uncoded except c0/c1.
//!
//! Sources: the interleave (`W/X/Y/Z` tables: for dibit `i` of the frame,
//! its first bit goes to `c[W[i]]` bit `X[i]` and its second to `c[Y[i]]`
//! bit `Z[i]`, bit 0 being the last transmitted of a vector) and the mask
//! generator (`p0 = 16 u0`, `p(i) = (173 p(i-1) + 13849) mod 65536`, mask
//! bit = MSB of `p(i)`, applied to c1 from its first bit) are those of the
//! open implementations dsd (`dmr_const.h`) and mbelib
//! (`mbe_demodulateAmbe3600x2450Data`); the interleave was cross-checked
//! against MMDVMHost's position tables (`AMBEFEC.cpp`) in the unit tests and
//! the result against the reference decoder's 49-bit frames on the
//! recordings. The 49 bits are given in natural order u0 (12) u1 (12) u2
//! (11) u3 (14), as mbelib, dsd and MMDVM use.

use super::fec::{golay23_decode, golay24_decode};

const W: [usize; 36] = [0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 2, 0, 2, 0, 2, 0, 2, 0, 2, 0, 2, 0, 2];
const X: [usize; 36] = [23, 10, 22, 9, 21, 8, 20, 7, 19, 6, 18, 5, 17, 4, 16, 3, 15, 2, 14, 1, 13, 0, 12, 10, 11, 9, 10, 8, 9, 7, 8, 6, 7, 5, 6, 4];
const Y: [usize; 36] = [0, 2, 0, 2, 0, 2, 0, 2, 0, 3, 0, 3, 1, 3, 1, 3, 1, 3, 1, 3, 1, 3, 1, 3, 1, 3, 1, 3, 1, 3, 1, 3, 1, 3, 1, 3];
const Z: [usize; 36] = [5, 3, 4, 2, 3, 1, 2, 0, 1, 13, 0, 12, 22, 11, 21, 10, 20, 9, 19, 8, 18, 7, 17, 6, 16, 5, 15, 4, 14, 3, 13, 2, 12, 1, 11, 0];

/// Width of each code vector.
pub const WIDTHS: [usize; 4] = [24, 23, 11, 14];

/// One decoded voice frame.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AmbeFrame {
    /// 49 parameter bits, the first in bit 48.
    pub bits: u64,
    /// Bits corrected in c0 (Golay 24) and c1 (Golay 23).
    pub err_c0: u8,
    pub err_c1: u8,
}

impl AmbeFrame {
    /// The 49 bits as 7 octets (7 zero bits after the last), hex, as the
    /// reference decoders print them.
    pub fn hex(&self) -> String {
        format!("{:014X}", self.bits << 7)
    }

    /// Parameter vectors u0..u3.
    pub fn vectors(&self) -> [u16; 4] {
        let b = self.bits;
        [(b >> 37) as u16 & 0xFFF, (b >> 25) as u16 & 0xFFF, (b >> 14) as u16 & 0x7FF, b as u16 & 0x3FFF]
    }

    pub fn errors(&self) -> u32 {
        self.err_c0 as u32 + self.err_c1 as u32
    }
}

/// Mask on c1 (23 bits, first transmitted bit in bit 22).
pub fn c1_mask(u0: u16) -> u32 {
    let mut p = 16u32 * u0 as u32;
    let mut m = 0u32;
    for _ in 0..23 {
        p = (173 * p + 13849) & 0xFFFF;
        m = m << 1 | (p >> 15);
    }
    m
}

/// Code vectors c0..c3 (bit 0 = last transmitted) of 72 frame bits.
pub fn deinterleave(f: &[u8]) -> [u32; 4] {
    let mut c = [0u32; 4];
    for i in 0..36 {
        c[W[i]] |= (f[2 * i] as u32 & 1) << X[i];
        c[Y[i]] |= (f[2 * i + 1] as u32 & 1) << Z[i];
    }
    c
}

pub fn interleave(c: &[u32; 4]) -> [u8; 72] {
    let mut f = [0u8; 72];
    for i in 0..36 {
        f[2 * i] = (c[W[i]] >> X[i] & 1) as u8;
        f[2 * i + 1] = (c[Y[i]] >> Z[i] & 1) as u8;
    }
    f
}

/// Decodes 72 frame bits (transmission order) to the 49 parameter bits.
pub fn decode_frame(f: &[u8]) -> AmbeFrame {
    let c = deinterleave(f);
    let (u0, e0) = golay24_decode(c[0]);
    let (u1, e1) = golay23_decode(c[1] ^ c1_mask(u0));
    let bits = (u0 as u64) << 37 | (u1 as u64) << 25 | (c[2] as u64 & 0x7FF) << 14 | (c[3] as u64 & 0x3FFF);
    AmbeFrame { bits, err_c0: e0.min(255) as u8, err_c1: e1.min(255) as u8 }
}

/// Encoder (tests and the synthetic stream): 49 bits to 72 frame bits.
pub fn encode_frame(bits: u64) -> [u8; 72] {
    let u0 = (bits >> 37) as u16 & 0xFFF;
    let u1 = (bits >> 25) as u16 & 0xFFF;
    let c = [
        super::fec::golay24_encode(u0),
        super::fec::golay23_encode(u1) ^ c1_mask(u0),
        (bits >> 14) as u32 & 0x7FF,
        bits as u32 & 0x3FFF,
    ];
    interleave(&c)
}

/// The three frames of a voice burst's 264 bits.
pub fn burst_frames(burst: &[u8]) -> [AmbeFrame; 3] {
    let mut f2 = [0u8; 72];
    f2[..36].copy_from_slice(&burst[72..108]);
    f2[36..].copy_from_slice(&burst[156..192]);
    [decode_frame(&burst[0..72]), decode_frame(&f2), decode_frame(&burst[192..264])]
}

/// Inverse of [`burst_frames`] for the payload part of a burst.
pub fn put_burst_frames(burst: &mut [u8], frames: [u64; 3]) {
    let a = encode_frame(frames[0]);
    let b = encode_frame(frames[1]);
    let c = encode_frame(frames[2]);
    burst[0..72].copy_from_slice(&a);
    burst[72..108].copy_from_slice(&b[..36]);
    burst[156..192].copy_from_slice(&b[36..]);
    burst[192..264].copy_from_slice(&c);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn interleave_matches_position_tables() {
        // MMDVMHost's positions of the c0 (a), c1 (b) and c2|c3 (c) bits
        // in the 72-bit frame, first transmitted bit of each vector first.
        const A: [usize; 24] = [0, 4, 8, 12, 16, 20, 24, 28, 32, 36, 40, 44, 48, 52, 56, 60, 64, 68, 1, 5, 9, 13, 17, 21];
        const B: [usize; 23] = [25, 29, 33, 37, 41, 45, 49, 53, 57, 61, 65, 69, 2, 6, 10, 14, 18, 22, 26, 30, 34, 38, 42];
        const C: [usize; 25] = [46, 50, 54, 58, 62, 66, 70, 3, 7, 11, 15, 19, 23, 27, 31, 35, 39, 43, 47, 51, 55, 59, 63, 67, 71];
        for (vec, table, offset) in [(0usize, &A[..], 0usize), (1, &B[..], 0), (2, &C[..11], 0), (3, &C[11..], 0)] {
            let _ = offset;
            for (j, &pos) in table.iter().enumerate() {
                let mut f = [0u8; 72];
                f[pos] = 1;
                let c = deinterleave(&f);
                let bit = WIDTHS[vec] - 1 - j;
                for (v, &cv) in c.iter().enumerate() {
                    assert_eq!(cv, if v == vec { 1 << bit } else { 0 }, "vector {vec} bit {j} at {pos}");
                }
            }
        }
    }

    #[test]
    fn golay_codes_correct_up_to_three() {
        for d in [0u16, 1, 0x5A5, 0xFFF, 0x123] {
            let c = super::super::fec::golay23_encode(d);
            assert_eq!(golay23_decode(c), (d, 0));
            assert_eq!(golay23_decode(c ^ 0b100_0000_0000_0001_0000_0100), (d, 3));
            let e = super::super::fec::golay24_encode(d);
            assert_eq!(golay24_decode(e), (d, 0));
            assert_eq!(golay24_decode(e ^ 0x80_0001).0, d);
        }
    }

    #[test]
    fn frame_round_trip_with_errors() {
        let bits = 0x1_2345_6789_ABCDu64 & ((1 << 49) - 1);
        let mut f = encode_frame(bits);
        let fr = decode_frame(&f);
        assert_eq!(fr.bits, bits);
        assert_eq!(fr.errors(), 0);
        // One error in c0 and two in c1 (positions from the tables above).
        f[4] ^= 1;
        f[25] ^= 1;
        f[29] ^= 1;
        let fr = decode_frame(&f);
        assert_eq!(fr.bits, bits);
        assert_eq!((fr.err_c0, fr.err_c1), (1, 2));
        assert_eq!(AmbeFrame { bits: 0x1_9030_8FBA_8EDB, err_c0: 0, err_c1: 0 }.hex().len(), 14);
    }
}
