//! DMR forward error correction and checksums (ETSI TS 102 361-1 annex B,
//! TS 102 361-3 for the data CRCs).
//!
//! Bit conventions: a block of bits is a `&[u8]` of 0/1 values in
//! transmission order, or an integer whose most significant used bit is the
//! first transmitted.
//!
//! # Sources of the constants
//!
//! * Hamming codes (TS 102 361-1 B.3.4, B.3.5, B.3.6 and the CACH TACT code
//!   B.3.3): given as the parity-check column of every data bit. The
//!   (15,11), (13,9) and (16,11,4) columns form one family: (13,9) is
//!   (15,11) shortened by its first two data bits and (16,11,4) is (15,11)
//!   with an overall parity bit. They agree with the equations of the open
//!   implementation MMDVMHost (`Hamming.cpp`) and are checked on the
//!   recordings (every row and column of clean BPTC blocks passes).
//! * BPTC (196,96): B.1.1 (interleave index `i * 181 mod 196`, 13 x 15
//!   matrix, three reserved bits). Variable-length BPTC of the embedded LC
//!   (8 x 16, column-wise transmission) B.2.1; of the Short LC (4 x 17) B.2.2.
//! * Reed-Solomon (12,9) over GF(2^8) with x^8+x^4+x^3+x^2+1, generator
//!   (x+a)(x+a^2)(x+a^3) = x^3 + 14x^2 + 56x + 64: B.3.6; CRC masks of the
//!   voice LC header 0x969696 and of the terminator 0x999999: B.3.12.
//! * CRC-CCITT (x^16+x^12+x^5+1, init 0, inverted) with the masks of
//!   table B.21 (PI 0x6969, CSBK 0xA5A5, data header 0xCCCC): B.3.7. Checked
//!   on received CSBKs and data headers.
//! * 5-bit checksum of the embedded LC (sum of the nine octets mod 31):
//!   B.3.11. CRC-8 of the Short LC (x^8+x^2+x+1): B.3.10, checked on the
//!   reference decoder's Short LC blocks.
//! * CRC-9 of confirmed data blocks (x^9+x^6+x^4+x^3+1, inverted, masks
//!   rate 1/2 0x0F0, rate 3/4 0x1FF, rate 1 0x10F): B.3.10/B.3.12. The rate 3/4 mask was
//!   checked on received confirmed blocks; the others only by unit tests.
//! * CRC-32 of a data packet (0x04C11DB7, init 0, octets taken in pairs
//!   swapped, sent least significant octet first): B.3.9; the octet order
//!   and the CRC octet order were confirmed on three received packets.
//! * Rate 3/4 trellis: B.2 (dibit interleave of 98 symbols, 8-state
//!   encoder table, constellation-to-dibit table), as also found in the open
//!   implementation MMDVMHost (`DMRTrellis.cpp`); checked on received rate
//!   3/4 blocks (the reference decoder's payloads).
//! * Golay (23,12) with g(x) = x^11+x^10+x^6+x^5+x^4+x^2+1 (0xC75) and its
//!   extension (24,12), used by the AMBE+2 half-rate frame: the generator
//!   agrees with the open implementation mbelib (`golayGenerator`, last row
//!   0x475 = x^11 mod g) and every error-free received frame has a zero
//!   syndrome.

use std::sync::OnceLock;

// ---------------------------------------------------------------- Hamming

/// A systematic Hamming-type code: `cols[i]` is the parity contributed by
/// data bit `i` (first parity bit = most significant of `m` bits).
pub struct Hamming {
    pub n: usize,
    pub k: usize,
    cols: &'static [u8],
}

/// (15,11,3), BPTC(196,96) rows. B.3.4.
pub const H15_11: Hamming = Hamming { n: 15, k: 11, cols: &[0x9, 0xD, 0xF, 0xE, 0x7, 0xA, 0x5, 0xB, 0xC, 0x6, 0x3] };
/// (13,9,3), BPTC(196,96) columns. B.3.5.
pub const H13_9: Hamming = Hamming { n: 13, k: 9, cols: &[0xF, 0xE, 0x7, 0xA, 0x5, 0xB, 0xC, 0x6, 0x3] };
/// (16,11,4), embedded LC rows. B.3.6.
pub const H16_11: Hamming = Hamming { n: 16, k: 11, cols: &[0x13, 0x1A, 0x1F, 0x1C, 0x0E, 0x15, 0x0B, 0x16, 0x19, 0x0D, 0x07] };
/// (17,12,3), Short LC rows. Annex B.3.
pub const H17_12: Hamming = Hamming { n: 17, k: 12, cols: &[0x1B, 0x1F, 0x1D, 0x1C, 0x0E, 0x07, 0x11, 0x1A, 0x0D, 0x14, 0x0A, 0x05] };
/// (7,4,3), CACH TACT. B.3.3.
pub const H7_4: Hamming = Hamming { n: 7, k: 4, cols: &[0x5, 0x7, 0x6, 0x3] };

impl Hamming {
    fn m(&self) -> usize {
        self.n - self.k
    }

    /// Parity bits of `data` (bit slice of length k).
    pub fn parity(&self, data: &[u8]) -> u8 {
        let mut p = 0u8;
        for (i, &b) in data.iter().take(self.k).enumerate() {
            if b & 1 == 1 {
                p ^= self.cols[i];
            }
        }
        p
    }

    /// Encodes `data` (k bits) into `out` (n bits).
    pub fn encode(&self, data: &[u8], out: &mut [u8]) {
        out[..self.k].copy_from_slice(&data[..self.k]);
        let p = self.parity(data);
        let m = self.m();
        for j in 0..m {
            out[self.k + j] = (p >> (m - 1 - j)) & 1;
        }
    }

    fn syndrome(&self, w: &[u8]) -> u8 {
        let m = self.m();
        let mut rx = 0u8;
        for j in 0..m {
            rx = rx << 1 | (w[self.k + j] & 1);
        }
        self.parity(w) ^ rx
    }

    /// Checks and corrects one bit of the codeword `w` (n bits) in place.
    /// Returns the number of bits corrected (0 or 1), or `None` when the
    /// syndrome matches no single position.
    pub fn correct(&self, w: &mut [u8]) -> Option<u32> {
        let s = self.syndrome(w);
        if s == 0 {
            return Some(0);
        }
        if let Some(i) = self.cols.iter().position(|&c| c == s) {
            w[i] ^= 1;
            return Some(1);
        }
        let m = self.m();
        for j in 0..m {
            if s == 1 << (m - 1 - j) {
                w[self.k + j] ^= 1;
                return Some(1);
            }
        }
        None
    }
}

// ---------------------------------------------------------------- bits

pub fn bits_to_bytes(bits: &[u8]) -> Vec<u8> {
    bits.chunks(8).map(|c| c.iter().fold(0u8, |a, &b| a << 1 | (b & 1)) << (8 - c.len())).collect()
}

pub fn bytes_to_bits(bytes: &[u8], out: &mut Vec<u8>) {
    for &b in bytes {
        for i in (0..8).rev() {
            out.push((b >> i) & 1);
        }
    }
}

pub fn bits_value(bits: &[u8]) -> u64 {
    bits.iter().fold(0u64, |a, &b| a << 1 | (b & 1) as u64)
}

// ---------------------------------------------------------------- BPTC(196,96)

/// Result of a block decode: payload and bits corrected, or failure.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Decoded<T> {
    pub data: T,
    pub corrected: u32,
}

/// Deinterleaved matrix bit `a` comes from received bit `(a * 181) % 196`
/// (B.1.1). Matrix position (r, c) is deinterleaved bit `1 + 15 r + c`.
pub fn bptc196_decode(raw: &[u8; 196]) -> Option<Decoded<[u8; 12]>> {
    let mut m = [0u8; 196];
    for (a, v) in m.iter_mut().enumerate() {
        *v = raw[(a * 181) % 196];
    }
    let mut corrected = 0;
    // A few passes: a row fix can make a column fixable and vice versa.
    for _ in 0..3 {
        let mut bad = false;
        for c in 0..15 {
            let mut col = [0u8; 13];
            for r in 0..13 {
                col[r] = m[1 + 15 * r + c];
            }
            match H13_9.correct(&mut col) {
                Some(n) => {
                    corrected += n;
                    for r in 0..13 {
                        m[1 + 15 * r + c] = col[r];
                    }
                }
                None => bad = true,
            }
        }
        for r in 0..9 {
            let row = &mut m[1 + 15 * r..1 + 15 * r + 15];
            match H15_11.correct(row) {
                Some(n) => corrected += n,
                None => bad = true,
            }
        }
        if !bad {
            let mut bits = Vec::with_capacity(96);
            bits.extend_from_slice(&m[4..12]);
            for r in 1..9 {
                bits.extend_from_slice(&m[1 + 15 * r..1 + 15 * r + 11]);
            }
            let mut data = [0u8; 12];
            data.copy_from_slice(&bits_to_bytes(&bits));
            return Some(Decoded { data, corrected });
        }
    }
    None
}

/// Encoder (tests and the synthetic stream).
pub fn bptc196_encode(data: &[u8; 12]) -> [u8; 196] {
    let mut bits = Vec::with_capacity(96);
    bytes_to_bits(data, &mut bits);
    let mut m = [0u8; 196];
    let mut it = bits.into_iter();
    for c in 3..11 {
        m[1 + c] = it.next().unwrap_or(0);
    }
    for r in 1..9 {
        for c in 0..11 {
            m[1 + 15 * r + c] = it.next().unwrap_or(0);
        }
    }
    for r in 0..9 {
        let mut row = [0u8; 15];
        row.copy_from_slice(&m[1 + 15 * r..1 + 15 * r + 15]);
        let d = row;
        H15_11.encode(&d, &mut row);
        m[1 + 15 * r..1 + 15 * r + 15].copy_from_slice(&row);
    }
    for c in 0..15 {
        let mut col = [0u8; 13];
        for r in 0..9 {
            col[r] = m[1 + 15 * r + c];
        }
        let d = col;
        H13_9.encode(&d, &mut col);
        for r in 9..13 {
            m[1 + 15 * r + c] = col[r];
        }
    }
    let mut raw = [0u8; 196];
    for (a, &v) in m.iter().enumerate() {
        raw[(a * 181) % 196] = v;
    }
    raw
}

// ---------------------------------------------------------------- embedded LC

/// The 128 bits of an embedded LC as received (fragments B..E in order) to
/// the 72 LC bits as 9 octets; checks the Hamming rows, column parity and
/// the 5-bit checksum (B.2.1, B.3.11).
pub fn embedded_lc_decode(raw: &[u8; 128]) -> Option<Decoded<[u8; 9]>> {
    embedded_lc_fec(raw).and_then(|(d, checksum_ok)| checksum_ok.then_some(d))
}

/// As [`embedded_lc_decode`], also when only the 5-bit checksum fails: the
/// LC octets after the Hamming rows and column parity, and whether the
/// checksum matched.
pub fn embedded_lc_fec(raw: &[u8; 128]) -> Option<(Decoded<[u8; 9]>, bool)> {
    let mut m = [0u8; 128];
    for (a, &v) in raw.iter().enumerate() {
        m[(a % 8) * 16 + a / 8] = v;
    }
    let mut corrected = 0;
    for r in 0..7 {
        corrected += H16_11.correct(&mut m[16 * r..16 * r + 16])?;
    }
    for c in 0..16 {
        let p = (0..8).fold(0u8, |a, r| a ^ m[16 * r + c]);
        if p != 0 {
            return None;
        }
    }
    let mut bits = Vec::with_capacity(72);
    bits.extend_from_slice(&m[0..11]);
    bits.extend_from_slice(&m[16..27]);
    for r in 2..7 {
        bits.extend_from_slice(&m[16 * r..16 * r + 10]);
    }
    let cs = [42, 58, 74, 90, 106].iter().fold(0u32, |a, &i| a << 1 | m[i] as u32);
    let mut data = [0u8; 9];
    data.copy_from_slice(&bits_to_bytes(&bits));
    Some((Decoded { data, corrected }, five_bit_checksum(&data) == cs))
}

pub fn five_bit_checksum(lc: &[u8; 9]) -> u32 {
    lc.iter().map(|&b| b as u32).sum::<u32>() % 31
}

pub fn embedded_lc_encode(lc: &[u8; 9]) -> [u8; 128] {
    embedded_lc_encode_checksum(lc, five_bit_checksum(lc))
}

/// The same with a given 5-bit checksum (tests: a wrong one).
pub fn embedded_lc_encode_checksum(lc: &[u8; 9], cs: u32) -> [u8; 128] {
    let mut bits = Vec::with_capacity(72);
    bytes_to_bits(lc, &mut bits);
    let mut m = [0u8; 128];
    let mut it = bits.into_iter();
    for r in 0..7 {
        let nd = if r < 2 { 11 } else { 10 };
        for c in 0..nd {
            m[16 * r + c] = it.next().unwrap_or(0);
        }
        if r >= 2 {
            m[16 * r + 10] = ((cs >> (6 - r)) & 1) as u8;
        }
        let mut row = [0u8; 16];
        row.copy_from_slice(&m[16 * r..16 * r + 16]);
        let d = row;
        H16_11.encode(&d, &mut row);
        m[16 * r..16 * r + 16].copy_from_slice(&row);
    }
    for c in 0..16 {
        m[16 * 7 + c] = (0..7).fold(0u8, |a, r| a ^ m[16 * r + c]);
    }
    let mut raw = [0u8; 128];
    for (a, v) in raw.iter_mut().enumerate() {
        *v = m[(a % 8) * 16 + a / 8];
    }
    raw
}

// ---------------------------------------------------------------- Short LC

/// 68 bits of four CACH payloads to the 28-bit Short LC (B.2.2: 4 x 17
/// matrix sent column-wise; rows 0..2 Hamming (17,12), row 3 column
/// parity; 36 info bits = 28 data + CRC-8).
pub fn short_lc_decode(raw: &[u8; 68]) -> Option<u32> {
    let mut m = [0u8; 68];
    for (a, &v) in raw.iter().enumerate() {
        m[(a % 4) * 17 + a / 4] = v;
    }
    for r in 0..3 {
        H17_12.correct(&mut m[17 * r..17 * r + 17])?;
    }
    for c in 0..17 {
        if (0..4).fold(0u8, |a, r| a ^ m[17 * r + c]) != 0 {
            return None;
        }
    }
    let mut bits = Vec::with_capacity(36);
    for r in 0..3 {
        bits.extend_from_slice(&m[17 * r..17 * r + 12]);
    }
    let v = bits_value(&bits);
    let (data, crc) = ((v >> 8) as u32, (v & 0xFF) as u8);
    (crc8_bits(data as u64, 28) == crc).then_some(data)
}

pub fn short_lc_encode(data: u32) -> [u8; 68] {
    let v = (data as u64) << 8 | crc8_bits(data as u64, 28) as u64;
    let mut m = [0u8; 68];
    for r in 0..3 {
        let mut row = [0u8; 17];
        for (c, bit) in row.iter_mut().take(12).enumerate() {
            *bit = ((v >> (35 - (12 * r + c))) & 1) as u8;
        }
        let d = row;
        H17_12.encode(&d, &mut row);
        m[17 * r..17 * r + 17].copy_from_slice(&row);
    }
    for c in 0..17 {
        m[51 + c] = (0..3).fold(0u8, |a, r| a ^ m[17 * r + c]);
    }
    let mut raw = [0u8; 68];
    for (a, v) in raw.iter_mut().enumerate() {
        *v = m[(a % 4) * 17 + a / 4];
    }
    raw
}

/// CRC-8 (x^8+x^2+x+1, init 0) over the `n` low bits of `v`, MSB first.
pub fn crc8_bits(v: u64, n: usize) -> u8 {
    let mut c = 0u8;
    for i in (0..n).rev() {
        let fb = (c >> 7) ^ ((v >> i) & 1) as u8;
        c <<= 1;
        if fb & 1 == 1 {
            c ^= 0x07;
        }
    }
    c
}

// ---------------------------------------------------------------- RS(12,9)

struct Gf {
    exp: [u8; 512],
    log: [u8; 256],
}

fn gf() -> &'static Gf {
    static T: OnceLock<Gf> = OnceLock::new();
    T.get_or_init(|| {
        let mut exp = [0u8; 512];
        let mut log = [0u8; 256];
        let mut x = 1u16;
        for (i, e) in exp.iter_mut().take(255).enumerate() {
            *e = x as u8;
            log[x as usize] = i as u8;
            x <<= 1;
            if x & 0x100 != 0 {
                x ^= 0x11D;
            }
        }
        for i in 255..512 {
            exp[i] = exp[i - 255];
        }
        Gf { exp, log }
    })
}

fn gmul(a: u8, b: u8) -> u8 {
    if a == 0 || b == 0 {
        return 0;
    }
    let g = gf();
    g.exp[g.log[a as usize] as usize + g.log[b as usize] as usize]
}

fn gdiv(a: u8, b: u8) -> u8 {
    if a == 0 {
        return 0;
    }
    let g = gf();
    g.exp[(g.log[a as usize] as usize + 255 - g.log[b as usize] as usize) % 255]
}

pub const RS_MASK_VOICE_HEADER: [u8; 3] = [0x96, 0x96, 0x96];
pub const RS_MASK_TERMINATOR: [u8; 3] = [0x99, 0x99, 0x99];

/// Parity of 9 octets (octet 0 is the highest power).
pub fn rs129_parity(d: &[u8; 9]) -> [u8; 3] {
    const G: [u8; 3] = [14, 56, 64];
    let mut r = [0u8; 3];
    for &b in d {
        let fb = b ^ r[0];
        r = [r[1] ^ gmul(fb, G[0]), r[2] ^ gmul(fb, G[1]), gmul(fb, G[2])];
    }
    r
}

pub fn rs129_encode(d: &[u8; 9], mask: [u8; 3]) -> [u8; 12] {
    let p = rs129_parity(d);
    let mut w = [0u8; 12];
    w[..9].copy_from_slice(d);
    for i in 0..3 {
        w[9 + i] = p[i] ^ mask[i];
    }
    w
}

/// Checks a received full LC (12 octets) with the given CRC mask and
/// corrects one octet. Returns the 9 LC octets.
pub fn rs129_decode(w: &[u8; 12], mask: [u8; 3]) -> Option<Decoded<[u8; 9]>> {
    let mut r = *w;
    for i in 0..3 {
        r[9 + i] ^= mask[i];
    }
    let g = gf();
    // S_j = r(a^j), j = 1..3; r(x) = sum r_i x^(11-i).
    let mut s = [0u8; 3];
    for (j, sj) in s.iter_mut().enumerate() {
        let aj = g.exp[j + 1];
        let mut acc = 0u8;
        for &b in &r {
            acc = gmul(acc, aj) ^ b;
        }
        *sj = acc;
    }
    let mut data = [0u8; 9];
    if s == [0, 0, 0] {
        data.copy_from_slice(&r[..9]);
        return Some(Decoded { data, corrected: 0 });
    }
    if s[0] == 0 || s[1] == 0 {
        return None;
    }
    // Single error e at power p: S1 = e a^p, S2 = e a^2p, S3 = e a^3p.
    let ap = gdiv(s[1], s[0]);
    if gdiv(s[2], s[1]) != ap {
        return None;
    }
    let p = g.log[ap as usize] as usize;
    if p > 11 {
        return None;
    }
    let e = gdiv(s[0], ap);
    r[11 - p] ^= e;
    data.copy_from_slice(&r[..9]);
    Some(Decoded { data, corrected: 1 })
}

// ---------------------------------------------------------------- CRCs

pub const CRC_MASK_PI: u16 = 0x6969;
pub const CRC_MASK_CSBK: u16 = 0xA5A5;
pub const CRC_MASK_MBC_HEADER: u16 = 0xAAAA;
pub const CRC_MASK_DATA_HEADER: u16 = 0xCCCC;
pub const CRC_MASK_USBD: u16 = 0x3333;
pub const CRC9_MASK_RATE_12: u16 = 0x0F0;
pub const CRC9_MASK_RATE_34: u16 = 0x1FF;
pub const CRC9_MASK_RATE_1: u16 = 0x10F;

/// CRC-CCITT of `d` (init 0, poly 0x1021, MSB first), inverted.
pub fn crc_ccitt(d: &[u8]) -> u16 {
    let mut c = 0u16;
    for &b in d {
        c ^= (b as u16) << 8;
        for _ in 0..8 {
            c = if c & 0x8000 != 0 { c << 1 ^ 0x1021 } else { c << 1 };
        }
    }
    !c
}

/// Checks the 16-bit CRC in the last two octets of a 12-octet block.
pub fn check_ccitt(block: &[u8; 12], mask: u16) -> bool {
    let rx = u16::from_be_bytes([block[10], block[11]]) ^ mask;
    crc_ccitt(&block[..10]) == rx
}

pub fn put_ccitt(block: &mut [u8; 12], mask: u16) {
    let c = crc_ccitt(&block[..10]) ^ mask;
    block[10..12].copy_from_slice(&c.to_be_bytes());
}

/// CRC-9 of a confirmed data block: the payload octets then the 7-bit
/// serial number, poly x^9+x^6+x^4+x^3+1, inverted, then masked.
pub fn crc9(payload: &[u8], serial: u8, mask: u16) -> u16 {
    let mut c = 0u16;
    let mut feed = |bit: u16| {
        let fb = ((c >> 8) ^ bit) & 1;
        c = (c << 1) & 0x1FF;
        if fb == 1 {
            c ^= 0x059;
        }
    };
    for &b in payload {
        for i in (0..8).rev() {
            feed((b >> i) as u16 & 1);
        }
    }
    for i in (0..7).rev() {
        feed((serial >> i) as u16 & 1);
    }
    (!c & 0x1FF) ^ mask
}

/// CRC-32 of a data packet (B.3.9): octets in the order 1, 0, 3, 2, ...
/// (an odd last octet alone), poly 0x04C11DB7, init 0. The result is sent
/// least significant octet first.
pub fn crc32_packet(d: &[u8]) -> u32 {
    let mut c = 0u32;
    let mut feed = |b: u8| {
        c ^= (b as u32) << 24;
        for _ in 0..8 {
            c = if c & 0x8000_0000 != 0 { c << 1 ^ 0x04C1_1DB7 } else { c << 1 };
        }
    };
    let mut i = 0;
    while i + 1 < d.len() {
        feed(d[i + 1]);
        feed(d[i]);
        i += 2;
    }
    if i < d.len() {
        feed(d[i]);
    }
    c
}

// ---------------------------------------------------------------- trellis 3/4

/// Dibit interleave of the 98 trellis symbols.
pub(crate) fn trellis_interleave() -> &'static [usize; 98] {
    static T: OnceLock<[usize; 98]> = OnceLock::new();
    T.get_or_init(|| {
        let mut t = [0usize; 98];
        let mut i = 0;
        for start in [0usize, 2, 4, 6] {
            let mut k = start;
            while k < 98 {
                t[i] = k;
                t[i + 1] = k + 1;
                i += 2;
                k += 8;
            }
        }
        t
    })
}

/// Encoder state transition: constellation point of tribit `input` in
/// state `state` (the previous tribit).
const TRELLIS_ENCODE: [u8; 64] = [
    0, 8, 4, 12, 2, 10, 6, 14, //
    4, 12, 2, 10, 6, 14, 0, 8, //
    1, 9, 5, 13, 3, 11, 7, 15, //
    5, 13, 3, 11, 7, 15, 1, 9, //
    3, 11, 7, 15, 1, 9, 5, 13, //
    7, 15, 1, 9, 5, 13, 3, 11, //
    2, 10, 6, 14, 0, 8, 4, 12, //
    6, 14, 0, 8, 4, 12, 2, 10,
];

/// Constellation point to its two symbol levels.
pub(crate) const TRELLIS_POINTS: [(i8, i8); 16] = [
    (1, -1),
    (-1, -1),
    (3, -3),
    (-3, -3),
    (-3, -1),
    (3, -1),
    (-1, -3),
    (1, -3),
    (-3, 3),
    (3, 3),
    (-1, 1),
    (1, 1),
    (1, 3),
    (-1, 3),
    (3, 1),
    (-3, 1),
];

/// 196 received bits to 18 octets (144 bits = 48 tribits) by Viterbi
/// decoding of the hard decisions.
pub fn trellis34_decode(raw: &[u8; 196]) -> Option<Decoded<[u8; 18]>> {
    let mut sym = [0f32; 98];
    for (i, s) in sym.iter_mut().enumerate() {
        *s = crate::fsk4::dibit_level(raw[2 * i] << 1 | raw[2 * i + 1]) as f32;
    }
    trellis34_decode_soft(&sym)
}

/// The same from the 98 received symbol levels (level units, nominal
/// +-1/+-3, transmission order): Viterbi decoding with the squared distance
/// to the constellation. `corrected` = symbols whose nearest level differs
/// from the decoded path.
pub fn trellis34_decode_soft(rx: &[f32; 98]) -> Option<Decoded<[u8; 18]>> {
    let il = trellis_interleave();
    let mut sym = [0f32; 98];
    for i in 0..98 {
        sym[il[i]] = rx[i];
    }
    // Viterbi over 49 points (48 tribits + the flush tribit 0).
    const INF: f32 = f32::MAX / 4.0;
    let mut metric = [INF; 8];
    metric[0] = 0.0;
    let mut from = [[0u8; 8]; 49];
    for t in 0..49 {
        let (r0, r1) = (sym[2 * t], sym[2 * t + 1]);
        let mut next = [INF; 8];
        for s in 0..8 {
            if metric[s] >= INF {
                continue;
            }
            for inp in 0..8 {
                let p = TRELLIS_POINTS[TRELLIS_ENCODE[s * 8 + inp] as usize];
                let cost = (p.0 as f32 - r0).powi(2) + (p.1 as f32 - r1).powi(2);
                let m = metric[s] + cost;
                if m < next[inp] {
                    next[inp] = m;
                    from[t][inp] = s as u8;
                }
            }
        }
        metric = next;
    }
    // The flush tribit is 0: end in state 0.
    let mut state = 0usize;
    let mut tribits = [0u8; 49];
    for t in (0..49).rev() {
        tribits[t] = state as u8;
        state = from[t][state] as usize;
    }
    // Symbols of the decoded path that disagree with the hard decisions.
    let mut errors = 0u32;
    let mut st = 0usize;
    for t in 0..49 {
        let p = TRELLIS_POINTS[TRELLIS_ENCODE[st * 8 + tribits[t] as usize] as usize];
        for (l, r) in [(p.0, sym[2 * t]), (p.1, sym[2 * t + 1])] {
            if nearest(r) != l {
                errors += 1;
            }
        }
        st = tribits[t] as usize;
    }
    let mut bits = Vec::with_capacity(144);
    for &tb in &tribits[..48] {
        bits.extend_from_slice(&[tb >> 2 & 1, tb >> 1 & 1, tb & 1]);
    }
    let mut data = [0u8; 18];
    data.copy_from_slice(&bits_to_bytes(&bits));
    // A block far from any path is not a rate 3/4 block.
    (errors <= 16).then_some(Decoded { data, corrected: errors })
}

fn nearest(u: f32) -> i8 {
    if u >= 2.0 {
        3
    } else if u >= 0.0 {
        1
    } else if u >= -2.0 {
        -1
    } else {
        -3
    }
}

pub fn trellis34_encode(data: &[u8; 18]) -> [u8; 196] {
    let mut bits = Vec::with_capacity(144);
    bytes_to_bits(data, &mut bits);
    let mut sym = [0i8; 98];
    let mut state = 0usize;
    for t in 0..49 {
        let inp = if t < 48 { (bits[3 * t] << 2 | bits[3 * t + 1] << 1 | bits[3 * t + 2]) as usize } else { 0 };
        let p = TRELLIS_POINTS[TRELLIS_ENCODE[state * 8 + inp] as usize];
        sym[2 * t] = p.0;
        sym[2 * t + 1] = p.1;
        state = inp;
    }
    let il = trellis_interleave();
    let mut raw = [0u8; 196];
    for i in 0..98 {
        let d = crate::fsk4::level_dibit(sym[il[i]]);
        raw[2 * i] = d >> 1;
        raw[2 * i + 1] = d & 1;
    }
    raw
}

// ---------------------------------------------------------------- Golay

pub const GOLAY23_POLY: u32 = 0xC75;

fn poly_rem(mut v: u32, nbits: u32) -> u32 {
    for i in (11..nbits).rev() {
        if v >> i & 1 == 1 {
            v ^= GOLAY23_POLY << (i - 11);
        }
    }
    v & 0x7FF
}

/// Golay (23,12) codeword of 12 data bits (data in the top 12 bits).
pub fn golay23_encode(d: u16) -> u32 {
    let v = (d as u32 & 0xFFF) << 11;
    v | poly_rem(v, 23)
}

fn golay23_table() -> &'static [u32; 2048] {
    static T: OnceLock<[u32; 2048]> = OnceLock::new();
    T.get_or_init(|| {
        let mut t = [u32::MAX; 2048];
        t[0] = 0;
        for a in 0..23 {
            let e = 1u32 << a;
            t[poly_rem(e, 23) as usize] = e;
            for b in a + 1..23 {
                let e2 = e | 1 << b;
                t[poly_rem(e2, 23) as usize] = e2;
                for c in b + 1..23 {
                    let e3 = e2 | 1 << c;
                    t[poly_rem(e3, 23) as usize] = e3;
                }
            }
        }
        t
    })
}

/// Decodes a received 23-bit word: data (12 bits) and bits corrected (the
/// code is perfect: every word decodes, up to 3 errors are exact).
pub fn golay23_decode(w: u32) -> (u16, u32) {
    let w = w & 0x7F_FFFF;
    let e = golay23_table()[poly_rem(w, 23) as usize];
    (((w ^ e) >> 11) as u16, e.count_ones())
}

/// Extended Golay (24,12): the 23-bit codeword followed by even parity.
pub fn golay24_encode(d: u16) -> u32 {
    let c = golay23_encode(d);
    c << 1 | (c.count_ones() & 1)
}

pub fn golay24_decode(w: u32) -> (u16, u32) {
    let (d, e) = golay23_decode(w >> 1);
    let parity_ok = ((golay23_encode(d).count_ones() & 1) == (w & 1)) as u32;
    (d, e + (1 - parity_ok))
}
