//! Channel coding shared by the NXDN functional channels: the K = 5,
//! rate 1/2 convolutional code (G1 = 1 + D^3 + D^4, G2 = 1 + D + D^2 + D^4,
//! output read G1 then G2, four zero tail bits), puncturing, block
//! interleaving (written by rows, read by columns) and the CRCs (shift
//! register preset to all ones, data entered most significant bit first, no
//! final inversion). Source: NXDN TS 1-A version 1.3, clauses 4.5.1-4.5.5.

/// Coded output (G1, G2) of input bit `b` in encoder state `s` (bit 0 =
/// the previous input bit D^1, bit 3 = D^4).
#[inline]
fn outputs(s: u8, b: u8) -> (u8, u8) {
    let d1 = s & 1;
    let d2 = s >> 1 & 1;
    let d3 = s >> 2 & 1;
    let d4 = s >> 3 & 1;
    (b ^ d3 ^ d4, b ^ d1 ^ d2 ^ d4)
}

/// Encodes `bits` (0/1, tail included by the caller): two coded bits per
/// input bit, G1 first.
pub fn encode(bits: &[u8]) -> Vec<u8> {
    let mut s = 0u8;
    let mut out = Vec::with_capacity(2 * bits.len());
    for &b in bits {
        let (g1, g2) = outputs(s, b & 1);
        out.push(g1);
        out.push(g2);
        s = (s << 1 | (b & 1)) & 15;
    }
    out
}

/// Soft Viterbi decoder: `soft[2i]`, `soft[2i+1]` are the G1 and G2 values of
/// step `i` (positive = bit 1, 0 = erased). The path is forced to end in
/// state 0 (the tail). Returns the decoded bits and the number of coded
/// positions (erasures excluded) whose hard decision disagrees with the
/// re-encoded path.
pub fn viterbi(soft: &[f32], out: &mut Vec<u8>) -> u32 {
    let n = soft.len() / 2;
    let mut metric = [f32::NEG_INFINITY; 16];
    metric[0] = 0.0;
    // Survivor decisions: for each step and next state, the input bit of the
    // previous state's oldest bit (which of the two predecessors).
    let mut dec: Vec<u16> = vec![0; n];
    for i in 0..n {
        let (s1, s2) = (soft[2 * i], soft[2 * i + 1]);
        let mut next = [f32::NEG_INFINITY; 16];
        let mut d = 0u16;
        for ns in 0..16u8 {
            let b = ns & 1;
            // Predecessors: ns = ((s << 1) | b) & 15, s = (ns >> 1) | (x << 3).
            let mut best = f32::NEG_INFINITY;
            let mut pick = 0u16;
            for x in 0..2u8 {
                let s = ns >> 1 | x << 3;
                let m = metric[s as usize];
                if m == f32::NEG_INFINITY {
                    continue;
                }
                let (g1, g2) = outputs(s, b);
                let bm = if g1 == 1 { s1 } else { -s1 } + if g2 == 1 { s2 } else { -s2 };
                if m + bm > best {
                    best = m + bm;
                    pick = x as u16;
                }
            }
            next[ns as usize] = best;
            d |= pick << ns;
        }
        dec[i] = d;
        metric = next;
    }
    // Trace back from state 0.
    out.clear();
    out.resize(n, 0);
    let mut s = 0u8;
    for i in (0..n).rev() {
        out[i] = s & 1;
        let x = (dec[i] >> s & 1) as u8;
        s = s >> 1 | x << 3;
    }
    // Count disagreements with the re-encoded path.
    let re = encode(out);
    re.iter().zip(soft).filter(|(c, v)| **v != 0.0 && (**c == 1) != (**v > 0.0)).count() as u32
}

/// Puncturing pattern: per pair of coded bits (G1, G2) within one period,
/// whether each is transmitted.
#[derive(Clone, Copy, Debug)]
pub struct Puncture {
    pub g1: &'static [bool],
    pub g2: &'static [bool],
}

/// SACCH: G2 erased at positions 3 and 6 of each 6 pairs (TS 1-A 4.5.2.1).
pub const PUNCT_SACCH: Puncture = Puncture { g1: &[true; 6], g2: &[true, true, false, true, true, false] };
/// FACCH1: G2 erased at the first of each 2 pairs (TS 1-A 4.5.2.2).
pub const PUNCT_FACCH1: Puncture = Puncture { g1: &[true; 2], g2: &[false, true] };
/// CAC and UDCH/FACCH2: G2 erased at positions 2 and 6 of each 7 pairs
/// (TS 1-A 4.5.1.1, 4.5.2.3).
pub const PUNCT_7: Puncture = Puncture { g1: &[true; 7], g2: &[true, false, true, true, true, false, true] };

impl Puncture {
    /// Spreads `rx` (transmitted soft values) over `pairs` pairs, zeros at the
    /// erased positions.
    pub fn depuncture(&self, rx: &[f32], pairs: usize, out: &mut Vec<f32>) {
        out.clear();
        let p = self.g1.len();
        let mut it = rx.iter();
        for i in 0..pairs {
            for keep in [self.g1[i % p], self.g2[i % p]] {
                out.push(if keep { it.next().copied().unwrap_or(0.0) } else { 0.0 });
            }
        }
    }

    pub fn puncture(&self, coded: &[u8]) -> Vec<u8> {
        let p = self.g1.len();
        let mut out = Vec::with_capacity(coded.len());
        for (i, pair) in coded.chunks(2).enumerate() {
            if self.g1[i % p] {
                out.push(pair[0]);
            }
            if self.g2[i % p] {
                out.push(pair[1]);
            }
        }
        out
    }
}

/// Block interleaver: `rows` x `cols`, written by rows, transmitted by
/// columns. Transmitted position `t` holds row-major position
/// [`interleave_index`]`(t)`.
pub fn interleave_index(t: usize, rows: usize, cols: usize) -> usize {
    let (c, r) = (t / rows, t % rows);
    r * cols + c
}

/// Transmitted order back to row-major order.
pub fn deinterleave<T: Copy + Default>(rx: &[T], rows: usize, cols: usize, out: &mut Vec<T>) {
    out.clear();
    out.resize(rows * cols, T::default());
    for (t, v) in rx.iter().enumerate().take(rows * cols) {
        out[interleave_index(t, rows, cols)] = *v;
    }
}

/// Row-major order to transmitted order.
pub fn interleave<T: Copy + Default>(x: &[T], rows: usize, cols: usize) -> Vec<T> {
    (0..rows * cols).map(|t| x[interleave_index(t, rows, cols)]).collect()
}

/// CRC of `bits` (0/1, MSB first): `n` bits, generator `poly` without its
/// x^n term, register preset to all ones.
pub fn crc(bits: &[u8], poly: u32, n: u32) -> u32 {
    let mask = (1u32 << n) - 1;
    let mut reg = mask;
    for &b in bits {
        let fb = (b as u32 & 1) ^ (reg >> (n - 1) & 1);
        reg = (reg << 1) & mask;
        if fb == 1 {
            reg ^= poly;
        }
    }
    reg
}

/// x^6 + x^5 + x^2 + x + 1 (SACCH).
pub const CRC6: (u32, u32) = (0x27, 6);
/// x^12 + x^11 + x^3 + x^2 + x + 1 (FACCH1).
pub const CRC12: (u32, u32) = (0x80F, 12);
/// x^15 + x^14 + x^11 + x^10 + x^7 + x^6 + x^2 + 1 (UDCH, FACCH2).
pub const CRC15: (u32, u32) = (0x4CC5, 15);
/// x^16 + x^12 + x^5 + 1 (CAC).
pub const CRC16: (u32, u32) = (0x1021, 16);

/// Value of `bits` (MSB first).
pub fn value(bits: &[u8]) -> u64 {
    bits.iter().fold(0u64, |v, &b| v << 1 | (b & 1) as u64)
}

/// `n` bits of `v` (MSB first) appended to `out`.
pub fn push_bits(v: u64, n: usize, out: &mut Vec<u8>) {
    for i in (0..n).rev() {
        out.push((v >> i & 1) as u8);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn viterbi_inverts_encoder_with_errors_and_erasures() {
        let mut x: Vec<u8> = (0..92u32).map(|i| ((i * 7 + 3) % 5 % 2) as u8).collect();
        x.extend([0, 0, 0, 0]);
        let c = encode(&x);
        let tx = PUNCT_FACCH1.puncture(&c);
        assert_eq!(tx.len(), 144);
        let mut soft: Vec<f32> = tx.iter().map(|&b| if b == 1 { 1.0 } else { -1.0 }).collect();
        for k in [5, 40, 77, 120] {
            soft[k] = -soft[k];
        }
        let mut full = Vec::new();
        PUNCT_FACCH1.depuncture(&soft, 96, &mut full);
        let mut out = Vec::new();
        let errs = viterbi(&full, &mut out);
        assert_eq!(out, x);
        assert_eq!(errs, 4);
    }

    #[test]
    fn interleave_round_trip() {
        let x: Vec<u16> = (0..60).collect();
        let t = interleave(&x, 5, 12);
        // Transmitted: Y1, Y13, Y25, Y37, Y49, Y2, ... (TS 1-A figure 4.5-12).
        assert_eq!(&t[..7], &[0, 12, 24, 36, 48, 1, 13]);
        let mut back = Vec::new();
        deinterleave(&t, 5, 12, &mut back);
        assert_eq!(back, x);
    }

    #[test]
    fn crc_detects_single_errors() {
        let mut bits = Vec::new();
        push_bits(0x0123_4567_89AB, 48, &mut bits);
        for (poly, n) in [CRC6, CRC12, CRC15, CRC16] {
            let c = crc(&bits, poly, n);
            let mut w = bits.clone();
            push_bits(c as u64, n as usize, &mut w);
            // With the register preset to ones the remainder of a codeword is
            // not zero, so the check compares against the received CRC.
            for k in 0..bits.len() {
                let mut e = bits.clone();
                e[k] ^= 1;
                assert_ne!(crc(&e, poly, n), c);
            }
        }
    }
}
