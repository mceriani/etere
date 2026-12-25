//! LDPC(174,91) of FT8: the published parity-check matrix (as two tables of
//! constants, checked against each other), a systematic encoder whose
//! generator is derived here from the parity-check matrix by Gaussian
//! elimination, and a belief-propagation decoder (sum-product, flooding
//! schedule, log-likelihood ratios).
//!
//! Codeword order: the 91 systematic bits (77 message + 14 CRC, first bit
//! most significant) then the 83 parity bits.

use std::sync::OnceLock;

/// Codeword length, systematic bits, parity checks.
pub const N: usize = 174;
pub const K: usize = 91;
pub const M: usize = 83;

/// Bits taking part in each parity check (1-based codeword positions,
/// 0 = unused slot). Table of constants from the public description.
const NM: [[u8; 7]; M] = [
    [4, 31, 59, 91, 92, 96, 153],
    [5, 32, 60, 93, 115, 146, 0],
    [6, 24, 61, 94, 122, 151, 0],
    [7, 33, 62, 95, 96, 143, 0],
    [8, 25, 63, 83, 93, 96, 148],
    [6, 32, 64, 97, 126, 138, 0],
    [5, 34, 65, 78, 98, 107, 154],
    [9, 35, 66, 99, 139, 146, 0],
    [10, 36, 67, 100, 107, 126, 0],
    [11, 37, 67, 87, 101, 139, 158],
    [12, 38, 68, 102, 105, 155, 0],
    [13, 39, 69, 103, 149, 162, 0],
    [8, 40, 70, 82, 104, 114, 145],
    [14, 41, 71, 88, 102, 123, 156],
    [15, 42, 59, 106, 123, 159, 0],
    [1, 33, 72, 106, 107, 157, 0],
    [16, 43, 73, 108, 141, 160, 0],
    [17, 37, 74, 81, 109, 131, 154],
    [11, 44, 75, 110, 121, 166, 0],
    [45, 55, 64, 111, 130, 161, 173],
    [8, 46, 71, 112, 119, 166, 0],
    [18, 36, 76, 89, 113, 114, 143],
    [19, 38, 77, 104, 116, 163, 0],
    [20, 47, 70, 92, 138, 165, 0],
    [2, 48, 74, 113, 128, 160, 0],
    [21, 45, 78, 83, 117, 121, 151],
    [22, 47, 58, 118, 127, 164, 0],
    [16, 39, 62, 112, 134, 158, 0],
    [23, 43, 79, 120, 131, 145, 0],
    [19, 35, 59, 73, 110, 125, 161],
    [20, 36, 63, 94, 136, 161, 0],
    [14, 31, 79, 98, 132, 164, 0],
    [3, 44, 80, 124, 127, 169, 0],
    [19, 46, 81, 117, 135, 167, 0],
    [7, 49, 58, 90, 100, 105, 168],
    [12, 50, 61, 118, 119, 144, 0],
    [13, 51, 64, 114, 118, 157, 0],
    [24, 52, 76, 129, 148, 149, 0],
    [25, 53, 69, 90, 101, 130, 156],
    [20, 46, 65, 80, 120, 140, 170],
    [21, 54, 77, 100, 140, 171, 0],
    [35, 82, 133, 142, 171, 174, 0],
    [14, 30, 83, 113, 125, 170, 0],
    [4, 29, 68, 120, 134, 173, 0],
    [1, 4, 52, 57, 86, 136, 152],
    [26, 51, 56, 91, 122, 137, 168],
    [52, 84, 110, 115, 145, 168, 0],
    [7, 50, 81, 99, 132, 173, 0],
    [23, 55, 67, 95, 172, 174, 0],
    [26, 41, 77, 109, 141, 148, 0],
    [2, 27, 41, 61, 62, 115, 133],
    [27, 40, 56, 124, 125, 126, 0],
    [18, 49, 55, 124, 141, 167, 0],
    [6, 33, 85, 108, 116, 156, 0],
    [28, 48, 70, 85, 105, 129, 158],
    [9, 54, 63, 131, 147, 155, 0],
    [22, 53, 68, 109, 121, 174, 0],
    [3, 13, 48, 78, 95, 123, 0],
    [31, 69, 133, 150, 155, 169, 0],
    [12, 43, 66, 89, 97, 135, 159],
    [5, 39, 75, 102, 136, 167, 0],
    [2, 54, 86, 101, 135, 164, 0],
    [15, 56, 87, 108, 119, 171, 0],
    [10, 44, 82, 91, 111, 144, 149],
    [23, 34, 71, 94, 127, 153, 0],
    [11, 49, 88, 92, 142, 157, 0],
    [29, 34, 87, 97, 147, 162, 0],
    [30, 50, 60, 86, 137, 142, 162],
    [10, 53, 66, 84, 112, 128, 165],
    [22, 57, 85, 93, 140, 159, 0],
    [28, 32, 72, 103, 132, 166, 0],
    [28, 29, 84, 88, 117, 143, 150],
    [1, 26, 45, 80, 128, 147, 0],
    [17, 27, 89, 103, 116, 153, 0],
    [51, 57, 98, 163, 165, 172, 0],
    [21, 37, 73, 138, 152, 169, 0],
    [16, 47, 76, 130, 137, 154, 0],
    [3, 24, 30, 72, 104, 139, 0],
    [9, 40, 90, 106, 134, 151, 0],
    [15, 58, 60, 74, 111, 150, 163],
    [18, 42, 79, 144, 146, 152, 0],
    [25, 38, 65, 99, 122, 160, 0],
    [17, 42, 75, 129, 170, 172, 0],
];

/// The three parity checks of each codeword bit (1-based check numbers):
/// the same matrix seen by columns, a second published table used here only
/// to verify the first one.
#[cfg(test)]
const MN: [[u8; 3]; N] = [
    [16, 45, 73], [25, 51, 62], [33, 58, 78], [1, 44, 45], [2, 7, 61], [3, 6, 54],
    [4, 35, 48], [5, 13, 21], [8, 56, 79], [9, 64, 69], [10, 19, 66], [11, 36, 60],
    [12, 37, 58], [14, 32, 43], [15, 63, 80], [17, 28, 77], [18, 74, 83], [22, 53, 81],
    [23, 30, 34], [24, 31, 40], [26, 41, 76], [27, 57, 70], [29, 49, 65], [3, 38, 78],
    [5, 39, 82], [46, 50, 73], [51, 52, 74], [55, 71, 72], [44, 67, 72], [43, 68, 78],
    [1, 32, 59], [2, 6, 71], [4, 16, 54], [7, 65, 67], [8, 30, 42], [9, 22, 31],
    [10, 18, 76], [11, 23, 82], [12, 28, 61], [13, 52, 79], [14, 50, 51], [15, 81, 83],
    [17, 29, 60], [19, 33, 64], [20, 26, 73], [21, 34, 40], [24, 27, 77], [25, 55, 58],
    [35, 53, 66], [36, 48, 68], [37, 46, 75], [38, 45, 47], [39, 57, 69], [41, 56, 62],
    [20, 49, 53], [46, 52, 63], [45, 70, 75], [27, 35, 80], [1, 15, 30], [2, 68, 80],
    [3, 36, 51], [4, 28, 51], [5, 31, 56], [6, 20, 37], [7, 40, 82], [8, 60, 69],
    [9, 10, 49], [11, 44, 57], [12, 39, 59], [13, 24, 55], [14, 21, 65], [16, 71, 78],
    [17, 30, 76], [18, 25, 80], [19, 61, 83], [22, 38, 77], [23, 41, 50], [7, 26, 58],
    [29, 32, 81], [33, 40, 73], [18, 34, 48], [13, 42, 64], [5, 26, 43], [47, 69, 72],
    [54, 55, 70], [45, 62, 68], [10, 63, 67], [14, 66, 72], [22, 60, 74], [35, 39, 79],
    [1, 46, 64], [1, 24, 66], [2, 5, 70], [3, 31, 65], [4, 49, 58], [1, 4, 5],
    [6, 60, 67], [7, 32, 75], [8, 48, 82], [9, 35, 41], [10, 39, 62], [11, 14, 61],
    [12, 71, 74], [13, 23, 78], [11, 35, 55], [15, 16, 79], [7, 9, 16], [17, 54, 63],
    [18, 50, 57], [19, 30, 47], [20, 64, 80], [21, 28, 69], [22, 25, 43], [13, 22, 37],
    [2, 47, 51], [23, 54, 74], [26, 34, 72], [27, 36, 37], [21, 36, 63], [29, 40, 44],
    [19, 26, 57], [3, 46, 82], [14, 15, 58], [33, 52, 53], [30, 43, 52], [6, 9, 52],
    [27, 33, 65], [25, 69, 73], [38, 55, 83], [20, 39, 77], [18, 29, 56], [32, 48, 71],
    [42, 51, 59], [28, 44, 79], [34, 60, 62], [31, 45, 61], [46, 68, 77], [6, 24, 76],
    [8, 10, 78], [40, 41, 70], [17, 50, 53], [42, 66, 68], [4, 22, 72], [36, 64, 81],
    [13, 29, 47], [2, 8, 81], [56, 67, 73], [5, 38, 50], [12, 38, 64], [59, 72, 80],
    [3, 26, 79], [45, 76, 81], [1, 65, 74], [7, 18, 77], [11, 56, 59], [14, 39, 54],
    [16, 37, 66], [10, 28, 55], [15, 60, 70], [17, 25, 82], [20, 30, 31], [12, 67, 68],
    [23, 75, 80], [27, 32, 62], [24, 69, 75], [19, 21, 71], [34, 53, 61], [35, 46, 47],
    [33, 59, 76], [40, 43, 83], [41, 42, 63], [49, 75, 83], [20, 44, 48], [42, 49, 57],
];

/// Parity-check structure in 0-based form, built once.
struct Code {
    /// Codeword bits of each check (6 or 7).
    checks: [[u16; 7]; M],
    check_len: [u8; M],
    /// For each bit: (check, slot in that check's list) of its 3 checks.
    var_edges: [[(u8, u8); 3]; N],
    /// Row i: the systematic bits (as a mask on the 91-bit integer, first
    /// bit most significant) whose sum gives parity bit i.
    gen: [u128; M],
}

fn code() -> &'static Code {
    static CODE: OnceLock<Code> = OnceLock::new();
    CODE.get_or_init(build)
}

fn build() -> Code {
    let mut checks = [[0u16; 7]; M];
    let mut check_len = [0u8; M];
    let mut var_edges = [[(0u8, 0u8); 3]; N];
    let mut var_count = [0usize; N];
    for (m, row) in NM.iter().enumerate() {
        for &c in row.iter().filter(|&&c| c != 0) {
            let n = c as usize - 1;
            let k = check_len[m] as usize;
            checks[m][k] = n as u16;
            check_len[m] += 1;
            assert!(var_count[n] < 3, "bit {n} in more than 3 checks");
            var_edges[n][var_count[n]] = (m as u8, k as u8);
            var_count[n] += 1;
        }
    }
    assert!(var_count.iter().all(|&c| c == 3), "every bit must be in 3 checks");
    Code { checks, check_len, var_edges, gen: derive_generator() }
}

/// Row-reduces H = [A | B] (A: 83x91 on the systematic bits, B: 83x83 on
/// the parity bits) to [A' | I]; then parity = A' * message.
fn derive_generator() -> [u128; M] {
    let mut a = [0u128; M];
    let mut b = [0u128; M];
    for (m, row) in NM.iter().enumerate() {
        for &c in row.iter().filter(|&&c| c != 0) {
            let n = c as usize - 1;
            if n < K {
                a[m] |= 1u128 << (K - 1 - n);
            } else {
                b[m] |= 1u128 << (n - K);
            }
        }
    }
    for p in 0..M {
        let r = (p..M).find(|&r| b[r] >> p & 1 == 1).expect("parity part of H must be invertible");
        a.swap(p, r);
        b.swap(p, r);
        for i in 0..M {
            if i != p && b[i] >> p & 1 == 1 {
                b[i] ^= b[p];
                a[i] ^= a[p];
            }
        }
    }
    debug_assert!((0..M).all(|i| b[i] == 1u128 << i));
    a
}

/// Systematic encoding of the 91 bits (message + CRC, first bit most
/// significant): the 174 codeword bits as 0/1.
pub fn encode(a91: u128) -> [u8; N] {
    let c = code();
    let mut cw = [0u8; N];
    for (i, b) in cw.iter_mut().take(K).enumerate() {
        *b = (a91 >> (K - 1 - i) & 1) as u8;
    }
    for (i, g) in c.gen.iter().enumerate() {
        cw[K + i] = ((a91 & g).count_ones() & 1) as u8;
    }
    cw
}

/// The 91 systematic bits of a codeword as an integer.
pub fn systematic(cw: &[u8; N]) -> u128 {
    cw[..K].iter().fold(0u128, |acc, &b| (acc << 1) | b as u128)
}

/// Number of unsatisfied parity checks of a hard-decision word.
pub fn syndrome_weight(cw: &[u8; N]) -> usize {
    let c = code();
    (0..M)
        .filter(|&m| c.checks[m][..c.check_len[m] as usize].iter().fold(0u8, |acc, &n| acc ^ cw[n as usize]) != 0)
        .count()
}

/// tanh by its Pade approximant of order (7, 6), |error| < 3e-3 for
/// |x| < 4.97 (clamped beyond).
#[inline]
fn fast_tanh(x: f32) -> f32 {
    let x = x.clamp(-4.97, 4.97);
    let x2 = x * x;
    x * (945.0 + x2 * (105.0 + x2)) / (945.0 + x2 * (420.0 + x2 * 15.0))
}

/// atanh by its Pade approximant of order (5, 4): exact near 0, below the
/// true value near +-1 (which limits the largest check messages to ~4.5).
#[inline]
fn fast_atanh(y: f32) -> f32 {
    let y2 = y * y;
    y * (945.0 + y2 * (-735.0 + y2 * 64.0)) / (945.0 + y2 * (-1050.0 + y2 * 225.0))
}

/// Iterations without a new minimum of unsatisfied checks before giving
/// up, and the first iteration where that rule applies.
const STALL_ITERS: usize = 5;
const STALL_MIN_ITER: usize = 8;

/// Belief-propagation decoder with reusable message storage.
pub struct BpDecoder {
    r: [[f32; 7]; M],
    tot: [f32; N],
}

impl Default for BpDecoder {
    fn default() -> Self {
        BpDecoder { r: [[0.0; 7]; M], tot: [0.0; N] }
    }
}

impl BpDecoder {
    /// `llr[i]` = log(P(bit i = 0) / P(bit i = 1)). Returns the codeword and
    /// the iterations used when every parity check is satisfied within
    /// `max_iter` iterations; `None` otherwise.
    pub fn decode(&mut self, llr: &[f32; N], max_iter: usize) -> Option<([u8; N], usize)> {
        let c = code();
        for row in self.r.iter_mut() {
            *row = [0.0; 7];
        }
        self.tot = *llr;
        let mut cw = [0u8; N];
        let (mut best, mut best_it) = (usize::MAX, 0);
        for it in 0..=max_iter {
            for (b, &t) in cw.iter_mut().zip(self.tot.iter()) {
                *b = (t < 0.0) as u8;
            }
            let w = syndrome_weight(&cw);
            if w == 0 {
                return Some((cw, it));
            }
            if w < best {
                best = w;
                best_it = it;
            }
            // Give up when the unsatisfied checks stop decreasing (noise
            // never converges; real codewords do so steadily).
            if it == max_iter || (it >= STALL_MIN_ITER && it - best_it >= STALL_ITERS) {
                break;
            }
            // Check-node update from the variable-to-check messages
            // q = tot - r (extrinsic), tanh rule.
            for m in 0..M {
                let len = c.check_len[m] as usize;
                let mut t = [0f32; 7];
                let mut prod = 1.0f32;
                for k in 0..len {
                    let n = c.checks[m][k] as usize;
                    let q = self.tot[n] - self.r[m][k];
                    let mut v = fast_tanh(0.5 * q);
                    if v.abs() < 1e-7 {
                        v = if v < 0.0 { -1e-7 } else { 1e-7 };
                    }
                    t[k] = v;
                    prod *= v;
                }
                for k in 0..len {
                    let x = (prod / t[k]).clamp(-0.999_999, 0.999_999);
                    self.r[m][k] = 2.0 * fast_atanh(x);
                }
            }
            // Variable-node totals.
            for n in 0..N {
                let mut s = llr[n];
                for &(m, k) in &c.var_edges[n] {
                    s += self.r[m as usize][k as usize];
                }
                self.tot[n] = s;
            }
        }
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn row_and_column_tables_describe_the_same_matrix() {
        let mut from_rows = vec![[false; M]; N];
        let mut weights = [0usize; 2];
        for (m, row) in NM.iter().enumerate() {
            let w = row.iter().filter(|&&c| c != 0).count();
            assert!(w == 6 || w == 7);
            weights[w - 6] += 1;
            for &c in row.iter().filter(|&&c| c != 0) {
                assert!((1..=N as u8).contains(&c));
                assert!(!from_rows[c as usize - 1][m], "duplicate entry");
                from_rows[c as usize - 1][m] = true;
            }
        }
        assert_eq!(weights, [59, 24]);
        for (n, cols) in MN.iter().enumerate() {
            let mut expect = [false; M];
            for &m in cols {
                expect[m as usize - 1] = true;
            }
            assert_eq!(expect.to_vec(), from_rows[n].to_vec(), "bit {n}");
        }
    }

    #[test]
    fn encoder_output_satisfies_every_check() {
        let mut x: u128 = 0x1234_5678_9ABC_DEF0_1357_9BDF;
        for _ in 0..200 {
            x = x.wrapping_mul(0x2545_F491_4F6C_DD1D_0123_4567_89AB_CDEF).wrapping_add(0x9E37_79B9);
            let a91 = x >> 37;
            let cw = encode(a91);
            assert_eq!(syndrome_weight(&cw), 0);
            assert_eq!(systematic(&cw), a91);
        }
        // Each single parity bit alone is not a codeword.
        let mut cw = encode(0);
        cw[K] = 1;
        assert!(syndrome_weight(&cw) > 0);
    }

    #[test]
    fn fast_functions_follow_tanh_and_atanh() {
        for i in -400..=400 {
            let x = i as f32 / 100.0;
            assert!((fast_tanh(x) - x.tanh()).abs() < 3e-3, "tanh {x}");
        }
        for i in -90..=90 {
            let y = i as f32 / 100.0;
            assert!((fast_atanh(y) - y.atanh()).abs() < 0.02, "atanh {y}");
        }
    }

    #[test]
    fn decoder_corrects_noisy_codewords() {
        let mut rng = crate::sonde::synth::Rng(99);
        let mut bp = BpDecoder::default();
        let mut ok = 0;
        for trial in 0..100 {
            let a91 = ((rng.next_u64() as u128) << 64 | rng.next_u64() as u128) >> 37;
            let cw = encode(a91);
            // BPSK at Eb/N0 about 3.5 dB: llr = 2*y/sigma^2.
            let sigma = 0.65f64;
            let mut llr = [0f32; N];
            for i in 0..N {
                let s = if cw[i] == 0 { 1.0 } else { -1.0 };
                let y = s + sigma * rng.gauss().0;
                llr[i] = (2.0 * y / (sigma * sigma)) as f32;
            }
            if let Some((d, _)) = bp.decode(&llr, 50) {
                assert_eq!(d, cw, "trial {trial}: converged to another codeword");
                ok += 1;
            }
        }
        assert!(ok >= 95, "{ok} of 100");
    }
}
