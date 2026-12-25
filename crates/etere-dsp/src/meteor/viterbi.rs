//! The convolutional code (rate 1/2, K = 7, CCSDS generators): encoder and
//! a streaming soft-decision Viterbi decoder that also counts how many
//! channel bits it had to correct (the decoded bits encoded again and
//! compared with the hard decisions of its input).

use super::consts::{CONV_G1, CONV_G2};

/// The register: newest bit at bit 6, the six before it below.
#[inline]
fn outputs(reg: u8) -> (u8, u8) {
    (((reg & CONV_G1).count_ones() & 1) as u8, ((reg & CONV_G2).count_ones() & 1) as u8)
}

/// Encoder (state carried across calls: the code runs without a break).
#[derive(Clone, Debug, Default)]
pub struct Encoder {
    state: u8,
}

impl Encoder {
    pub fn new() -> Encoder {
        Encoder { state: 0 }
    }

    /// One data bit in, two channel bits out (G1 first).
    #[inline]
    pub fn push(&mut self, bit: u8) -> (u8, u8) {
        let reg = ((bit & 1) << 6) | self.state;
        self.state = reg >> 1;
        outputs(reg)
    }

    /// Bytes (most significant bit first) to channel bits (0/1).
    pub fn bytes(&mut self, data: &[u8], out: &mut Vec<u8>) {
        for &b in data {
            for k in (0..8).rev() {
                let (a, c) = self.push((b >> k) & 1);
                out.push(a);
                out.push(c);
            }
        }
    }
}

/// Bits decided per traceback beyond the ones output.
const DEPTH: usize = 96;
/// Bits output per traceback.
const CHUNK: usize = 256;
const RING: usize = 1024;

/// Streaming Viterbi decoder. Soft values: positive = bit 0 (larger = surer),
/// 0 = nothing known.
pub struct Viterbi {
    metric: [i32; 64],
    /// Expected (G1, G2) pair, as 2 bits, for (predecessor state, new bit).
    expect: [u8; 128],
    dec: Box<[u64; RING]>,
    /// Hard decisions of the input pairs (2 bits each), for the count of
    /// corrected bits.
    hard: Box<[u8; RING]>,
    steps: u64,
    out: u64,
    reenc: Encoder,
    /// Channel bits compared and found different since the last `take_counts`.
    compared: u64,
    corrected: u64,
}

impl Default for Viterbi {
    fn default() -> Self {
        Self::new()
    }
}

impl Viterbi {
    pub fn new() -> Viterbi {
        let mut expect = [0u8; 128];
        for (i, e) in expect.iter_mut().enumerate() {
            let (s, b) = ((i & 63) as u8, (i >> 6) as u8);
            let (a, c) = outputs((b << 6) | s);
            *e = (a << 1) | c;
        }
        Viterbi { metric: [0; 64], expect, dec: Box::new([0; RING]), hard: Box::new([0; RING]), steps: 0, out: 0, reenc: Encoder::new(), compared: 0, corrected: 0 }
    }

    /// Starts again (unknown state, nothing pending).
    pub fn reset(&mut self) {
        self.metric = [0; 64];
        self.steps = 0;
        self.out = 0;
        self.reenc = Encoder::new();
    }

    /// Data bits decided and output so far (since the reset).
    pub fn output_count(&self) -> u64 {
        self.out
    }

    /// (channel bits compared, of which different) since the last call.
    pub fn take_counts(&mut self) -> (u64, u64) {
        (std::mem::take(&mut self.compared), std::mem::take(&mut self.corrected))
    }

    /// One pair of soft channel values (G1, G2); decided bits are appended
    /// to `bits` (0/1), in order, with a delay of about 100-350 bits.
    pub fn push(&mut self, s1: i32, s2: i32, bits: &mut Vec<u8>) {
        let bm = [s1 + s2, s1 - s2, -s1 + s2, -s1 - s2];
        let m = &self.metric;
        let mut next = [0i32; 64];
        let mut d = 0u64;
        for i in 0..32 {
            let (p0, p1) = (2 * i, 2 * i + 1);
            // New bit 0 -> state i; new bit 1 -> state i + 32.
            let a0 = m[p0] + bm[self.expect[p0] as usize];
            let a1 = m[p1] + bm[self.expect[p1] as usize];
            if a1 > a0 {
                next[i] = a1;
                d |= 1 << i;
            } else {
                next[i] = a0;
            }
            let b0 = m[p0] + bm[self.expect[64 + p0] as usize];
            let b1 = m[p1] + bm[self.expect[64 + p1] as usize];
            if b1 > b0 {
                next[i + 32] = b1;
                d |= 1 << (i + 32);
            } else {
                next[i + 32] = b0;
            }
        }
        if next[0] > 1 << 28 || next[0] < -(1 << 28) {
            let base = next[0];
            for v in next.iter_mut() {
                *v -= base;
            }
        }
        self.metric = next;
        let at = (self.steps % RING as u64) as usize;
        self.dec[at] = d;
        self.hard[at] = (((s1 < 0) as u8) << 1) | (s2 < 0) as u8;
        self.steps += 1;
        if self.steps - self.out >= (DEPTH + CHUNK) as u64 {
            self.traceback(CHUNK, bits);
        }
    }

    /// Decides every pending bit (end of the stream or of a lock).
    pub fn flush(&mut self, bits: &mut Vec<u8>) {
        let n = (self.steps - self.out) as usize;
        if n > 0 {
            self.traceback_from_end(n, bits);
        }
    }

    fn best_state(&self) -> usize {
        let mut best = 0;
        for s in 1..64 {
            if self.metric[s] > self.metric[best] {
                best = s;
            }
        }
        best
    }

    /// Outputs the `count` oldest pending bits, tracing back from the best
    /// state at the newest step.
    fn traceback(&mut self, count: usize, bits: &mut Vec<u8>) {
        self.traceback_from_end(count, bits);
    }

    fn traceback_from_end(&mut self, count: usize, bits: &mut Vec<u8>) {
        let mut state = self.best_state();
        let mut step = self.steps;
        let first = self.out + count as u64;
        let mut tmp = [0u8; DEPTH + CHUNK];
        let mut k = (self.steps - self.out) as usize;
        debug_assert!(k <= tmp.len());
        while step > self.out {
            step -= 1;
            k -= 1;
            let d = self.dec[(step % RING as u64) as usize];
            let bit = (state >> 5) as u8;
            if step < first {
                tmp[k] = bit;
            }
            state = ((state << 1) & 63) | ((d >> state) & 1) as usize;
        }
        for (j, &b) in tmp[..count].iter().enumerate() {
            bits.push(b);
            let (a, c) = self.reenc.push(b);
            let h = self.hard[((self.out + j as u64) % RING as u64) as usize];
            self.compared += 2;
            self.corrected += ((a != (h >> 1)) as u64) + ((c != (h & 1)) as u64);
        }
        self.out = first;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sync_word_after_the_code() {
        let mut e = Encoder::new();
        let mut bits = Vec::new();
        e.bytes(&super::super::consts::SYNC, &mut bits);
        let v = bits.iter().fold(0u64, |a, &b| (a << 1) | b as u64);
        assert_eq!(v, super::super::consts::SYNC_CODED);
        assert_eq!(v ^ u64::MAX, 0xFCA2_B63D_B00D_9794);
    }

    #[test]
    fn decodes_with_errors_and_counts_them() {
        let mut rng = 12345u64;
        let mut next = || {
            rng ^= rng << 13;
            rng ^= rng >> 7;
            rng ^= rng << 17;
            rng
        };
        let data: Vec<u8> = (0..20000).map(|_| (next() & 1) as u8).collect();
        let mut e = Encoder::new();
        let mut v = Viterbi::new();
        let mut out = Vec::new();
        let mut flipped = 0;
        for &b in &data {
            let (a, c) = e.push(b);
            let mut s = [if a == 0 { 40 } else { -40 }, if c == 0 { 40 } else { -40 }];
            for x in s.iter_mut() {
                if next() % 60 == 0 {
                    *x = -*x;
                    flipped += 1;
                }
            }
            v.push(s[0], s[1], &mut out);
        }
        v.flush(&mut out);
        assert_eq!(out.len(), data.len());
        // The end is not terminated: its last bits are guesses.
        assert_eq!(out[..data.len() - 32], data[..data.len() - 32]);
        let (n, c) = v.take_counts();
        assert_eq!(n, 40000);
        assert!(c.abs_diff(flipped) <= 40, "{c} {flipped}");
    }
}
