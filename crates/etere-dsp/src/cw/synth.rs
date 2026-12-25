//! Synthetic Morse for the tests: random text, keyed tone with shaped
//! edges, timing jitter, speed changes, white noise at a given
//! signal-to-noise in 100 Hz.

use super::morse::pattern_of;
use num_complex::Complex32;
use std::f64::consts::PI;

/// xorshift64* generator (deterministic tests).
#[derive(Clone, Debug)]
pub struct Rng(pub u64);

impl Rng {
    pub fn next_u64(&mut self) -> u64 {
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        self.0.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }
    pub fn uniform(&mut self) -> f64 {
        ((self.next_u64() >> 11) as f64 + 0.5) / (1u64 << 53) as f64
    }
    pub fn gauss(&mut self) -> (f64, f64) {
        let r = (-2.0 * self.uniform().ln()).sqrt();
        let (s, c) = (2.0 * PI * self.uniform()).sin_cos();
        (r * c, r * s)
    }
    pub fn below(&mut self, n: usize) -> usize {
        (self.next_u64() % n as u64) as usize
    }
}

/// Characters of the random text.
pub const LETTERS: &str = "ABCDEFGHIJKLMNOPQRSTUVWXYZ";
pub const DIGITS: &str = "0123456789";
pub const PUNCT: &str = ".,?/=+-";

/// Random words of 1-7 signs (letters 70 %, digits 20 %, punctuation 10 %)
/// until `chars` signs (spaces not counted).
pub fn random_text(rng: &mut Rng, chars: usize) -> String {
    let l: Vec<char> = LETTERS.chars().collect();
    let d: Vec<char> = DIGITS.chars().collect();
    let p: Vec<char> = PUNCT.chars().collect();
    let mut s = String::new();
    let mut n = 0;
    while n < chars {
        if !s.is_empty() {
            s.push(' ');
        }
        let w = 1 + rng.below(7);
        for _ in 0..w.min(chars - n) {
            let u = rng.uniform();
            let c = if u < 0.7 {
                l[rng.below(l.len())]
            } else if u < 0.9 {
                d[rng.below(d.len())]
            } else {
                p[rng.below(p.len())]
            };
            s.push(c);
            n += 1;
        }
    }
    s
}

/// Key-down / key-up segments (seconds) of a text sent at `wpm`, each
/// element length multiplied by `1 + e`, `e` uniform in `+-jitter`.
/// `wpm_of(i)` gives the speed of the i-th sign (spaces excluded).
pub fn keying(text: &str, wpm_of: &dyn Fn(usize) -> f64, jitter: f64, rng: &mut Rng) -> Vec<(bool, f64)> {
    let mut seg: Vec<(bool, f64)> = vec![(false, 0.5)];
    let mut idx = 0usize;
    let push = |on: bool, units: f64, unit: f64, seg: &mut Vec<(bool, f64)>, rng: &mut Rng| {
        let j = if jitter > 0.0 { 1.0 + jitter * (2.0 * rng.uniform() - 1.0) } else { 1.0 };
        let d = units * unit * j;
        match seg.last_mut() {
            Some(l) if l.0 == on => l.1 += d,
            _ => seg.push((on, d)),
        }
    };
    let words: Vec<&str> = text.split(' ').filter(|w| !w.is_empty()).collect();
    for (wi, w) in words.iter().enumerate() {
        for (ci, c) in w.chars().enumerate() {
            let unit = 1.2 / wpm_of(idx);
            idx += 1;
            let Some(p) = pattern_of(c) else { continue };
            for (ei, e) in p.chars().enumerate() {
                if ei > 0 {
                    push(false, 1.0, unit, &mut seg, rng);
                }
                push(true, if e == '-' { 3.0 } else { 1.0 }, unit, &mut seg, rng);
            }
            if ci + 1 < w.chars().count() {
                push(false, 3.0, unit, &mut seg, rng);
            }
        }
        if wi + 1 < words.len() {
            let unit = 1.2 / wpm_of(idx.saturating_sub(1));
            push(false, 7.0, unit, &mut seg, rng);
        }
    }
    seg.push((false, 1.0));
    seg
}

/// Streams a keyed tone at `freq_hz` (slice at `fs`) with raised-cosine
/// edges of `edge_s`, amplitude `amp`, plus complex white noise giving
/// `snr_db` in 100 Hz (None: no noise).
pub struct KeyedTone {
    seg: Vec<(bool, f64)>,
    si: usize,
    left: f64,
    fs: f64,
    rot: (f64, f64),
    step: (f64, f64),
    env: f64,
    edge_step: f64,
    amp: f64,
    sigma: f64,
    pub rng: Rng,
    n: u64,
}

impl KeyedTone {
    pub fn new(seg: Vec<(bool, f64)>, fs: f64, freq_hz: f64, snr_db: Option<f64>, seed: u64) -> Self {
        let amp = 0.1;
        let sigma = match snr_db {
            // A^2 / (sigma^2 * 100 / fs) = snr  ->  per-component sigma.
            Some(s) => (amp * amp * fs / (100.0 * 10f64.powf(s / 10.0)) / 2.0).sqrt(),
            None => 0.0,
        };
        let w = 2.0 * PI * freq_hz / fs;
        let left = seg.first().map(|s| s.1).unwrap_or(0.0);
        KeyedTone { seg, si: 0, left, fs, rot: (1.0, 0.0), step: (w.cos(), w.sin()), env: 0.0, edge_step: 1.0 / (0.005 * fs), amp, sigma, rng: Rng(seed), n: 0 }
    }

    pub fn total_s(&self) -> f64 {
        self.seg.iter().map(|s| s.1).sum()
    }

    /// Fills `out` (cleared first) with up to `n` samples; false at the end.
    pub fn fill(&mut self, out: &mut Vec<Complex32>, n: usize) -> bool {
        out.clear();
        let dt = 1.0 / self.fs;
        while out.len() < n {
            if self.si >= self.seg.len() {
                break;
            }
            let on = self.seg[self.si].0;
            let target = if on { 1.0 } else { 0.0 };
            if self.env < target {
                self.env = (self.env + self.edge_step).min(1.0);
            } else if self.env > target {
                self.env = (self.env - self.edge_step).max(0.0);
            }
            let shape = 0.5 - 0.5 * (PI * self.env).cos();
            let (cr, ci) = self.rot;
            let mut v = Complex32::new((self.amp * shape * cr) as f32, (self.amp * shape * ci) as f32);
            if self.sigma > 0.0 {
                let (a, b) = self.rng.gauss();
                v += Complex32::new((a * self.sigma) as f32, (b * self.sigma) as f32);
            }
            out.push(v);
            let (sr, si) = self.step;
            self.rot = (cr * sr - ci * si, cr * si + ci * sr);
            self.n += 1;
            if self.n.is_multiple_of(1024) {
                let m = self.rot.0.hypot(self.rot.1);
                self.rot = (self.rot.0 / m, self.rot.1 / m);
            }
            self.left -= dt;
            if self.left <= 0.0 {
                self.si += 1;
                if self.si < self.seg.len() {
                    self.left += self.seg[self.si].1;
                }
            }
        }
        !out.is_empty()
    }
}

/// Edit distance between two strings (on chars) and, for every char of
/// `reference`, whether it was received right (from the alignment).
pub fn align<T: PartialEq>(reference: &[T], got: &[T]) -> (usize, Vec<bool>) {
    let (n, m) = (reference.len(), got.len());
    let w = m + 1;
    let mut d = vec![0u32; (n + 1) * w];
    for (j, v) in d.iter_mut().take(w).enumerate() {
        *v = j as u32;
    }
    for i in 1..=n {
        d[i * w] = i as u32;
        for j in 1..=m {
            let sub = d[(i - 1) * w + j - 1] + u32::from(reference[i - 1] != got[j - 1]);
            let del = d[(i - 1) * w + j] + 1;
            let ins = d[i * w + j - 1] + 1;
            d[i * w + j] = sub.min(del).min(ins);
        }
    }
    let mut right = vec![false; n];
    let (mut i, mut j) = (n, m);
    while i > 0 && j > 0 {
        let here = d[i * w + j];
        if here == d[(i - 1) * w + j - 1] + u32::from(reference[i - 1] != got[j - 1]) {
            right[i - 1] = reference[i - 1] == got[j - 1];
            i -= 1;
            j -= 1;
        } else if here == d[(i - 1) * w + j] + 1 {
            i -= 1;
        } else {
            j -= 1;
        }
    }
    (d[n * w + m] as usize, right)
}

/// Sign sequence of a decoded or sent text: spaces dropped, procedure
/// signs in angle brackets kept as one symbol each.
pub fn signs(text: &str) -> Vec<String> {
    let mut v = Vec::new();
    let mut it = text.chars().peekable();
    while let Some(c) = it.next() {
        if c == ' ' {
            continue;
        }
        if c == '<' {
            let mut s = String::from("<");
            for d in it.by_ref() {
                s.push(d);
                if d == '>' {
                    break;
                }
            }
            v.push(s);
        } else {
            v.push(c.to_string());
        }
    }
    v
}
