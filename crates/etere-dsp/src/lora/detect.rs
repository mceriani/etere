//! The cheap test that always runs: is there a run of equal up-chirps?
//!
//! Every second symbol time (every one for the shortest symbols, whose
//! packets have the least to spare), one window of the channel against the
//! unshifted chirp: a preamble, whatever its instant, is a tone in the same bin of
//! window after window. Each window is measured against its own mean (one
//! loud pulse does not count more than the others), and a few of
//! them are added before looking.
//!
//! What it finds becomes a [`Lead`]: followed window by window until the
//! tone has ended and the two down-chirps after it are found.

use super::chirp::Tables;
use num_complex::Complex32;

/// How the windows are taken.
struct Plan {
    /// Added together, and one every so many symbols: of a preamble of
    /// eight symbols that many are always whole.
    run: usize,
    every: u64,
    /// Two neighbouring bins of the sum, against a mean of 1 per bin and
    /// window: noise gets this far less than once a minute over all spreading
    /// factors, the weakest readable packet nearly twice as far.
    found: f32,
    /// At least [`PRESENT`] of the windows have this much there.
    seen: f32,
}

const DENSE: Plan = Plan { run: 4, every: 1, found: 31.0, seen: 5.5 };
const SPARSE: Plan = Plan { run: 3, every: 2, found: 29.0, seen: 4.0 };
/// The longest symbols taken one by one.
const DENSE_SF: usize = 8;
const PRESENT: usize = 3;
/// A bin counts at most this in each window: the symbols of a strong
/// packet are tones too, each in its own bin.
const CLIP: f32 = 14.0;
/// The tone is still there in one window (two bins, mean 1 each).
const TONE: f32 = 9.0;
/// Windows looked at after the last with the tone: the sync word and the
/// down-chirps are within them.
const AFTER: u32 = 5;
/// Longest preamble followed, windows.
const LONGEST: u32 = 80;

/// Windows of samples a detector and a lead may still need behind them.
pub const KEEP: u64 = 9;
pub const KEEP_LEAD: u64 = 16;

pub struct Detector {
    pub sf: usize,
    /// Stream sample of the next window.
    pub pos: u64,
    ring: Vec<Vec<f32>>,
    filled: usize,
    at: usize,
    /// Bin and window of the last preamble, so that it is taken once.
    last: Option<(i64, u64)>,
}

/// A run of up-chirps found.
#[derive(Clone, Debug)]
pub struct Lead {
    pub sf: usize,
    /// Next window to look at.
    pub pos: u64,
    /// Bin of the tone, and the middle of the windows it was measured on.
    bin: f64,
    bin_at: f64,
    /// Windows since the last with the tone, and in all.
    since: u32,
    seen: u32,
    /// The last window against the down-chirp, and the best pairs so far:
    /// evidence, first sample, bin.
    prev: Vec<f32>,
    best: Vec<(f32, u64, f64)>,
}

/// Places for the down-chirps that are tried: in a weak packet the noise
/// is sometimes higher.
const PLACES: usize = 3;

/// The start of a packet, roughly: what [`super::packet`] starts from.
#[derive(Clone, Copy, Debug)]
pub struct Rough {
    pub sf: usize,
    /// Bins of the up-chirps and of the down-chirps, and where measured
    /// (first sample of a window).
    pub up: f64,
    pub up_at: f64,
    pub down: f64,
    pub down_at: f64,
}

/// Power of the bins over their mean, no more than `clip`.
fn relative(y: &[Complex32], p: &mut Vec<f32>, clip: f32) {
    p.clear();
    p.extend(y.iter().map(|z| z.norm_sqr()));
    let mean = p.iter().sum::<f32>() / p.len() as f32;
    let g = if mean > 0.0 { 1.0 / mean } else { 0.0 };
    for v in p.iter_mut() {
        *v = (*v * g).min(clip);
    }
}

/// The two neighbouring bins with the most: their sum, and the place
/// between them.
fn top(s: &[f32]) -> (f32, f64) {
    let n = s.len();
    let mut best = (s[n - 1] + s[0], n - 1);
    for (k, w) in s.windows(2).enumerate() {
        let v = w[0] + w[1];
        if v > best.0 {
            best = (v, k);
        }
    }
    let (a, b) = (s[best.1].sqrt(), s[(best.1 + 1) % n].sqrt());
    (best.0, best.1 as f64 + (b / (a + b).max(1e-9)) as f64)
}

/// `a` from `b` the short way round, in bins.
fn apart(a: f64, b: f64, n: usize) -> f64 {
    let n = n as f64;
    (a - b + n / 2.0).rem_euclid(n) - n / 2.0
}

impl Detector {
    pub fn new(sf: usize, pos: u64) -> Detector {
        Detector { sf, pos, ring: vec![Vec::new(); if sf <= DENSE_SF { DENSE } else { SPARSE }.run], filled: 0, at: 0, last: None }
    }

    /// The windows complete in `x` (whose first sample is `base`).
    pub fn run(&mut self, t: &mut Tables, x: &[Complex32], base: u64, y: &mut Vec<Complex32>, sum: &mut Vec<f32>, found: &mut Vec<Lead>) {
        let n = t.n(self.sf);
        let step = 2 * n as u64;
        let plan = if self.sf <= DENSE_SF { DENSE } else { SPARSE };
        while self.pos + step <= base + x.len() as u64 {
            t.window(self.sf, &x[(self.pos - base) as usize..], false, y);
            relative(y, &mut self.ring[self.at], CLIP);
            self.at = (self.at + 1) % plan.run;
            self.filled = (self.filled + 1).min(plan.run);
            self.pos += plan.every * step;
            if self.filled < plan.run {
                continue;
            }
            sum.clone_from(&self.ring[0]);
            for w in &self.ring[1..] {
                for (s, v) in sum.iter_mut().zip(w) {
                    *s += v;
                }
            }
            let (v, bin) = top(sum);
            let k = bin.floor() as usize % n;
            if v < plan.found || self.ring.iter().filter(|w| w[k] + w[(k + 1) % n] > plan.seen).count() < PRESENT {
                self.last = None;
                continue;
            }
            let same = self.last.is_some_and(|(k, _)| apart(bin, k as f64, n).abs() < 4.0);
            self.last = Some((bin.round() as i64, self.pos));
            if !same {
                found.push(Lead {
                    sf: self.sf,
                    // The symbol after the last window.
                    pos: self.pos - (plan.every - 1) * step,
                    bin,
                    bin_at: self.pos as f64 - (plan.run as f64 + 1.0) / 2.0 * (plan.every * step) as f64,
                    since: 0,
                    seen: 0,
                    prev: Vec::new(),
                    best: Vec::new(),
                });
            }
        }
    }

    pub fn heap_bytes(&self) -> usize {
        self.ring.iter().map(|r| 4 * r.capacity()).sum()
    }
}

/// What following a lead gives.
pub enum Next {
    Wait,
    Lost,
    /// The likely starts, the best first.
    Start(Vec<Rough>),
}

impl Lead {
    pub fn follow(&mut self, t: &mut Tables, x: &[Complex32], base: u64, y: &mut Vec<Complex32>, p: &mut Vec<f32>) -> Next {
        let n = t.n(self.sf);
        let step = 2 * n as u64;
        while self.pos + step <= base + x.len() as u64 {
            let w = &x[(self.pos - base) as usize..];
            t.window(self.sf, w, false, y);
            relative(y, p, f32::MAX);
            let k = self.bin.floor() as i64;
            let at = |i: i64| p[i.rem_euclid(n as i64) as usize];
            let tone = (k - 1..=k + 1).map(|i| at(i) + at(i + 1)).fold(0.0, f32::max);
            self.since = if tone > TONE { 0 } else { self.since + 1 };
            t.window(self.sf, w, true, y);
            relative(y, p, f32::MAX);
            if !self.prev.is_empty() {
                for (a, b) in self.prev.iter_mut().zip(p.iter()) {
                    *a += b;
                }
                let (v, bin) = top(&self.prev);
                // Neighbouring pairs see the same chirps: once, the best.
                let same = self.best.iter().position(|b| apart(b.2, bin, n).abs() < 2.5);
                match same {
                    Some(i) if self.best[i].0 >= v => {}
                    Some(i) => self.best[i] = (v, self.pos - step, bin),
                    None => self.best.push((v, self.pos - step, bin)),
                }
                self.best.sort_by(|a, b| b.0.total_cmp(&a.0));
                self.best.truncate(PLACES);
            }
            std::mem::swap(&mut self.prev, p);
            self.pos += step;
            self.seen += 1;
            if self.since >= AFTER {
                return Next::Start(self.best.iter().map(|&(_, at, down)| Rough { sf: self.sf, up: self.bin, up_at: self.bin_at, down, down_at: at as f64 }).collect());
            }
            if self.seen > LONGEST {
                return Next::Lost;
            }
        }
        Next::Wait
    }
}
