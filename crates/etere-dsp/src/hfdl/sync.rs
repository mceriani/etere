//! Detection of the preamble in one channel's stream.
//!
//! The preamble starts with the same 127 symbols twice: a sliding
//! correlation of the stream with itself 127 symbols earlier costs next to
//! nothing and holds at any tuning error and through any multipath. Only
//! where it is high the sequence itself is looked for, at every offset
//! within +-150 Hz.

use super::codec::{seq_a, FORMATS, Format, PREAMBLE};
use num_complex::{Complex32, Complex64};
use rustfft::{Fft, FftPlanner};
use std::sync::Arc;

/// Largest tuning error looked for, Hz: +-70 Hz allowed by the standard
/// (transmitters and Doppler), the rest for a receiver whose oscillator is
/// not corrected (7 ppm are 125 Hz at 18 MHz).
pub const MAX_OFFSET_HZ: f64 = 150.0;
/// Normalised self correlation that starts the search. Noise alone gives
/// 0.07 in the mean, a burst at -5 dB (in 3 kHz) 0.3.
const GATE: f64 = 0.17;
/// Share of the energy in the two sequences A at the best offset.
const FOUND: f32 = 0.10;
/// Samples (half symbols) of the sequence A, and around a peak where a
/// better one replaces it.
const LAG: usize = 254;
const AROUND: usize = 300;
/// Chips added up before the transform over the offsets.
const PART: usize = 4;
const NFFT: usize = 128;

/// A preamble found: sample of the first symbol of A, tuning error (Hz),
/// share of the energy, format announced.
#[derive(Clone, Copy, Debug)]
pub struct Found {
    pub at: u64,
    pub offset: f64,
    pub share: f32,
    pub format: Format,
}

pub struct Sync {
    a2: Vec<f32>,
    /// M1 for each format.
    m1: Vec<Vec<f32>>,
    fft: Arc<dyn Fft<f32>>,
    /// Running sums over the 254 samples from `next`: product with the
    /// samples one lag later, with those one symbol later, energies.
    next: u64,
    p: Complex64,
    q: Complex64,
    e: [f64; 2],
    primed: bool,
    best: Option<(u64, f64, f32)>,
    /// Times the full search ran (cost figure).
    pub searches: u64,
}

fn c64(z: Complex32) -> Complex64 {
    Complex64::new(z.re as f64, z.im as f64)
}

impl Sync {
    pub fn new(at: u64) -> Sync {
        let a: Vec<f32> = seq_a().iter().map(|&b| 1.0 - 2.0 * b as f32).collect();
        let m1 = FORMATS.iter().map(|&f| super::codec::preamble(f)[2 * 127..3 * 127].to_vec()).collect();
        Sync {
            a2: [a.clone(), a].concat(),
            m1,
            fft: FftPlanner::new().plan_fft_forward(NFFT),
            next: at,
            p: Complex64::default(),
            q: Complex64::default(),
            e: [0.0; 2],
            primed: false,
            best: None,
            searches: 0,
        }
    }

    /// Samples after the position looked at that the search needs.
    const NEED: usize = 2 * LAG + 2;

    /// Oldest sample still needed.
    pub fn keep_from(&self) -> u64 {
        self.best.map_or(self.next, |b| b.0.min(self.next)).saturating_sub(64)
    }

    /// Looks at the new samples; `z[0]` is sample `base` of the stream.
    pub fn process(&mut self, z: &[Complex32], base: u64, out: &mut Vec<Found>) {
        loop {
            if let Some(b) = self.best {
                // Format known only with the whole preamble in.
                let s = (b.0 - base) as usize;
                if self.next > b.0 + AROUND as u64 {
                    if s + 2 * PREAMBLE + 24 > z.len() {
                        return;
                    }
                    self.best = None;
                    if let Some(format) = self.format(z, s, b.1) {
                        out.push(Found { at: b.0, offset: b.1, share: b.2, format });
                    }
                }
            }
            let s = (self.next - base) as usize;
            if s + Self::NEED > z.len() {
                return;
            }
            if !self.primed {
                self.primed = true;
                (self.p, self.q, self.e) = Default::default();
                for i in s..s + LAG {
                    self.p += c64(z[i + LAG]) * c64(z[i]).conj();
                    self.q += c64(z[i + 2]) * c64(z[i]).conj();
                    self.e[0] += z[i].norm_sqr() as f64;
                    self.e[1] += z[i + LAG].norm_sqr() as f64;
                }
            }
            let e = 0.5 * (self.e[0] + self.e[1]);
            let p = self.p.norm();
            // A plain tone repeats itself after one symbol too.
            if p > GATE * e && self.q.norm() < 0.92 * p {
                self.search(z, s);
            }
            let (o, m, n) = (z[s], z[s + LAG], z[s + 2 * LAG]);
            self.p += c64(n) * c64(m).conj() - c64(m) * c64(o).conj();
            self.q += c64(z[s + LAG + 2]) * c64(m).conj() - c64(z[s + 2]) * c64(o).conj();
            self.e[0] += (m.norm_sqr() - o.norm_sqr()) as f64;
            self.e[1] += (n.norm_sqr() - m.norm_sqr()) as f64;
            self.next += 1;
            if self.next.is_multiple_of(8192) {
                // Fresh sums: no rounding piles up.
                self.primed = false;
            }
        }
    }

    fn search(&mut self, z: &[Complex32], s: usize) {
        self.searches += 1;
        let mut f = [Complex32::default(); NFFT];
        let mut e = 0.0f32;
        for (j, a) in self.a2.chunks(PART).enumerate() {
            let mut c = Complex32::default();
            for (y, &a) in z[s + 2 * PART * j..].iter().step_by(2).zip(a) {
                c += y * a;
                e += y.norm_sqr();
            }
            f[j] = c;
        }
        self.fft.process(&mut f);
        let bin = 1800.0 / PART as f64 / NFFT as f64;
        let lim = (MAX_OFFSET_HZ / bin).ceil() as i64;
        let pw = |k: i64| f[k.rem_euclid(NFFT as i64) as usize].norm_sqr();
        let k = (-lim..=lim).max_by(|&a, &b| pw(a).total_cmp(&pw(b))).unwrap_or(0);
        let share = pw(k) / (self.a2.len() as f32 * e).max(1e-30);
        if share < FOUND || self.best.is_some_and(|b| b.2 >= share) {
            return;
        }
        // Between the bins, from the two beside the peak.
        let (l, c, r) = (pw(k - 1).sqrt(), pw(k).sqrt(), pw(k + 1).sqrt());
        let d = (0.5 * (r - l) / (2.0 * c - l - r).max(1e-20)).clamp(-0.5, 0.5);
        self.best = Some((self.next, (k as f64 + d as f64) * bin, share));
    }

    /// The format whose M1 follows the two A. Some shifts of M1 are as far
    /// apart as two paths can be: what counts is the M1 that comes through
    /// the same paths as the A before it (within +-5 ms of the best one).
    fn format(&self, z: &[Complex32], s: usize, offset: f64) -> Option<Format> {
        const REACH: usize = 18;
        let w = -2.0 * std::f64::consts::PI * offset / 1800.0;
        let turn: Vec<Complex32> = (0..3 * 127).map(|i| Complex32::from_polar(1.0, (w * i as f64) as f32)).collect();
        let mut sum = vec![Complex32::default(); self.m1.len()];
        for d in 0..=2 * REACH {
            let y: Vec<Complex32> = turn.iter().enumerate().map(|(i, r)| z.get((s + d + 2 * i).wrapping_sub(REACH)).copied().unwrap_or_default() * r).collect();
            let c = |y: &[Complex32], m: &[f32]| y.iter().zip(m).map(|(y, m)| y * m).sum::<Complex32>();
            let path = c(&y[..254], &self.a2).conj();
            for (m, sum) in self.m1.iter().zip(&mut sum) {
                *sum += path * c(&y[254..], m);
            }
        }
        let best = (0..sum.len()).max_by(|&a, &b| sum[a].norm_sqr().total_cmp(&sum[b].norm_sqr()))?;
        let rest = (sum.iter().map(|v| v.norm_sqr()).sum::<f32>() - sum[best].norm_sqr()) / (sum.len() - 1) as f32;
        (sum[best].norm_sqr() > 2.5 * rest).then_some(FORMATS[best])
    }
}
