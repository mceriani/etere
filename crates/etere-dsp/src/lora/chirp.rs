//! What every channel shares: the chirps and transforms of the six
//! spreading factors, and the filter that takes a packet's symbols from
//! the channel stream at its own offset, instant and clock.

use crate::fir::{kaiser, kaiser_beta, sinc};
use num_complex::Complex32;
use rustfft::{Fft, FftPlanner};
use std::f64::consts::PI;
use std::sync::Arc;

pub const SF_MIN: usize = 7;
pub const SF_MAX: usize = 12;

/// One spreading factor.
pub struct Chirp {
    pub n: usize,
    /// The unshifted up-chirp at one sample per chip.
    up: Vec<Complex32>,
    fft: Arc<dyn Fft<f32>>,
}

/// Taps of the symbol filter, and its steps within a sample.
const TAPS: usize = 64;
const STEPS: usize = 64;
/// Its half width, in bandwidths: the chirp's own half and its skirt.
const CUTOFF: f64 = 0.545;
const ATTEN_DB: f64 = 50.0;

pub struct Tables {
    chirps: Vec<Chirp>,
    filter: Vec<f32>,
    scratch: Vec<Complex32>,
    re: Vec<f32>,
    im: Vec<f32>,
    /// The last symbol before its transform: a tone.
    tone: Vec<Complex32>,
    /// Bandwidth of the noise through the symbol filter, in bandwidths.
    pub noise: f64,
}

/// Where a packet's chirps are: its offset and its sender's clock.
#[derive(Clone, Copy, Debug)]
pub struct Tuning {
    /// Offset in bins (cycles per symbol).
    pub bins: f64,
    /// The sender's clock is fast by this fraction.
    pub drift: f64,
}

impl Default for Tables {
    fn default() -> Tables {
        let mut pl = FftPlanner::new();
        let chirps: Vec<Chirp> = (SF_MIN..=SF_MAX)
            .map(|sf| {
                let n = 1usize << sf;
                let up = (0..n).map(|i| Complex32::from_polar(1.0, (PI * ((i * i) as f64 / n as f64 - i as f64)).rem_euclid(2.0 * PI) as f32)).collect();
                Chirp { n, up, fft: pl.plan_fft_forward(n) }
            })
            .collect();
        let (beta, half) = (kaiser_beta(ATTEN_DB), TAPS as f64 / 2.0);
        let mut filter = Vec::with_capacity(TAPS * (STEPS + 1));
        for s in 0..=STEPS {
            let h: Vec<f64> = (0..TAPS)
                .map(|j| {
                    let x = j as f64 - (TAPS / 2 - 1) as f64 - s as f64 / STEPS as f64;
                    CUTOFF * sinc(CUTOFF * x) * kaiser(x, half, beta)
                })
                .collect();
            let g: f64 = h.iter().sum();
            filter.extend(h.iter().map(|v| (v / g) as f32));
        }
        let noise = 2.0 * filter[..TAPS].iter().map(|&h| (h * h) as f64).sum::<f64>();
        let sc = chirps.iter().map(|c| c.fft.get_inplace_scratch_len()).max().unwrap_or(0);
        Tables { chirps, filter, scratch: vec![Complex32::default(); sc], re: Vec::new(), im: Vec::new(), tone: Vec::new(), noise }
    }
}

/// Eight sums side by side, so that it becomes vector code.
#[inline]
fn dot(a: &[f32], b: &[f32]) -> f32 {
    let mut s = [0f32; 8];
    for (x, y) in a.as_chunks::<8>().0.iter().zip(b.as_chunks::<8>().0) {
        for i in 0..8 {
            s[i] += x[i] * y[i];
        }
    }
    s.iter().sum()
}

/// Samples needed after the last one of a symbol.
pub const TAIL: usize = TAPS / 2 + 1;
/// And before its first.
pub const HEAD: usize = TAPS / 2;

impl Tables {
    pub fn n(&self, sf: usize) -> usize {
        self.chirps[sf - SF_MIN].n
    }

    /// A window of `2 n` stream samples at any instant, every second one
    /// taken, against the up-chirp (or the down-chirp): the spectrum.
    pub fn window(&mut self, sf: usize, x: &[Complex32], down: bool, y: &mut Vec<Complex32>) {
        let c = &self.chirps[sf - SF_MIN];
        y.clear();
        let pairs = x[..2 * c.n].as_chunks::<2>().0;
        if down {
            y.extend(pairs.iter().zip(&c.up).map(|(p, u)| p[0] * u));
        } else {
            y.extend(pairs.iter().zip(&c.up).map(|(p, u)| p[0] * u.conj()));
        }
        c.fft.process_with_scratch(y, &mut self.scratch);
    }

    /// The symbol that starts at `at` (samples of `x`, two per chip; `x`
    /// goes from [`HEAD`] before it to [`TAIL`] after its end), offset and
    /// clock taken off, noise outside its bandwidth filtered away: the
    /// spectrum.
    pub fn symbol(&mut self, sf: usize, x: &[Complex32], at: f64, t: Tuning, down: bool, y: &mut Vec<Complex32>) {
        let c = &self.chirps[sf - SF_MIN];
        let first = at.floor() as usize + 1 - TAPS / 2;
        let len = 2 * c.n + TAPS + 1;
        // Offset off first: the filter is centred on the packet.
        self.re.clear();
        self.im.clear();
        let w = -2.0 * PI * t.bins / (2 * c.n) as f64;
        let p0 = w * (first as f64 - at);
        for (k, b) in x[first..first + len].chunks(256).enumerate() {
            // Exact at the head of every piece, turned within it.
            let (mut r, step) = (Complex32::from_polar(1.0, (p0 + w * (k * 256) as f64) as f32), Complex32::from_polar(1.0, w as f32));
            for v in b {
                let z = v * r;
                self.re.push(z.re);
                self.im.push(z.im);
                r *= step;
            }
        }
        y.clear();
        let adv = 2.0 * (1.0 - t.drift);
        for (i, u) in c.up.iter().enumerate() {
            let p = at - first as f64 - (TAPS / 2 - 1) as f64 + i as f64 * adv;
            let k = p as usize;
            let s = ((p - k as f64) * STEPS as f64 + 0.5) as usize;
            let h = &self.filter[s * TAPS..(s + 1) * TAPS];
            let z = Complex32::new(dot(h, &self.re[k..k + TAPS]), dot(h, &self.im[k..k + TAPS]));
            y.push(if down { z * u } else { z * u.conj() });
        }
        self.tone.clone_from(y);
        c.fft.process_with_scratch(y, &mut self.scratch);
    }

    /// How late the last [`Tables::symbol`] was taken, in chips (a tone
    /// that much higher), if its value was `v`; and the measure's weight,
    /// 0 to 1. The chirp starts again after `n - v` chips, with a jump in
    /// phase that undoes the shift over the whole symbol: each part is
    /// measured by itself, the second half of it against the first.
    pub fn late(&self, v: usize) -> (f64, f64) {
        let n = self.tone.len();
        let w = -2.0 * PI * v as f64 / n as f64;
        let step = Complex32::from_polar(1.0, w as f32);
        let sum = |a: usize, b: usize| {
            let mut t = Complex32::default();
            for from in (a..b).step_by(64) {
                let mut r = Complex32::from_polar(1.0, (w * from as f64).rem_euclid(2.0 * PI) as f32);
                for z in &self.tone[from..(from + 64).min(b)] {
                    t += z * r;
                    r *= step;
                }
            }
            t
        };
        let (mut e, mut g) = (0.0, 0.0);
        for (a, b) in [(0, n - v), (n - v, n)] {
            let half = (b - a) / 2;
            if half < n / 16 {
                continue;
            }
            let turn = (sum(a + half, a + 2 * half) * sum(a, a + half).conj()).arg() as f64;
            let share = ((b - a) as f64 / n as f64).powi(3);
            e += share * turn * n as f64 / (2.0 * PI * half as f64);
            g += share;
        }
        (if g > 0.0 { e / g } else { 0.0 }, g)
    }

    pub fn heap_bytes(&self) -> usize {
        let c: usize = self.chirps.iter().map(|c| 16 * c.n).sum();
        c + 4 * (self.filter.capacity() + self.re.capacity() + self.im.capacity()) + 8 * (self.scratch.capacity() + self.tone.capacity())
    }
}

/// How far a tone is from the bin `k`, in bins (within half a bin), from
/// the spectra of several windows.
pub fn between(specs: &[&[Complex32]], k: i64) -> f64 {
    let (mut a, mut b) = (0.0f64, 0.0f64);
    for y in specs {
        let n = y.len() as i64;
        let at = |i: i64| y[(k + i).rem_euclid(n) as usize];
        let (l, m, r) = (at(-1), at(0), at(1));
        let d = m * 2.0 - l - r;
        a += ((l - r) * d.conj()).re as f64;
        b += d.norm_sqr() as f64;
    }
    if b > 0.0 {
        (a / b).clamp(-0.5, 0.5)
    } else {
        0.0
    }
}
