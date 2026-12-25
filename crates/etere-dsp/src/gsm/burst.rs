//! Burst level: channel filter evaluated at the symbol instants, the
//! frequency-correction tone detector and the equaliser (least-squares
//! channel estimate on the training sequence, 5 taps, 16-state max-log
//! sequence estimation run from the training sequence towards both ends).

// Trellis and filter loops index several arrays with the same state number.
#![allow(clippy::needless_range_loop)]

use super::coding::{BURST_BITS, NB_TRAINING_START, SB_TRAINING, SB_TRAINING_START, TSC};
use num_complex::Complex32;

/// Phases of the channel filter table.
const PHASES: usize = 64;
/// Half length of the channel filter (input samples at about 1 MS/s).
pub const HALF: usize = 24;
/// Taps per phase.
const TAPS: usize = 2 * HALF;
/// Channel filter cut-off (-6 dB), Hz.
pub const CHANNEL_CUTOFF_HZ: f64 = 117e3;

/// Channel filter at fractional positions (polyphase table).
pub struct ChannelFilter {
    /// `table[p][i]`: tap for the input sample `m0 - HALF + 1 + i`, phase p/PHASES.
    table: Vec<[f32; TAPS]>,
    /// Noise bandwidth of the filter (Hz).
    pub noise_bw: f64,
}

impl ChannelFilter {
    pub fn new(fi: f64) -> Self {
        let a = 2.0 * CHANNEL_CUTOFF_HZ / fi;
        let mut table = Vec::with_capacity(PHASES + 1);
        for p in 0..=PHASES {
            let frac = p as f64 / PHASES as f64;
            let mut t = [0f32; TAPS];
            let mut sum = 0.0;
            let mut v = [0f64; TAPS];
            for (i, vi) in v.iter_mut().enumerate() {
                // Distance from the output instant m0 + frac to input m0 - HALF + 1 + i.
                let tau = frac + HALF as f64 - 1.0 - i as f64;
                let s = if tau.abs() < 1e-12 {
                    a
                } else {
                    (std::f64::consts::PI * a * tau).sin() / (std::f64::consts::PI * tau)
                };
                let w = if tau.abs() >= HALF as f64 {
                    0.0
                } else {
                    0.54 + 0.46 * (std::f64::consts::PI * tau / HALF as f64).cos()
                };
                *vi = s * w;
                sum += *vi;
            }
            for i in 0..TAPS {
                t[i] = (v[i] / sum) as f32;
            }
            table.push(t);
        }
        let noise_bw = fi * table[0].iter().map(|&x| (x as f64).powi(2)).sum::<f64>();
        ChannelFilter { table, noise_bw }
    }

    /// Filtered value at position `t` of `x` (in samples of `x`); `x` must
    /// cover `t - HALF .. t + HALF + 1`.
    #[inline]
    pub fn at(&self, x: &[Complex32], t: f64) -> Complex32 {
        let m0 = t.floor();
        let p = ((t - m0) * PHASES as f64).round() as usize;
        let start = m0 as isize - HALF as isize + 1;
        if start < 0 || start as usize + TAPS > x.len() {
            return Complex32::new(0.0, 0.0);
        }
        let s = &x[start as usize..start as usize + TAPS];
        let taps = &self.table[p];
        let (mut re, mut im) = (0f32, 0f32);
        for (v, &h) in s.iter().zip(taps) {
            re += v.re * h;
            im += v.im * h;
        }
        Complex32::new(re, im)
    }
}

/// Frequency of the frequency-correction tone above the carrier (Hz).
pub const FCCH_TONE_HZ: f64 = 1625e3 / 24.0;
/// Largest carrier error accepted (Hz).
pub const MAX_ERROR_HZ: f64 = 27e3;

/// Sub-block of the tone detector (search samples).
const SUB: usize = 16;
/// Sub-blocks per window.
const WIN: usize = 4;
/// Window ratio |sum of lag products| / energy needed.
const RATIO_MIN: f64 = 0.4;
/// Lag of the products (search samples, about one symbol).
pub const LAG: usize = 2;
/// Coherence of the products at the longest lag needed for a tone.
const COHERENCE_MIN: f64 = 0.3;
/// Ring of search samples kept for the fine frequency estimate.
const SRING: usize = 2048;

/// A tone found by the detector.
#[derive(Clone, Copy, Debug)]
pub struct ToneFound {
    /// Search-sample index of the centre of the burst.
    pub centre: f64,
    /// Measured carrier error (tone - 67.708 kHz), Hz.
    pub error_hz: f64,
}

/// Frequency-correction burst detector on the channel-filtered stream at
/// half the front-end rate.
pub struct ToneDetector {
    fs: f64,
    ring: Vec<Complex32>,
    /// Index of the next search sample.
    pub n: u64,
    /// First search sample after the last (re)start.
    start: u64,
    sub_e: f64,
    sub_pd: (f64, f64),
    subs: [(f64, f64, f64); WIN],
    nsub: u64,
    run: usize,
    run_first: u64,
}

impl ToneDetector {
    pub fn new(fs: f64, start: u64) -> Self {
        ToneDetector {
            fs,
            ring: vec![Complex32::new(0.0, 0.0); SRING],
            n: start,
            start,
            sub_e: 0.0,
            sub_pd: (0.0, 0.0),
            subs: [(0.0, 0.0, 0.0); WIN],
            nsub: 0,
            run: 0,
            run_first: 0,
        }
    }

    /// Restarts at search sample `start` (after a jump).
    pub fn restart(&mut self, start: u64) {
        *self = ToneDetector::new(self.fs, start);
    }

    /// One search sample; returns a tone when a run of good windows ends.
    pub fn push(&mut self, v: Complex32) -> Option<ToneFound> {
        let n = self.n;
        self.ring[(n as usize) % SRING] = v;
        self.n += 1;
        if n < self.start + LAG as u64 {
            return None;
        }
        let prev = self.ring[((n - LAG as u64) as usize) % SRING];
        let p = v * prev.conj();
        self.sub_pd.0 += p.re as f64;
        self.sub_pd.1 += p.im as f64;
        self.sub_e += v.norm_sqr() as f64;
        if !(n + 1).is_multiple_of(SUB as u64) {
            return None;
        }
        // End of a sub-block: window statistic.
        self.subs[(self.nsub as usize) % WIN] = (self.sub_pd.0, self.sub_pd.1, self.sub_e);
        self.nsub += 1;
        self.sub_pd = (0.0, 0.0);
        self.sub_e = 0.0;
        if self.nsub < WIN as u64 {
            return None;
        }
        let (pr, pi, e) = self.subs.iter().fold((0.0, 0.0, 0.0), |a, s| (a.0 + s.0, a.1 + s.1, a.2 + s.2));
        let ratio = if e > 0.0 { (pr * pr + pi * pi).sqrt() / e } else { 0.0 };
        let f = pi.atan2(pr) * self.fs / (2.0 * std::f64::consts::PI * LAG as f64);
        let good = ratio > RATIO_MIN && (f - FCCH_TONE_HZ).abs() < MAX_ERROR_HZ;
        let window_start = n + 1 - (WIN * SUB) as u64;
        if good {
            if self.run == 0 {
                self.run_first = window_start;
            }
            self.run += 1;
            return None;
        }
        let run = self.run;
        self.run = 0;
        if !(7..=24).contains(&run) {
            return None;
        }
        // The last good window ended one sub-block ago.
        let last_end = n + 1 - SUB as u64;
        let centre = (self.run_first + last_end) as f64 / 2.0;
        self.fine(centre).map(|error_hz| ToneFound { centre, error_hz })
    }

    /// Frequency of the tone around `centre` (coarse, then two longer lags).
    fn fine(&self, centre: f64) -> Option<f64> {
        let half = 110usize;
        let c = centre as u64;
        if c < half as u64 + 1 || c + half as u64 >= self.n || self.n - (c - half as u64) > SRING as u64 {
            return None;
        }
        let s: Vec<Complex32> = (c - half as u64..c + half as u64).map(|k| self.ring[(k as usize) % SRING]).collect();
        let energy: f64 = s.iter().map(|v| v.norm_sqr() as f64).sum();
        // Frequency from the products at `lag` after removing `f`, and their coherence.
        let lag_f = |f: f64, lag: usize| -> (f64, f64) {
            let mut acc = (0.0f64, 0.0f64);
            let rot = Complex32::from_polar(1.0, (-2.0 * std::f64::consts::PI * f / self.fs * lag as f64) as f32);
            for k in lag..s.len() {
                let p = s[k] * rot * s[k - lag].conj();
                acc.0 += p.re as f64;
                acc.1 += p.im as f64;
            }
            let coh = (acc.0 * acc.0 + acc.1 * acc.1).sqrt() / (energy * (s.len() - lag) as f64 / s.len() as f64).max(1e-30);
            (f + acc.1.atan2(acc.0) * self.fs / (2.0 * std::f64::consts::PI * lag as f64), coh)
        };
        let (f1, _) = lag_f(0.0, LAG);
        let (f2, _) = lag_f(f1, 12);
        let (f3, coh) = lag_f(f2, 60);
        // A tone stays coherent over 60 samples (about 30 symbols); data does not.
        if coh < COHERENCE_MIN {
            return None;
        }
        let err = f3 - FCCH_TONE_HZ;
        (err.abs() < MAX_ERROR_HZ).then_some(err)
    }
}

/// Kind of burst for the equaliser.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BurstKind {
    Normal(u8),
    Sync,
}

/// Result of the equaliser.
#[derive(Clone, Debug)]
pub struct BurstOut {
    /// Soft value of every bit (positive = 0).
    pub soft: [f32; BURST_BITS],
    /// Timing found: offset from the expected position (symbols).
    pub timing: f32,
    /// Signal power (sum of the channel taps squared) and noise per sample.
    pub power: f32,
    pub noise: f32,
    /// Training-sequence bits decided wrong (decision with the known neighbours) / tried.
    pub train_errors: u32,
    pub train_bits: u32,
}

impl BurstOut {
    pub fn snr(&self) -> f32 {
        self.power / self.noise.max(1e-20)
    }
}

/// Least-squares solver for one training sequence.
struct Training {
    start: usize,
    bits: Vec<i8>,
    /// Pseudo-inverse rows (5 x equations).
    pinv: Vec<[f32; 5]>,
    first_eq: usize,
}

impl Training {
    fn new(start: usize, bits01: &[u8]) -> Self {
        let bits: Vec<i8> = bits01.iter().map(|&b| 1 - 2 * b as i8).collect();
        let len = bits.len();
        // Equations m = start+2 .. start+len-3: r[m] = sum_k h_k b[m-k], k = -2..2.
        let neq = len - 4;
        let a: Vec<[f64; 5]> = (0..neq).map(|e| std::array::from_fn(|c| bits[e + 2 + 2 - c] as f64)).collect();
        // A^T A
        let mut ata = [[0f64; 5]; 5];
        for row in &a {
            for i in 0..5 {
                for j in 0..5 {
                    ata[i][j] += row[i] * row[j];
                }
            }
        }
        let inv = invert5(ata);
        let pinv = a
            .iter()
            .map(|row| std::array::from_fn(|i| (0..5).map(|j| inv[i][j] * row[j]).sum::<f64>() as f32))
            .collect();
        Training {
            start,
            bits,
            pinv,
            first_eq: start + 2,
        }
    }
}

fn invert5(m: [[f64; 5]; 5]) -> [[f64; 5]; 5] {
    let mut a = m;
    let mut inv = [[0f64; 5]; 5];
    for (i, row) in inv.iter_mut().enumerate() {
        row[i] = 1.0;
    }
    for c in 0..5 {
        let p = (c..5).max_by(|&x, &y| a[x][c].abs().total_cmp(&a[y][c].abs())).unwrap_or(c);
        a.swap(c, p);
        inv.swap(c, p);
        let d = a[c][c];
        if d.abs() < 1e-12 {
            continue;
        }
        for j in 0..5 {
            a[c][j] /= d;
            inv[c][j] /= d;
        }
        for r in 0..5 {
            if r != c {
                let f = a[r][c];
                for j in 0..5 {
                    a[r][j] -= f * a[c][j];
                    inv[r][j] -= f * inv[c][j];
                }
            }
        }
    }
    inv
}

/// The equaliser for normal and synchronisation bursts.
pub struct Equaliser {
    normal: Vec<Training>,
    sync: Training,
    alpha: Vec<[f32; 16]>,
    beta: Vec<[f32; 16]>,
}

impl Default for Equaliser {
    fn default() -> Self {
        Self::new()
    }
}

const NEG: f32 = -1e30;

impl Equaliser {
    pub fn new() -> Self {
        Equaliser {
            normal: (0..8).map(|t| Training::new(NB_TRAINING_START, &TSC[t])).collect(),
            sync: Training::new(SB_TRAINING_START, &SB_TRAINING),
            alpha: Vec::new(),
            beta: Vec::new(),
        }
    }

    /// Channel estimate at offset `d` (symbols) of `r`, where `r[base + i]`
    /// is bit i at the expected timing. Returns taps h_{-2..2}, energy, residual.
    fn estimate(tr: &Training, r: &[Complex32], base: isize) -> ([Complex32; 5], f32, f32) {
        let mut h = [Complex32::new(0.0, 0.0); 5];
        for (e, row) in tr.pinv.iter().enumerate() {
            let v = r[(base + (tr.first_eq + e) as isize) as usize];
            for k in 0..5 {
                h[k] += v * row[k];
            }
        }
        let energy: f32 = h.iter().map(|c| c.norm_sqr()).sum();
        let mut res = 0f32;
        for e in 0..tr.pinv.len() {
            let m = tr.first_eq + e - tr.start;
            let mut p = Complex32::new(0.0, 0.0);
            for (k, hk) in h.iter().enumerate() {
                p += *hk * tr.bits[m + 2 - k] as f32;
            }
            res += (r[(base + (tr.first_eq + e) as isize) as usize] - p).norm_sqr();
        }
        let dof = (tr.pinv.len() - 5).max(1) as f32;
        (h, energy, res / dof)
    }

    /// Equalises one burst. `r[base + i]` is bit i at the expected timing;
    /// `search` symbols are tried on both sides; `r` must have `search + 4`
    /// symbols of margin on both sides.
    pub fn demod(&mut self, r: &[Complex32], base: usize, kind: BurstKind, search: i32) -> Option<BurstOut> {
        let margin = search as usize + 4;
        if base < margin || r.len() < base + BURST_BITS + margin {
            return None;
        }
        let tr = match kind {
            BurstKind::Normal(t) => &self.normal[(t & 7) as usize],
            BurstKind::Sync => &self.sync,
        };
        // Offset with the largest channel energy, then towards a centred channel.
        let mut best = (0i32, f32::MIN);
        for d in -search..=search {
            let (_, e, _) = Self::estimate(tr, r, base as isize + d as isize);
            if e > best.1 {
                best = (d, e);
            }
        }
        let mut d = best.0;
        let (mut h, mut energy, mut noise) = Self::estimate(tr, r, base as isize + d as isize);
        for _ in 0..2 {
            let c = centroid(&h);
            let step = if c > 0.6 {
                1
            } else if c < -0.6 {
                -1
            } else {
                0
            };
            if step == 0 || (d + step).abs() > search + 1 {
                break;
            }
            let (h2, e2, n2) = Self::estimate(tr, r, base as isize + (d + step) as isize);
            if e2 < 0.8 * energy {
                break;
            }
            d += step;
            h = h2;
            energy = e2;
            noise = n2;
        }
        let timing = d as f32 + centroid(&h);
        let noise = noise.max(energy * 1e-4).max(1e-20);
        let b0 = (base as isize + d as isize) as usize;
        let mut out = BurstOut {
            soft: [0.0; BURST_BITS],
            timing,
            power: energy,
            noise,
            train_errors: 0,
            train_bits: 0,
        };
        // Known bits: training and tails (x = 0 for bit 0).
        let mut known = [-1i8; BURST_BITS];
        for i in 0..3 {
            known[i] = 0;
            known[BURST_BITS - 1 - i] = 0;
        }
        for (i, &b) in tr.bits.iter().enumerate() {
            known[tr.start + i] = if b > 0 { 0 } else { 1 };
        }
        // Expected values of the 32 patterns (bit 4 = oldest = b[n-4], bit 0 = b[n]).
        let pred_fwd: [Complex32; 32] = std::array::from_fn(|idx| {
            let b = |bit: usize| if (idx >> bit) & 1 == 0 { 1.0f32 } else { -1.0 };
            h[0] * b(0) + h[1] * b(1) + h[2] * b(2) + h[3] * b(3) + h[4] * b(4)
        });
        let pred_bwd: [Complex32; 32] = std::array::from_fn(|idx| {
            let b = |bit: usize| if (idx >> bit) & 1 == 0 { 1.0f32 } else { -1.0 };
            h[4] * b(0) + h[3] * b(1) + h[2] * b(2) + h[1] * b(3) + h[0] * b(4)
        });
        let inv = 1.0 / noise;
        let te = tr.start + tr.bits.len();
        // Forward: bits te..148, observation r[n-2].
        {
            let n_steps = BURST_BITS - te;
            let obs: Vec<Complex32> = (te..BURST_BITS).map(|n| r[b0 + n - 2]).collect();
            let kn: Vec<i8> = (te..BURST_BITS).map(|n| known[n]).collect();
            let init = (0..4).fold(0usize, |s, k| s | ((known[te - 1 - k] as usize) << k));
            let mut llr = vec![0f32; n_steps];
            bcjr(&mut self.alpha, &mut self.beta, &obs, &pred_fwd, init, &kn, inv, &mut llr);
            out.soft[te..].copy_from_slice(&llr);
        }
        // Backward: bits start-1 down to 0, observation r[n+2].
        {
            let ts = tr.start;
            let obs: Vec<Complex32> = (0..ts).rev().map(|n| r[b0 + n + 2]).collect();
            let kn: Vec<i8> = (0..ts).rev().map(|n| known[n]).collect();
            let init = (0..4).fold(0usize, |s, k| s | ((known[ts + k] as usize) << k));
            let mut llr = vec![0f32; ts];
            bcjr(&mut self.alpha, &mut self.beta, &obs, &pred_bwd, init, &kn, inv, &mut llr);
            for (j, n) in (0..ts).rev().enumerate() {
                out.soft[n] = llr[j];
            }
        }
        // Training region: known values, and the error count with known neighbours.
        for (i, &b) in tr.bits.iter().enumerate() {
            out.soft[tr.start + i] = b as f32 * 50.0;
        }
        for e in 0..tr.pinv.len() {
            let m = tr.first_eq + e - tr.start;
            let mut isi = Complex32::new(0.0, 0.0);
            for (k, hk) in h.iter().enumerate() {
                if k != 2 {
                    isi += *hk * tr.bits[m + 2 - k] as f32;
                }
            }
            let v = (r[b0 + tr.first_eq + e] - isi) * h[2].conj();
            out.train_bits += 1;
            if (v.re >= 0.0) != (tr.bits[m] > 0) {
                out.train_errors += 1;
            }
        }
        Some(out)
    }
}

/// Max-log forward-backward over 16 states. `init`: bits of the four
/// previous symbols (bit 0 = the latest). Writes LLR (positive = 0).
#[allow(clippy::too_many_arguments)]
fn bcjr(alpha: &mut Vec<[f32; 16]>, beta: &mut Vec<[f32; 16]>, obs: &[Complex32], pred: &[Complex32; 32], init: usize, known: &[i8], inv: f32, llr: &mut [f32]) {
    let n = obs.len();
    alpha.clear();
    alpha.resize(n + 1, [NEG; 16]);
    beta.clear();
    beta.resize(n + 1, [0.0; 16]);
    alpha[0][init & 15] = 0.0;
    let gamma = |j: usize, idx: usize| -(obs[j] - pred[idx]).norm_sqr() * inv;
    for j in 0..n {
        let mut next = [NEG; 16];
        for s in 0..16 {
            let a = alpha[j][s];
            if a <= NEG {
                continue;
            }
            for x in 0..2usize {
                if known[j] >= 0 && known[j] as usize != x {
                    continue;
                }
                let idx = (s << 1) | x;
                let ns = idx & 15;
                let m = a + gamma(j, idx);
                if m > next[ns] {
                    next[ns] = m;
                }
            }
        }
        alpha[j + 1] = next;
    }
    for j in (0..n).rev() {
        let mut cur = [NEG; 16];
        for (s, c) in cur.iter_mut().enumerate() {
            for x in 0..2usize {
                if known[j] >= 0 && known[j] as usize != x {
                    continue;
                }
                let idx = (s << 1) | x;
                let m = gamma(j, idx) + beta[j + 1][idx & 15];
                if m > *c {
                    *c = m;
                }
            }
        }
        beta[j] = cur;
        let (mut m0, mut m1) = (NEG, NEG);
        for s in 0..16 {
            let a = alpha[j][s];
            if a <= NEG {
                continue;
            }
            for x in 0..2usize {
                if known[j] >= 0 && known[j] as usize != x {
                    continue;
                }
                let idx = (s << 1) | x;
                let m = a + gamma(j, idx) + beta[j + 1][idx & 15];
                if x == 0 {
                    m0 = m0.max(m);
                } else {
                    m1 = m1.max(m);
                }
            }
        }
        llr[j] = if known[j] >= 0 {
            if known[j] == 0 {
                50.0
            } else {
                -50.0
            }
        } else {
            (m0 - m1).clamp(-50.0, 50.0)
        };
    }
}

/// Centre of the channel energy (taps -2..2).
fn centroid(h: &[Complex32; 5]) -> f32 {
    let e: f32 = h.iter().map(|c| c.norm_sqr()).sum();
    if e <= 0.0 {
        return 0.0;
    }
    h.iter().enumerate().map(|(k, c)| (k as f32 - 2.0) * c.norm_sqr()).sum::<f32>() / e
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn invert5_identity() {
        let m = [
            [4.0, 1.0, 0.0, 0.0, 0.5],
            [1.0, 3.0, 0.2, 0.0, 0.0],
            [0.0, 0.2, 5.0, 1.0, 0.0],
            [0.0, 0.0, 1.0, 2.0, 0.3],
            [0.5, 0.0, 0.0, 0.3, 6.0],
        ];
        let inv = invert5(m);
        for i in 0..5 {
            for j in 0..5 {
                let v: f64 = (0..5).map(|k| m[i][k] * inv[k][j]).sum();
                assert!((v - if i == j { 1.0 } else { 0.0 }).abs() < 1e-9);
            }
        }
    }

    #[test]
    fn equaliser_reads_a_burst_through_an_echo() {
        // Linear model with a 3-tap channel plus echo, noiseless.
        let bits: Vec<u8> = (0..BURST_BITS).map(|i| if !(3..145).contains(&i) { 0 } else { ((i * 7 + i / 5) % 3 == 0) as u8 }).collect();
        let mut b = bits.clone();
        b[61..87].copy_from_slice(&TSC[3]);
        let h = [
            Complex32::new(0.0, 0.2),
            Complex32::new(0.9, 0.1),
            Complex32::new(0.0, -0.3),
            Complex32::new(0.4, 0.0),
            Complex32::new(0.0, 0.0),
        ];
        let margin = 10;
        let sym = |i: isize| if i < 0 || i >= BURST_BITS as isize { 1.0 } else { 1.0 - 2.0 * b[i as usize] as f32 };
        let r: Vec<Complex32> = (0..BURST_BITS + 2 * margin)
            .map(|j| {
                let m = j as isize - margin as isize - 1; // timing off by one symbol
                (0..5).map(|k| h[k] * sym(m - (k as isize - 2))).sum()
            })
            .collect();
        let mut eq = Equaliser::new();
        let o = eq.demod(&r, margin, BurstKind::Normal(3), 2).unwrap();
        for i in 0..BURST_BITS {
            assert_eq!((o.soft[i] < 0.0) as u8, b[i], "bit {i}");
        }
        assert_eq!(o.train_errors, 0);
        assert!((o.timing - 1.0).abs() < 1.0, "{}", o.timing);
    }
}
