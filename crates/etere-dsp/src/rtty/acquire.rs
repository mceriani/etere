//! Finds a teleprinter signal by measurement: the two tones and their
//! shift (mean spectrum), that they are keyed in opposition (correlation of
//! the two tone envelopes), and the speed and stop length from the lines of
//! the transition spectrum.
//!
//! Speed: a transition detector `(d(t) - d(t - 2.5 ms))^2` on the
//! difference of the two tone envelopes (5 ms filters) has lines at the
//! multiples of the character rate `baud / (6 + stop)` (start + 5 data +
//! stop bits) when the characters follow one another. For every hypothesis
//! (45.45, 50, 75, 100 Bd x 1, 1.5, 2 stop bits) the lines between 0.6 and
//! 2.2 times the speed are compared with the spectrum beside them; the
//! hypothesis with the strongest lines wins.

use crate::cw::filters::{Boxcar, Rot};
use crate::cw::Spotter;
use num_complex::Complex32;
use rustfft::{Fft, FftPlanner};
use std::sync::Arc;

pub const BAUDS: [f64; 4] = [45.45, 50.0, 75.0, 100.0];
pub const STOPS: [f64; 3] = [1.0, 1.5, 2.0];
/// Shift range searched (Hz).
const SHIFT_MIN: f64 = 120.0;
const SHIFT_MAX: f64 = 950.0;
/// Pair search FFT bin (Hz, about).
const PAIR_BIN_HZ: f64 = 4.0;
/// A tone of the pair must have a keyed spotter bin this close (Hz).
const KEYED_TOL_HZ: f64 = 12.0;
/// Statistics (s) after which a measured teleprinter freezes the keyed-tone
/// statistics.
const SETTLED_S: f32 = 10.0;
/// Half width of the centroid that places each tone (Hz).
const CENTROID_HZ: f64 = 20.0;
/// Statistics (s) after which a pair not keyed in opposition is set aside.
const REJECT_S: f32 = 6.0;
/// Correlation above which a pair is set aside (two independent signals
/// are near 0; the tones of one teleprinter clearly negative).
const MAX_RHO_PAIR: f32 = -0.15;
/// Pairs remembered as rejected.
const REJECT_CAP: usize = 16;
/// Time constant of the noise level in the tone filters (s).
const NF_TAU_S: f64 = 2.0;
/// A sample counts for the correlation when the stronger tone is this many
/// times the noise level.
const ACTIVE_OVER_NOISE: f64 = 4.0;
/// Smallest share of the active time either tone must be the stronger.
const MIN_SHARE: f64 = 0.15;
/// Transition spectrum: block length (s) and tick rate (Hz).
const LINE_BLOCK_S: f64 = 4.0;
const LINE_TICK_HZ: f64 = 2000.0;

/// What acquisition knows now.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Acquired {
    /// Lower and upper tone (Hz, slice coordinates).
    pub f_lo: f64,
    pub f_hi: f64,
    /// Tones over the floor in the mean spectrum (dB, the weaker of the two).
    pub level_db: f32,
    /// Correlation of the two tone envelopes (FSK: negative).
    pub rho: f32,
    /// Seconds of envelope statistics behind `rho`.
    pub rho_s: f32,
    /// Best speed hypothesis (0 = none yet) and its stop length.
    pub baud: f64,
    pub stop: f64,
    /// Line score of the best hypothesis and of the best other speed.
    pub score: f32,
    pub score_other: f32,
}

impl Acquired {
    pub fn shift(&self) -> f64 {
        self.f_hi - self.f_lo
    }
    /// Nearest shift family (170, 425, 450, 850 Hz).
    pub fn family(&self) -> f64 {
        let s = self.shift();
        *[170.0, 425.0, 450.0, 850.0].iter().min_by(|a, b| (*a - s).abs().total_cmp(&(*b - s).abs())).unwrap_or(&170.0)
    }
}

pub struct Acquirer {
    /// Keyed-bin statistics: only keyed tones make a pair (a steady
    /// carrier is never one of the two tones).
    keyed: Spotter,
    /// Pairs found not keyed in opposition.
    rejected: Vec<(f64, f64)>,
    /// Noise power in the 15 ms tone filters and samples behind it.
    nf: f64,
    nf_n: u64,
    /// Active samples with the lower tone the stronger.
    dom0: u64,
    fs: f64,
    centre: f64,
    tune: f64,
    // Mean spectrum.
    n: usize,
    hop: usize,
    fft: Arc<dyn Fft<f32>>,
    win: Vec<f32>,
    ring: Vec<Complex32>,
    pos: usize,
    filled: usize,
    since: usize,
    work: Vec<Complex32>,
    scratch: Vec<Complex32>,
    mean: Vec<f32>,
    frames: u64,
    alpha: f32,
    since_search: usize,
    // Current pair and its statistics.
    pair: Option<(f64, f64)>,
    level_db: f32,
    rot: [Rot; 2],
    box15: [Boxcar; 2],
    box5: [Boxcar; 2],
    dec: usize,
    ph: usize,
    acc5: [f32; 2],
    acc15: [f32; 2],
    // Correlation sums.
    s: [f64; 5],
    ns: u64,
    // Transition detector and its spectrum.
    dhist: Vec<f32>,
    dpos: usize,
    block: Vec<f32>,
    lfft: Arc<dyn Fft<f32>>,
    lwork: Vec<Complex32>,
    lscratch: Vec<Complex32>,
    lpow: Vec<f32>,
    blocks: u32,
    tick_rate: f64,
    best: Acquired,
}

impl Acquirer {
    /// Tone pair searched with its centre within `centre_hz +- tune_hz`.
    pub fn new(fs: f64, centre_hz: f64, tune_hz: f64) -> Self {
        let n = (fs / PAIR_BIN_HZ).round().max(64.0) as usize;
        let n = n.next_power_of_two();
        let hop = n / 2;
        let fft = FftPlanner::new().plan_fft_forward(n);
        let win = (0..n).map(|i| (0.5 - 0.5 * (2.0 * std::f64::consts::PI * i as f64 / n as f64).cos()) as f32).collect();
        let dec = (fs / LINE_TICK_HZ).round().max(1.0) as usize;
        let tick_rate = fs / dec as f64;
        let ln = ((LINE_BLOCK_S * tick_rate) as usize).next_power_of_two();
        let lfft = FftPlanner::new().plan_fft_forward(ln);
        let k5 = ((0.005 * fs).round() as usize).max(1);
        let k15 = ((0.015 * fs).round() as usize).max(1);
        let scratch = vec![Complex32::new(0.0, 0.0); fft.get_inplace_scratch_len()];
        let lscratch = vec![Complex32::new(0.0, 0.0); lfft.get_inplace_scratch_len()];
        let dl = ((0.0025 * tick_rate).round() as usize).max(1) + 1;
        let span = tune_hz + SHIFT_MAX / 2.0 + 50.0;
        Acquirer {
            rejected: Vec::with_capacity(REJECT_CAP),
            nf: 0.0,
            nf_n: 0,
            dom0: 0,
            keyed: Spotter::new(fs, centre_hz - span, centre_hz + span),
            fs,
            centre: centre_hz,
            tune: tune_hz,
            n,
            hop,
            fft,
            win,
            ring: vec![Complex32::new(0.0, 0.0); n],
            pos: 0,
            filled: 0,
            since: 0,
            work: vec![Complex32::new(0.0, 0.0); n],
            scratch,
            mean: vec![0.0; n],
            frames: 0,
            alpha: (hop as f64 / fs / 20.0) as f32,
            since_search: 0,
            pair: None,
            level_db: 0.0,
            rot: [Rot::new(0.0, fs), Rot::new(0.0, fs)],
            box15: [Boxcar::new(k15, k15), Boxcar::new(k15, k15)],
            box5: [Boxcar::new(k5, k5), Boxcar::new(k5, k5)],
            dec,
            ph: 0,
            acc5: [0.0; 2],
            acc15: [0.0; 2],
            s: [0.0; 5],
            ns: 0,
            dhist: vec![0.0; dl],
            dpos: 0,
            block: Vec::with_capacity(ln),
            lfft,
            lwork: vec![Complex32::new(0.0, 0.0); ln],
            lscratch,
            lpow: vec![0.0; ln / 2],
            blocks: 0,
            tick_rate,
            best: Acquired::default(),
        }
    }

    /// Bytes held on the heap (FFT plans counted as twiddles and scratch).
    pub fn heap_bytes(&self) -> usize {
        let c = std::mem::size_of::<Complex32>();
        (self.ring.capacity() + self.work.capacity() + self.scratch.capacity() + self.n) * c
            + (self.win.capacity() + self.mean.capacity()) * 4
            + (self.lwork.capacity() + self.lscratch.capacity() + self.lwork.len()) * c
            + (self.block.capacity() + self.lpow.capacity() + self.dhist.capacity()) * 4
            + self.box5.iter().chain(self.box15.iter()).map(|b| b.heap_bytes()).sum::<usize>()
            + self.keyed.heap_bytes()
    }

    /// Diagnostics: pairs set aside and the keyed tones seen (Hz).
    pub fn diagnostics(&self) -> (Vec<(f64, f64)>, Vec<f64>) {
        (self.rejected.clone(), self.keyed.spots().iter().map(|s| s.offset_hz).collect())
    }

    pub fn state(&self) -> Option<Acquired> {
        self.pair.map(|_| self.best)
    }

    /// Samples until the next measurement (the caller may cut its input
    /// there to act on the new state at a fixed moment).
    pub fn until_eval(&self) -> usize {
        (self.fs as usize).max(1) - self.since_search
    }

    /// Feeds samples (cut internally at the measurement moments).
    pub fn process(&mut self, x: &[Complex32]) {
        let mut x = x;
        while !x.is_empty() {
            let n = self.until_eval().min(x.len());
            self.step(&x[..n]);
            x = &x[n..];
        }
    }

    fn step(&mut self, x: &[Complex32]) {
        // The keyed-tone statistics only serve to choose a pair: once the
        // pair is a measured teleprinter they are frozen (saves most of the
        // acquisition cost while reading).
        let settled = self.best.rho <= super::MAX_RHO && self.best.rho_s >= SETTLED_S && self.best.score >= super::MIN_SCORE;
        if !settled {
            self.keyed.process(x);
        }
        for &s in x {
            self.ring[self.pos] = s;
            self.pos = (self.pos + 1) % self.n;
            self.filled = (self.filled + 1).min(self.n);
            self.since += 1;
            if self.since >= self.hop && self.filled == self.n {
                self.since = 0;
                self.frame();
            }
            if self.pair.is_some() {
                self.envelopes(s);
            }
        }
        self.since_search += x.len();
        if self.since_search >= (self.fs as usize).max(1) {
            self.since_search = 0;
            self.search();
            self.evaluate();
        }
    }

    fn frame(&mut self) {
        let n = self.n;
        for i in 0..n {
            self.work[i] = self.ring[(self.pos + i) % n] * self.win[i];
        }
        self.fft.process_with_scratch(&mut self.work, &mut self.scratch);
        self.frames += 1;
        let a = self.alpha.max(1.0 / self.frames as f32);
        for i in 0..n {
            self.mean[i] += a * (self.work[i].norm_sqr() - self.mean[i]);
        }
    }

    fn bin_of(&self, f: f64) -> usize {
        ((f / self.fs * self.n as f64).round() as i64).rem_euclid(self.n as i64) as usize
    }

    /// Centroid of the mean spectrum above `floor` within +-CENTROID_HZ.
    fn centroid(&self, f0: f64, floor: f32) -> f64 {
        let df = self.fs / self.n as f64;
        let h = (CENTROID_HZ / df).round() as i64;
        let c = (f0 / df).round() as i64;
        let (mut sw, mut swf) = (0.0f64, 0.0f64);
        for k in c - h..=c + h {
            let p = (self.mean[k.rem_euclid(self.n as i64) as usize] - floor).max(0.0) as f64;
            sw += p;
            swf += p * k as f64 * df;
        }
        if sw > 0.0 {
            swf / sw
        } else {
            f0
        }
    }

    /// Mean spectrum smoothed over ~25 Hz at frequency `f`.
    fn smooth(&self, f: f64) -> f32 {
        let df = self.fs / self.n as f64;
        let h = ((12.5 / df).round() as i64).max(1);
        let c = (f / df).round() as i64;
        let mut s = 0.0;
        for k in c - h..=c + h {
            s += self.mean[k.rem_euclid(self.n as i64) as usize];
        }
        s / (2 * h + 1) as f32
    }

    fn search(&mut self) {
        if (self.frames as f64) * (self.hop as f64) / self.fs < 2.0 {
            return;
        }
        let df = self.fs / self.n as f64;
        // Floor: median of the smoothed spectrum over the searched region.
        let lo = self.centre - self.tune - SHIFT_MAX / 2.0 - 50.0;
        let hi = self.centre + self.tune + SHIFT_MAX / 2.0 + 50.0;
        let mut vals: Vec<f32> = Vec::new();
        let mut f = lo;
        while f <= hi {
            vals.push(self.mean[self.bin_of(f)]);
            f += df;
        }
        if vals.is_empty() {
            return;
        }
        let mid = vals.len() / 2;
        vals.select_nth_unstable_by(mid, |a, b| a.total_cmp(b));
        let floor = vals[mid].max(1e-30);
        // Precompute the smoothed spectrum on a grid.
        let step = df;
        let m = ((hi - lo) / step) as usize + 1;
        let sm: Vec<f32> = (0..m).map(|i| self.smooth(lo + i as f64 * step)).collect();
        let at = |f: f64| -> f32 {
            let i = ((f - lo) / step).round();
            if i < 0.0 || i as usize >= m {
                0.0
            } else {
                sm[i as usize]
            }
        };
        // Tones that are clearly keyed (the spotter's keyed tones) are
        // preferred to the weakly keyed ones.
        let strong: Vec<f64> = self.keyed.spots().iter().map(|s| s.offset_hz).collect();
        let is_strong = |f: f64| strong.iter().any(|&g| (g - f).abs() <= KEYED_TOL_HZ);
        // The weakly keyed bins, once per search (asking the spotter for each
        // of the ~30 000 candidate pairs cost most of the acquisition).
        let weak = self.keyed.weakly_keyed();
        if weak.is_empty() {
            return;
        }
        let keyed_near = |f: f64| weak.iter().any(|&g| (g - f).abs() <= KEYED_TOL_HZ);
        let mut best = (0.0f32, 0.0f64, 0.0f64);
        let mut best_strong = (0.0f32, 0.0f64, 0.0f64);
        let mut c = self.centre - self.tune;
        while c <= self.centre + self.tune {
            let mut s = SHIFT_MIN;
            while s <= SHIFT_MAX {
                let v = at(c - s / 2.0).min(at(c + s / 2.0));
                if v > best.0
                    && keyed_near(c - s / 2.0)
                    && keyed_near(c + s / 2.0)
                    && !self.rejected.iter().any(|&(a, b)| (a - (c - s / 2.0)).abs() < 15.0 && (b - (c + s / 2.0)).abs() < 15.0)
                {
                    best = (v, c - s / 2.0, c + s / 2.0);
                }
                if v > best_strong.0
                    && is_strong(c - s / 2.0)
                    && is_strong(c + s / 2.0)
                    && !self.rejected.iter().any(|&(a, b)| (a - (c - s / 2.0)).abs() < 15.0 && (b - (c + s / 2.0)).abs() < 15.0)
                {
                    best_strong = (v, c - s / 2.0, c + s / 2.0);
                }
                s += step;
            }
            c += step;
        }
        let new_strong = best_strong.0 > 0.0;
        if new_strong {
            best = best_strong;
        }
        if best.0 <= 0.0 {
            return;
        }
        // Each tone on its local maximum (+-15 Hz).
        let refine = |f0: f64| -> f64 {
            let mut bf = f0;
            let mut bv = at(f0);
            let mut f = f0 - 15.0;
            while f <= f0 + 15.0 {
                if at(f) > bv {
                    bv = at(f);
                    bf = f;
                }
                f += step;
            }
            bf
        };
        let (fl, fh) = (refine(best.1), refine(best.2));
        // Power centroid over +-CENTROID_HZ: the spectrum of a keyed tone is
        // symmetric about it, the smoothed maximum is only within a bin or two.
        let re = |f: f64| (0..3).fold(f, |g, _| self.centroid(g, floor));
        let (fl, fh) = (re(fl), re(fh));
        // A new pair replaces the current one only if clearly stronger
        // (the statistics behind the current pair would be lost).
        if self.rejected.iter().any(|&(a, b)| (a - fl).abs() < 15.0 && (b - fh).abs() < 15.0) {
            return;
        }
        let changed = match self.pair {
            None => true,
            Some((a, b)) => {
                let moved = (a - fl).abs() > 15.0 || (b - fh).abs() > 15.0;
                let upgrade = new_strong && !(is_strong(a) && is_strong(b));
                moved && (upgrade || at(fl).min(at(fh)) > 1.6 * at(a).min(at(b)))
            }
        };
        if changed {
            self.set_pair(fl, fh);
        }
        if let Some((a, b)) = self.pair {
            self.level_db = 10.0 * (at(a).min(at(b)) / floor).max(1e-6).log10();
        }
    }

    fn set_pair(&mut self, fl: f64, fh: f64) {
        self.pair = Some((fl, fh));
        self.rot[0].set(-fl, self.fs);
        self.rot[1].set(-fh, self.fs);
        self.s = [0.0; 5];
        self.ns = 0;
        self.nf = 0.0;
        self.nf_n = 0;
        self.dom0 = 0;
        self.blocks = 0;
        self.block.clear();
        self.lpow.fill(0.0);
        self.best = Acquired { f_lo: fl, f_hi: fh, ..Default::default() };
    }

    fn envelopes(&mut self, s: Complex32) {
        for i in 0..2 {
            let z = s * self.rot[i].next();
            self.acc5[i] += self.box5[i].push(z).norm();
            self.acc15[i] += self.box15[i].push(z).norm_sqr();
        }
        self.ph += 1;
        if self.ph < self.dec {
            return;
        }
        self.ph = 0;
        let k = 1.0 / self.dec as f32;
        let (p0, p1) = ((self.acc15[0] * k) as f64, (self.acc15[1] * k) as f64);
        let d = (self.acc5[1] - self.acc5[0]) * k;
        self.acc5 = [0.0; 2];
        self.acc15 = [0.0; 2];
        // Noise level: while a teleprinter sends, one tone is always off,
        // so the weaker of the two is noise; with no signal both are.
        let m = p0.min(p1);
        self.nf_n += 1;
        let a = (1.0 / self.nf_n as f64).max(1.0 / (NF_TAU_S * self.tick_rate));
        self.nf += a * (m - self.nf);
        // Correlation only while something is sent: pauses (noise on both
        // tones) would dilute it towards 0.
        if self.nf_n as f64 > 0.5 * self.tick_rate && p0.max(p1) > ACTIVE_OVER_NOISE * self.nf {
            self.s[0] += p0;
            self.s[1] += p1;
            self.s[2] += p0 * p0;
            self.s[3] += p1 * p1;
            self.s[4] += p0 * p1;
            self.ns += 1;
            self.dom0 += u64::from(p0 > p1);
        }
        // Transition detector.
        let dl = self.dhist.len();
        let old = self.dhist[self.dpos];
        self.dhist[self.dpos] = d;
        self.dpos = (self.dpos + 1) % dl;
        let e = (d - old) * (d - old);
        self.block.push(e);
        if self.block.len() == self.lwork.len() {
            self.line_block();
        }
    }

    fn line_block(&mut self) {
        let n = self.block.len();
        let mean = self.block.iter().sum::<f32>() / n as f32;
        for (i, w) in self.lwork.iter_mut().enumerate() {
            let h = 0.5 - 0.5 * (2.0 * std::f32::consts::PI * i as f32 / n as f32).cos();
            *w = Complex32::new((self.block[i] - mean) * h, 0.0);
        }
        self.lfft.process_with_scratch(&mut self.lwork, &mut self.lscratch);
        // Each block is normalised by its own level so that a strong
        // stretch does not hide the others.
        let tot: f32 = self.lwork[1..n / 2].iter().map(|c| c.norm_sqr()).sum::<f32>().max(1e-30);
        for (p, c) in self.lpow.iter_mut().zip(&self.lwork[..n / 2]) {
            *p += c.norm_sqr() / tot;
        }
        self.blocks += 1;
        self.block.clear();
    }

    /// Line score of one hypothesis: mean of line power over the local
    /// median beside it.
    fn score(&self, baud: f64, stop: f64) -> f32 {
        let n = self.lwork.len();
        let df = self.tick_rate / n as f64;
        let fc = baud / (6.0 + stop);
        let (j0, j1) = ((0.6 * baud / fc).ceil() as i64, (2.2 * baud / fc).floor() as i64);
        let mut acc = 0.0f32;
        let mut cnt = 0;
        let mut loc: Vec<f32> = Vec::with_capacity(64);
        for j in j0..=j1 {
            let f = j as f64 * fc;
            let k = (f / df).round() as i64;
            if k < 2 || k as usize + 2 >= self.lpow.len() {
                continue;
            }
            let line = (k - 1..=k + 1).map(|q| self.lpow[q as usize]).fold(0.0f32, f32::max);
            // Local reference: +-1.5..4 Hz around the line.
            loc.clear();
            let (a, b) = ((1.5 / df).ceil() as i64, (4.0 / df).ceil() as i64);
            for q in (k - b..=k - a).chain(k + a..=k + b) {
                if q > 0 && (q as usize) < self.lpow.len() {
                    loc.push(self.lpow[q as usize]);
                }
            }
            if loc.is_empty() {
                continue;
            }
            let mid = loc.len() / 2;
            loc.select_nth_unstable_by(mid, |x, y| x.total_cmp(y));
            acc += line / loc[mid].max(1e-30);
            cnt += 1;
        }
        if cnt == 0 {
            0.0
        } else {
            acc / cnt as f32
        }
    }

    fn evaluate(&mut self) {
        let Some((fl, fh)) = self.pair else { return };
        let mut b = Acquired { f_lo: fl, f_hi: fh, level_db: self.level_db, ..Default::default() };
        if self.ns > 10 {
            let n = self.ns as f64;
            let (m0, m1) = (self.s[0] / n, self.s[1] / n);
            let v0 = self.s[2] / n - m0 * m0;
            let v1 = self.s[3] / n - m1 * m1;
            let c = self.s[4] / n - m0 * m1;
            b.rho = (c / (v0 * v1).sqrt().max(1e-30)) as f32;
            b.rho_s = (n / self.tick_rate) as f32;
            // Each tone of a teleprinter carries a fair share of the time
            // sent; a pair where one "tone" is rarely the stronger is one
            // signal and something else, whatever the correlation says
            // (the choice of active samples alone makes two unrelated
            // intermittent tones look opposed).
            let share = self.dom0 as f64 / n;
            if !(MIN_SHARE..=1.0 - MIN_SHARE).contains(&share) {
                b.rho = 0.0;
            }
        }
        if self.blocks >= 2 {
            let mut all: Vec<(f32, f64, f64)> = Vec::new();
            for &bd in &BAUDS {
                for &st in &STOPS {
                    all.push((self.score(bd, st), bd, st));
                }
            }
            all.sort_by(|x, y| y.0.total_cmp(&x.0));
            let top = all[0];
            b.baud = top.1;
            b.stop = top.2;
            b.score = top.0;
            b.score_other = all.iter().find(|x| x.1 != top.1).map(|x| x.0).unwrap_or(0.0);
        }
        // Two tones that are not keyed in opposition after REJECT_S of
        // statistics are two different signals: set aside, try the next pair.
        if b.rho_s >= REJECT_S && b.rho > MAX_RHO_PAIR {
            if self.rejected.len() == REJECT_CAP {
                self.rejected.remove(0);
            }
            self.rejected.push((fl, fh));
            self.pair = None;
            self.best = Acquired::default();
            return;
        }
        self.best = b;
    }
}
