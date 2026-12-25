//! The bearing from the seconds of [`super::front`]: where the sub-carrier
//! is (a search over the last seconds, all lines and phases of its frequency
//! modulation at once), then the phase of that modulation against the 30 Hz
//! amplitude modulation, added up over all the seconds that agree.

use super::front::{Second, SUBCARRIER_HZ};
use num_complex::{Complex32, Complex64};
use rustfft::{Fft, FftPlanner};
use std::collections::VecDeque;
use std::f64::consts::{PI, TAU};
use std::sync::Arc;

/// Modulation index of the sub-carrier (480 Hz at 30 Hz).
const INDEX: f64 = 16.0;
/// Lines of the sub-carrier used, on either side of it.
const SIDE: usize = 20;
const LINES: usize = 2 * SIDE + 1;
/// The sub-carrier is looked for this far from 9960 Hz (1 % and a margin).
const SUB_RANGE_HZ: f64 = 106.0;
/// Seconds kept as samples (the search uses at most these).
const SEARCH_S: usize = 29;
/// Seconds added up at most.
pub const WINDOW_S: usize = 120;
/// Points of the phase search.
const PHASES: usize = 64;
/// The sub-carrier is there from this power over the noise: the search looks
/// at some 10^6 independent places, noise passes once in 10^6 searches.
const SUB_MIN: f64 = 28.0;
/// Share of the power of the 41 lines that has the phases of the modulation.
const SUB_SHARE: f64 = 0.55;
/// The next best sub-carrier, a multiple of 30 Hz away, at most this share.
const SUB_NEXT: f64 = 0.8;
/// The 30 Hz line is there from this power over the noise.
const AM_MIN: f64 = 14.0;
/// Depth of the 30 Hz modulation that can be a beacon's.
const DEPTH: std::ops::RangeInclusive<f64> = 0.12..=0.55;
/// The frequencies of a lock move this much before it is made again, Hz.
const LOCK_HZ: f64 = 0.12;

fn deg(rad: f64) -> f64 {
    rad.to_degrees()
}

/// `a - b` in degrees, -180 to 180.
pub fn turn(a: f64, b: f64) -> f64 {
    (a - b + 180.0).rem_euclid(360.0) - 180.0
}

/// J_n(x), n = 0...SIDE.
fn bessel(x: f64) -> [f64; SIDE + 1] {
    const N: usize = 200;
    std::array::from_fn(|n| (0..N).map(|i| (i as f64 + 0.5) * PI / N as f64).map(|t| (n as f64 * t - x * t.sin()).cos()).sum::<f64>() / N as f64)
}

/// A second once its lines have been taken.
struct Sums {
    g: f64,
    level: f64,
    first: u64,
    len: usize,
    low: Vec<f32>,
    sub: Vec<Complex32>,
    am: Complex64,
    /// Noise of `am` (its variance), measured beside the line.
    noise: f64,
    lines: [Complex64; LINES],
}

/// Where the lines are: sub-carrier (from 9960 Hz) and modulation.
#[derive(Clone, Copy, Debug)]
struct Lock {
    sub: f64,
    rate: f64,
    /// Corrections found since, Hz.
    dsub: f64,
    drate: f64,
}

/// What the seconds kept say together.
#[derive(Clone, Copy, Debug, Default)]
pub struct Fix {
    /// Power of the 30 Hz line and of the sub-carrier over the noise.
    pub am: f64,
    pub sub: f64,
    /// Depth of the 30 Hz modulation (1 = 100 %).
    pub depth: f64,
    pub sub_hz: f64,
    /// Degrees; the standard error from noise and scatter.
    pub bearing: f64,
    pub sigma: f64,
    /// Scatter of the stretches against what the noise explains (1: all).
    pub scatter: f64,
    pub seconds: usize,
    /// Some stretch disagrees.
    pub apart: bool,
}

pub struct Bearing {
    rate: f64,
    secs: VecDeque<Sums>,
    lock: Option<Lock>,
    /// Power of the sub-carrier at the lock, over the noise.
    power: f64,
    /// It is not where it should be: to be looked for again.
    stale: bool,
    /// Seconds since the last search.
    since: usize,
    weights: [f64; LINES],
    fft: Arc<dyn Fft<f32>>,
    scratch: Vec<Complex32>,
    planner: FftPlanner<f32>,
}

/// Power, phase of the modulation, sum of the lines' own powers.
#[derive(Clone, Copy, Default)]
struct Match {
    power: f64,
    phase: f64,
    lines: f64,
}

impl Bearing {
    pub fn new(narrow_rate: f64) -> Bearing {
        let j = bessel(INDEX);
        let mut planner = FftPlanner::new();
        let fft = planner.plan_fft_forward(PHASES);
        Bearing {
            rate: narrow_rate,
            secs: VecDeque::with_capacity(WINDOW_S + 1),
            lock: None,
            power: 0.0,
            stale: false,
            since: 0,
            weights: std::array::from_fn(|i| {
                let n = i as i64 - SIDE as i64;
                j[n.unsigned_abs() as usize] * if n < 0 && n % 2 != 0 { -1.0 } else { 1.0 }
            }),
            scratch: vec![Complex32::default(); fft.get_inplace_scratch_len()],
            fft,
            planner,
        }
    }

    pub fn clear(&mut self) {
        self.secs.clear();
        self.lock = None;
        self.power = 0.0;
        self.stale = false;
        self.since = 0;
    }

    pub fn seconds(&self) -> usize {
        self.secs.len()
    }

    /// Forgets all but the last `n` seconds; the sub-carrier is looked for
    /// again in them.
    pub fn keep_last(&mut self, n: usize) {
        while self.secs.len() > n {
            self.secs.pop_front();
        }
        self.stale = true;
        self.search();
    }

    pub fn locked(&self) -> bool {
        self.lock.is_some()
    }

    /// Mean C/N0 of the seconds kept, and the last `n` ones' alone.
    pub fn level(&self, n: usize) -> (f64, f64) {
        let all = self.secs.iter().map(|s| s.level).sum::<f64>() / self.secs.len().max(1) as f64;
        let last = self.secs.iter().rev().take(n).map(|s| s.level).sum::<f64>() / n.min(self.secs.len()).max(1) as f64;
        (all, last)
    }

    pub fn memory_bytes(&self) -> usize {
        self.secs.iter().map(|s| std::mem::size_of::<Sums>() + 4 * s.low.capacity() + 8 * s.sub.capacity()).sum()
    }

    pub fn push(&mut self, s: Second) {
        let mut n = Sums { g: s.g, level: s.level, first: s.first, len: s.low.len(), low: s.low, sub: s.sub, am: Complex64::default(), noise: 0.0, lines: [Complex64::default(); LINES] };
        let lock = self.lock.unwrap_or(Lock { sub: 0.0, rate: 30.0, dsub: 0.0, drate: 0.0 });
        take_low(&mut n, self.rate, lock.rate);
        if self.lock.is_some() {
            take_lines(&mut n, self.rate, lock);
        }
        self.secs.push_back(n);
        if self.secs.len() > WINDOW_S {
            self.secs.pop_front();
        }
        // The samples of older seconds are not needed again.
        if self.secs.len() > SEARCH_S {
            let i = self.secs.len() - SEARCH_S - 1;
            self.secs[i].low = Vec::new();
            self.secs[i].sub = Vec::new();
        }
        self.since += 1;
        if self.lock.is_some() {
            self.follow();
        }
        // Rarely, and over more and more seconds.
        let n = self.secs.len();
        let due = if n < 6 { 1 } else if n < 12 { 2 } else { 4 };
        if (self.stale || self.power < SUB_MIN) && n >= 3 && self.since >= due {
            self.since = 0;
            self.search();
        }
    }

    /// The best phase for these lines, whose noise has the variance `noise`.
    fn best_phase(&mut self, z: &[Complex64; LINES], noise: f64) -> Match {
        let mut b = [Complex32::default(); PHASES];
        let mut lines = 0.0;
        for (i, (v, w)) in z.iter().zip(&self.weights).enumerate() {
            let n = i as i64 - SIDE as i64;
            let c = v * w;
            b[n.rem_euclid(PHASES as i64) as usize] = Complex32::new(c.re as f32, c.im as f32);
            lines += v.norm_sqr();
        }
        self.fft.process_with_scratch(&mut b, &mut self.scratch);
        let k = (0..PHASES).max_by(|&i, &j| b[i].norm_sqr().total_cmp(&b[j].norm_sqr())).expect("not empty");
        // From the nearest of the 64 to the top itself.
        let at = |p: f64| z.iter().zip(&self.weights).enumerate().map(|(i, (v, w))| v * w * Complex64::from_polar(1.0, -(i as f64 - SIDE as f64) * p)).sum::<Complex64>().norm_sqr();
        let (mut p, mut h) = (k as f64 / PHASES as f64 * TAU, TAU / PHASES as f64 / 3.0);
        for _ in 0..3 {
            let (a, m, c) = (at(p - h), at(p), at(p + h));
            let q = a - 2.0 * m + c;
            if q < 0.0 {
                p += (0.5 * h * (a - c) / q).clamp(-h, h);
            }
            h /= 4.0;
        }
        Match { power: at(p) / noise, phase: p, lines: lines / noise }
    }

    /// The sub-carrier over the seconds whose samples are kept.
    fn search(&mut self) {
        let from = self.secs.iter().position(|s| !s.sub.is_empty()).unwrap_or(self.secs.len());
        let kept: Vec<&Sums> = self.secs.iter().skip(from).collect();
        let n: usize = kept.iter().map(|s| s.len).sum();
        let g: f64 = kept.iter().map(|s| s.g).sum();
        let m = (n + n / 8).next_power_of_two();
        let fft = self.planner.plan_fft_forward(m);
        let hz = self.rate / m as f64;
        let mut spec: Vec<Complex32> = Vec::with_capacity(m);
        // The modulation is 30 Hz; a line of the amplitude modulation
        // clearly beside it says what else to try.
        let mut rates = vec![30.0];
        spec.extend(kept.iter().flat_map(|s| s.low.iter().map(|&v| Complex32::new(v, 0.0))));
        spec.resize(m, Complex32::default());
        let mut scratch = vec![Complex32::default(); fft.get_inplace_scratch_len()];
        fft.process_with_scratch(&mut spec, &mut scratch);
        let bin = |f: f64| (f / hz).round() as usize;
        let top = (bin(29.65)..=bin(30.35)).max_by(|&a, &b| spec[a].norm_sqr().total_cmp(&spec[b].norm_sqr())).unwrap_or(0);
        let (a, b, c) = (spec[top - 1].norm(), spec[top].norm(), spec[top + 1].norm());
        let f = (top as f64 + f64::from(0.5 * (a - c) / (a - 2.0 * b + c).min(-1e-9)).clamp(-0.5, 0.5)) * hz;
        let power = f64::from(b * b) / (self.rate * self.rate) / (0.5 * g).max(1e-9);
        if power > 25.0 && (f - 30.0).abs() * n as f64 / self.rate > 0.25 {
            rates.push(f);
        }
        spec.clear();
        spec.extend(kept.iter().flat_map(|s| s.sub.iter().copied()));
        spec.resize(m, Complex32::default());
        fft.process_with_scratch(&mut spec, &mut scratch);
        drop(scratch);
        drop(kept);
        // Noise: the median of the bins (the lines are few).
        let mut p: Vec<f32> = (bin(300.0)..bin(620.0)).step_by(3).flat_map(|k| [spec[k].norm_sqr(), spec[m - k].norm_sqr()]).collect();
        let mid = p.len() / 2;
        let floor = (f64::from(*p.select_nth_unstable_by(mid, f32::total_cmp).1) / std::f64::consts::LN_2).max(1e-20);
        let mut found: Option<(f64, f64, f64)> = None;
        for &rate in &rates {
            let steps: [i64; LINES] = std::array::from_fn(|i| ((i as f64 - SIDE as f64) * rate / hz).round() as i64);
            let k = (SUB_RANGE_HZ / hz) as i64;
            let mut pow = Vec::with_capacity(2 * k as usize + 1);
            for c in -k..=k {
                let mut b = [Complex32::default(); PHASES];
                for (i, (s, w)) in steps.iter().zip(&self.weights).enumerate() {
                    b[(i + PHASES - SIDE) % PHASES] = spec[(c + s).rem_euclid(m as i64) as usize] * *w as f32;
                }
                self.fft.process_with_scratch(&mut b, &mut self.scratch);
                pow.push(b.iter().map(|v| v.norm_sqr()).fold(0.0f32, f32::max));
            }
            let top = (0..pow.len()).max_by(|&a, &b| pow[a].total_cmp(&pow[b])).expect("not empty");
            // The same signal seen a few lines beside its place.
            let next = pow.iter().enumerate().filter(|(i, _)| (*i as f64 - top as f64).abs() * hz > 8.0).map(|x| *x.1).fold(0.0f32, f32::max);
            let power = f64::from(pow[top]) / floor;
            if power > SUB_MIN * 0.7 && f64::from(next) < SUB_NEXT * f64::from(pow[top]) && found.is_none_or(|f| power > f.2) {
                found = Some(((top as i64 - k) as f64 * hz, rate, power));
            }
        }
        drop(spec);
        let Some((sub, rate, power)) = found else { return };
        if self.lock.is_some() && !self.stale && power <= self.power {
            return;
        }
        self.stale = false;
        self.lock_at(sub, rate);
        // Not what it seemed once every line is taken where it is.
        self.follow();
    }

    fn lock_at(&mut self, sub: f64, rate: f64) {
        let l = Lock { sub, rate, dsub: 0.0, drate: 0.0 };
        while self.secs.front().is_some_and(|s| s.sub.is_empty()) {
            self.secs.pop_front();
        }
        for s in &mut self.secs {
            take_low(s, self.rate, rate);
            take_lines(s, self.rate, l);
        }
        self.lock = Some(l);
    }

    /// The lines and the 30 Hz of a run of seconds, as of the middle of the
    /// whole window, the lock's corrections taken off; energy, noise.
    fn total(&self, range: std::ops::Range<usize>, l: &Lock) -> ([Complex64; LINES], Complex64, f64, f64) {
        let (mut z, mut am, mut g, mut noise) = ([Complex64::default(); LINES], Complex64::default(), 0.0, 0.0);
        let mid = self.middle();
        for s in self.secs.range(range) {
            let t = (s.first as f64 + 0.5 * s.len as f64) / self.rate - mid;
            let step = Complex64::from_polar(1.0, -TAU * l.drate * t);
            let mut r = Complex64::from_polar(1.0, -TAU * (l.dsub - SIDE as f64 * l.drate) * t);
            for (a, b) in z.iter_mut().zip(&s.lines) {
                *a += b * r;
                r *= step;
            }
            am += s.am * step;
            g += s.g;
            noise += s.noise;
        }
        (z, am, g, noise)
    }

    fn middle(&self) -> f64 {
        let (Some(a), Some(b)) = (self.secs.front(), self.secs.back()) else { return 0.0 };
        0.5 * (a.first as f64 + b.first as f64 + b.len as f64) / self.rate
    }

    /// The frequencies of the lines, a little better each second.
    fn follow(&mut self) {
        let Some(mut l) = self.lock else { return };
        let n = self.secs.len();
        let g: f64 = self.secs.iter().map(|s| s.g).sum();
        let fit = |me: &mut Self, l: &Lock| {
            let z = me.total(0..n, l).0;
            me.best_phase(&z, 0.5 * g).power
        };
        let mut best = fit(self, &l);
        for round in 0..3 {
            for sub in [true, false] {
                let h = if sub { 0.25 } else { 0.25 / 14.0 } / n as f64 / f64::from(1 << round);
                let moved = |x: f64| if sub { Lock { dsub: l.dsub + x, ..l } } else { Lock { drate: l.drate + x, ..l } };
                let (a, c) = (moved(-h), moved(h));
                let (pa, pc) = (fit(self, &a), fit(self, &c));
                let q = pa - 2.0 * best + pc;
                let x = if q < 0.0 { (0.5 * h * (pa - pc) / q).clamp(-2.0 * h, 2.0 * h) } else if pa > pc { -h } else { h };
                let t = moved(x);
                let pt = fit(self, &t);
                for (p, k) in [(pa, a), (pc, c), (pt, t)] {
                    if p > best {
                        (best, l) = (p, k);
                    }
                }
            }
        }
        self.lock = Some(l);
        self.power = best;
        if l.dsub.abs() + 14.0 * l.drate.abs() > LOCK_HZ {
            self.lock_at(l.sub + l.dsub, l.rate + l.drate);
        }
    }

    /// The bearing of a run of seconds alone: phasor (its angle the bearing)
    /// and the variance of its noise; the energy; the sub-carrier's power.
    fn stretch(&mut self, range: std::ops::Range<usize>, whole: f64) -> (Complex64, f64, f64, f64) {
        let l = self.lock.expect("called with a lock");
        let (z, am, g, noise) = self.total(range, &l);
        let m = self.best_phase(&z, 0.5 * g.max(1e-9));
        // Too little of it to say its own phase: the window's.
        let phase = if m.power > 12.0 && turn(deg(m.phase), deg(whole)).abs() < 25.0 { m.phase } else { whole };
        (am.conj() * Complex64::from_polar(1.0, phase), noise.max(0.5 * g), g, m.power)
    }

    /// What the seconds kept say, if the sub-carrier is there.
    pub fn fix(&mut self) -> Option<Fix> {
        let l = self.lock?;
        let n = self.secs.len();
        let (z, _, g, _) = self.total(0..n, &l);
        let m = self.best_phase(&z, 0.5 * g);
        let pieces = if n >= 12 { 6 } else { (n / 2).max(1) };
        let cut: Vec<_> = (0..pieces).map(|i| self.stretch(i * n / pieces..(i + 1) * n / pieces, m.phase)).collect();
        // The stretches have much more of it than the whole: the lock is
        // beside the true frequencies. The next second looks again.
        let apiece: f64 = cut.iter().map(|c| (c.3 - 5.0).max(0.0)).sum();
        if n >= 6 && apiece > 2.0 * SUB_MIN && m.power < 0.5 * apiece {
            self.stale = true;
        }
        let b: Complex64 = cut.iter().map(|c| c.0).sum();
        let noise: f64 = cut.iter().map(|c| c.1).sum();
        let unit = b.conj() / b.norm().max(1e-30);
        let across: f64 = cut.iter().map(|c| (c.0 * unit).im.powi(2) / (0.5 * c.1)).sum();
        let scatter = if pieces > 1 { across / (pieces - 1) as f64 } else { 1.0 };
        // Halves and thirds, each against the rest.
        let mut apart = false;
        for parts in [2, 3] {
            if pieces < parts {
                continue;
            }
            for i in 0..parts {
                let r = i * pieces / parts..(i + 1) * pieces / parts;
                let (a, va) = cut[r].iter().fold((Complex64::default(), 0.0), |s, c| (s.0 + c.0, s.1 + c.1));
                let (o, vo) = (b - a, noise - va);
                let d = turn(deg(a.arg()), deg(o.arg())).abs();
                let e = deg((0.5 * va / a.norm_sqr() + 0.5 * vo / o.norm_sqr()).sqrt());
                apart |= d > 4.0_f64.max(3.5 * e);
            }
        }
        // The mean of the carrier has noise of its own (6 Hz of it).
        let clean = (g - 6.0 * n as f64).max(0.05 * g);
        // The lines' powers hold one share of noise each.
        let share = m.power / (m.lines - LINES as f64).max(m.power * 0.5).max(1e-9);
        Some(Fix {
            am: b.norm_sqr() / noise.max(1e-30),
            sub: if share >= SUB_SHARE { m.power } else { 0.0 },
            depth: 2.0 * b.norm() / clean,
            sub_hz: SUBCARRIER_HZ + l.sub + l.dsub,
            bearing: deg(b.arg()).rem_euclid(360.0),
            sigma: deg((0.5 * noise * scatter.max(1.0)).sqrt() / b.norm().max(1e-30)),
            scatter,
            seconds: n,
            apart,
        })
    }

    /// The bearing of the last `n` seconds against the ones before: the
    /// difference, degrees, and its standard error.
    pub fn newest(&mut self, n: usize) -> Option<(f64, f64)> {
        let l = self.lock?;
        let len = self.secs.len();
        if len < 2 * n {
            return None;
        }
        let z = self.total(0..len, &l).0;
        let g: f64 = self.secs.iter().map(|s| s.g).sum();
        let whole = self.best_phase(&z, 0.5 * g).phase;
        let (a, va, ..) = self.stretch(len - n..len, whole);
        let (b, vb, ..) = self.stretch(0..len - n, whole);
        let e = deg((0.5 * va / a.norm_sqr().max(1e-30) + 0.5 * vb / b.norm_sqr().max(1e-30)).sqrt());
        Some((turn(deg(a.arg()), deg(b.arg())), e))
    }

    /// The sub-carrier of the last `n` seconds does not go on from the ones
    /// before (samples lost, a recording that started again): together they
    /// give much less than the two apart.
    pub fn broken(&mut self, n: usize) -> bool {
        let Some(l) = self.lock else { return false };
        let len = self.secs.len();
        if len < n + 2 {
            return false;
        }
        let (a, _, ga, _) = self.total(len - n..len, &l);
        let (b, _, gb, _) = self.total(0..len - n, &l);
        let all: [Complex64; LINES] = std::array::from_fn(|i| a[i] + b[i]);
        let power = |me: &mut Self, z: &[Complex64; LINES], g: f64| me.best_phase(z, 0.5 * g.max(1e-9)).power;
        let (pa, pb) = (power(self, &a, ga), power(self, &b, gb));
        let whole = ((pa * ga).sqrt() + (pb * gb).sqrt()).powi(2) / (ga + gb);
        pa > SUB_MIN && pb > SUB_MIN && power(self, &all, ga + gb) < 0.5 * whole
    }

    /// The 30 Hz modulation alone, without a sub-carrier: depth, if a line
    /// of a beacon's depth is there.
    pub fn am_only(&self) -> Option<f64> {
        let (mut am, mut g, mut noise) = (Complex64::default(), 0.0, 0.0);
        for s in &self.secs {
            am += s.am;
            g += s.g;
            noise += s.noise;
        }
        let depth = 2.0 * am.norm() / (g - 6.0 * self.secs.len() as f64).max(0.05 * g).max(1e-30);
        (self.secs.len() >= 4 && am.norm_sqr() / noise.max(0.5 * g).max(1e-30) > AM_MIN && DEPTH.contains(&depth)).then_some(depth)
    }
}

impl Fix {
    /// The sub-carrier is there, with its modulation.
    pub fn has_sub(&self) -> bool {
        self.sub >= SUB_MIN
    }

    pub fn has_am(&self) -> bool {
        self.am >= AM_MIN && DEPTH.contains(&self.depth)
    }
}

/// The 30 Hz line of a second and the noise beside it.
fn take_low(s: &mut Sums, fs: f64, rate: f64) {
    let line = |f: f64| {
        let step = Complex64::from_polar(1.0, -TAU * f / fs);
        let mut r = Complex64::from_polar(1.0, -TAU * (f * s.first as f64 / fs).fract());
        let mut a = Complex64::default();
        for &v in &s.low {
            a += r * f64::from(v);
            r *= step;
        }
        a / fs
    };
    s.am = line(rate);
    s.noise = (2..=8).flat_map(|k| [rate - f64::from(k), rate + f64::from(k)]).map(|f| line(f).norm_sqr()).sum::<f64>() / 14.0;
}

/// The lines of the sub-carrier in a second.
fn take_lines(s: &mut Sums, fs: f64, l: Lock) {
    let turns = |f: f64| -TAU * (f * s.first as f64 / fs).fract();
    let low = l.sub - SIDE as f64 * l.rate;
    let (mut r, step) = (Complex64::from_polar(1.0, turns(low)), Complex64::from_polar(1.0, -TAU * low / fs));
    let (mut q, qstep) = (Complex64::from_polar(1.0, turns(l.rate)), Complex64::from_polar(1.0, -TAU * l.rate / fs));
    let mut z = [Complex64::default(); LINES];
    for v in &s.sub {
        let mut w = r * Complex64::new(f64::from(v.re), f64::from(v.im));
        for a in &mut z {
            *a += w;
            w *= q;
        }
        r *= step;
        q *= qstep;
    }
    for a in &mut z {
        *a /= fs;
    }
    s.lines = z;
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn weights_of_the_lines() {
        let j = bessel(INDEX);
        assert!((j[0] + 0.174_899_1).abs() < 1e-6 && (j[1] - 0.090_397_2).abs() < 1e-6, "{j:?}");
        let total: f64 = j[0] * j[0] + 2.0 * j[1..].iter().map(|x| x * x).sum::<f64>();
        assert!((0.99..1.0).contains(&total), "{total}");
    }
}
