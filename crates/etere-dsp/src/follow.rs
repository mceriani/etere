//! Frequency follower for FM voice and data from amateur satellites: in
//! NFM, with the dial inside 145.800-146.000 or 435.000-438.000 MHz, the
//! listening channel follows the frequency shift of a pass by itself.
//!
//! # Method
//!
//! Runs on the listening channel (the receiver's DDC output, about 48 kHz,
//! before the channel filter, so it sees about +-18 kHz). Power spectra of
//! [`FFT_LEN`]-sample frames (Hann) are summed in groups of [`FRAMES`]
//! (about 0.17 s), each frame at its place in absolute frequency (the
//! follower's own shift added back, so a fixed line stays in its bin while
//! the channel moves); each group is one analysis:
//! * noise floor: a low percentile of the bins;
//! * fixed spurs: narrow lines that stand out of a long average (about
//!   2 s) are left out, except within [`OWN_LINE_HZ`] of the signal being
//!   followed (its own unmodulated carrier). The long average is fed only
//!   when nothing to follow is in sight, so the lines of a followed FM
//!   signal (a steady tone gives discrete lines too) never become spurs;
//! * not following: the strongest 6 kHz stretch inside the search range;
//!   it starts the follower when it stands [`START_SNR`] over the noise, is
//!   modulated (RMS width of its spectrum at least [`MIN_WIDTH_HZ`]: FM
//!   voice and data are, a steady carrier is not) and is found at the same
//!   place in [`START_HITS`] analyses in a row (0.3 s);
//! * following: the power-weighted centre of the spectrum within
//!   +-[`WINDOW_HZ`] of the followed frequency (for a constant-envelope
//!   signal this is its mean frequency, the carrier for audio without DC),
//!   tracked with its rate of change (an alpha-beta tracker: [`ALPHA`],
//!   [`BETA`]; [`ALPHA_FRESH`] for the first analyses of a transmission),
//!   so a pass's ramp is followed without lag and the measurement's noise
//!   (speech moves the mean frequency of short windows) is smoothed. A
//!   wobbling shift would bias the NFM demodulator's click detector and
//!   distort loud tones. Without a signal the offset stays (rate 0); after
//!   [`HOLD_S`] it goes back to 0.
//!
//! The shift applied to the channel moves smoothly towards the tracked
//! one (time constant [`SMOOTH_S`]), which keeps up with 400 Hz/s.
//!
//! While following, the fixed spurs it knows are taken out of the channel
//! before the demodulator ([`Follower::cancel_spurs`]): the shifted channel
//! can bring a birdie that was outside it inside, where a steady carrier
//! stronger than the satellite would capture the FM demodulator. Each one
//! is estimated (amplitude and phase, about +-[`CANCEL_HZ`] around it, its
//! frequency refined from its own rotation) and subtracted.

use num_complex::Complex32;
use rustfft::{Fft, FftPlanner};
use std::sync::Arc;

/// Frame length of the spectra, samples (about 47 Hz bins at 48 kHz).
pub const FFT_LEN: usize = 1024;
/// Frames per analysis.
const FRAMES: u32 = 8;
/// Usable part of the channel (the DDC's flat passband), fraction of the rate.
const USABLE: f64 = 0.38;
/// Start: power over the noise in the strongest 6 kHz, per bin, as a fraction of the noise.
const START_SNR: f64 = 0.5;
/// Keep following: the same, in the window around the followed frequency.
const KEEP_SNR: f64 = 0.3;
/// Half-width of the start search stretch, Hz.
const START_HALF_HZ: f64 = 3_000.0;
/// Half-width of the window measured while following, Hz.
const WINDOW_HZ: f64 = 6_500.0;
/// A modulated signal: RMS width of its spectrum at least this, Hz.
const MIN_WIDTH_HZ: f64 = 600.0;
/// Analyses in a row with the signal found at the same place (+-1.5 kHz).
const START_HITS: u32 = 2;
/// A line this close to the followed frequency is its own carrier, Hz.
const OWN_LINE_HZ: f64 = 300.0;
/// Without the signal for this long, the offset goes back to 0, s.
pub const HOLD_S: f64 = 60.0;
/// Time constant of the applied shift, s.
const SMOOTH_S: f64 = 0.15;
/// Time constant of the long average (spurs), s.
const LONG_S: f64 = 2.0;
/// Bins left out either side of a spur (its window leakage).
const SPUR_BINS: usize = 3;
/// Tracker: fraction of the measured difference taken per analysis, and
/// of the difference per analysis time taken into the rate.
const ALPHA: f64 = 0.2;
const BETA: f64 = 0.022;
/// The same for the first [`FRESH_ANALYSES`] analyses of a transmission.
const ALPHA_FRESH: f64 = 0.5;
const FRESH_ANALYSES: u32 = 3;
/// Largest rate followed, Hz/s.
const MAX_RATE: f64 = 1_000.0;
/// Bandwidth of a spur's estimate in the canceller, Hz.
const CANCEL_HZ: f64 = 40.0;
/// Spurs cancelled at most (the strongest).
const MAX_CANCEL: usize = 4;
/// The long average is fed after this many quiet analyses in a row (the
/// ones that straddle the end of a transmission are left out, so a
/// signal's own lines never become spurs).
const CALM_ANALYSES: u32 = 3;

/// One fixed spur taken out of the channel.
struct Canceller {
    /// Absolute frequency (from the dial), Hz, and where the long average
    /// put it (the refinement stays within a bin of it).
    hz: f64,
    hz0: f64,
    /// Its phasor in the channel now.
    p: Complex32,
    /// Its estimated complex amplitude.
    a: Complex32,
    /// Long-average power (to keep the strongest).
    power: f32,
}

/// The search range of the follower at the dial `hz` (Hz either side), or
/// `None` outside the two segments.
pub fn segment_range(hz: f64) -> Option<f64> {
    let mhz = hz / 1e6;
    if (145.800..=146.000).contains(&mhz) {
        Some(4_000.0)
    } else if (435.000..=438.000).contains(&mhz) {
        Some(12_000.0)
    } else {
        None
    }
}

pub struct Follower {
    fs: f64,
    range: f64,
    bin_hz: f64,
    fft: Arc<dyn Fft<f32>>,
    win: Vec<f32>,
    buf: Vec<Complex32>,
    fill: usize,
    work: Vec<Complex32>,
    scratch: Vec<Complex32>,
    /// Absolute bins (index `bin + zero`): power summed over the frames of
    /// this analysis, and how many frames covered each.
    acc: Vec<f32>,
    cnt: Vec<u8>,
    frames: u32,
    /// Index of absolute bin 0 in `acc`, `long`, `spur`.
    zero: i64,
    /// Half-width of the channel's usable part, bins.
    lim: i64,
    long: Vec<f32>,
    long_set: bool,
    spur: Vec<bool>,
    sorted: Vec<f32>,
    following: bool,
    target: f64,
    /// Rate of change of `target`, Hz/s.
    rate: f64,
    /// Analyses with the signal since it (re)appeared.
    seen: u32,
    applied: f64,
    hits: u32,
    hit_hz: f64,
    quiet_s: f64,
    /// Quiet analyses in a row.
    calm: u32,
    cancel: Vec<Canceller>,
}

impl Follower {
    /// `fs`: channel rate; `range`: search range either side of the dial, Hz.
    pub fn new(fs: f64, range: f64) -> Follower {
        let n = FFT_LEN;
        let fft = FftPlanner::<f32>::new().plan_fft_forward(n);
        let win = (0..n).map(|k| (0.5 - 0.5 * (2.0 * std::f64::consts::PI * k as f64 / n as f64).cos()) as f32).collect();
        let bin_hz = fs / n as f64;
        let lim = (USABLE * fs / bin_hz) as i64;
        // The shift stays within range + 1 kHz.
        let zero = lim + ((range + 1_000.0) / bin_hz).ceil() as i64 + 1;
        let len = 2 * zero as usize + 1;
        let scratch = vec![Complex32::new(0.0, 0.0); fft.get_inplace_scratch_len()];
        Follower {
            fs,
            range,
            bin_hz,
            fft,
            win,
            buf: vec![Complex32::new(0.0, 0.0); n],
            fill: 0,
            work: vec![Complex32::new(0.0, 0.0); n],
            scratch,
            acc: vec![0.0; len],
            cnt: vec![0; len],
            frames: 0,
            zero,
            lim,
            long: vec![0.0; len],
            long_set: false,
            spur: vec![false; len],
            sorted: Vec::with_capacity(len),
            following: false,
            target: 0.0,
            rate: 0.0,
            seen: 0,
            applied: 0.0,
            hits: 0,
            hit_hz: 0.0,
            quiet_s: 0.0,
            calm: 0,
            cancel: Vec::with_capacity(MAX_CANCEL + 1),
        }
    }

    /// The channel rate it was built for, Hz.
    pub fn channel_rate(&self) -> f64 {
        self.fs
    }

    pub fn range(&self) -> f64 {
        self.range
    }

    /// Back to 0, not following (dial, mode or rate changed).
    pub fn reset(&mut self) {
        self.following = false;
        self.target = 0.0;
        self.rate = 0.0;
        self.seen = 0;
        self.applied = 0.0;
        self.hits = 0;
        self.quiet_s = 0.0;
        self.fill = 0;
        self.frames = 0;
        self.acc.fill(0.0);
        self.cnt.fill(0);
    }

    /// The shift to apply to the channel now, Hz (0 when not following).
    pub fn shift(&self) -> f64 {
        self.applied
    }

    /// `Some(shift)` while following.
    pub fn following(&self) -> Option<f64> {
        self.following.then_some(self.applied)
    }

    /// Channel samples, taken with the shift [`Follower::shift`] applied.
    pub fn push(&mut self, x: &[Complex32]) {
        for &c in x {
            self.buf[self.fill] = c;
            self.fill += 1;
            if self.fill == FFT_LEN {
                self.fill = 0;
                self.frame();
            }
        }
        let dt = x.len() as f64 / self.fs;
        if self.following {
            let lim_hz = self.range + 1_000.0;
            self.target = (self.target + self.rate * dt).clamp(-lim_hz, lim_hz);
        }
        self.applied += (self.target - self.applied) * (dt / SMOOTH_S).min(1.0);
        if !self.following && self.target == 0.0 && self.applied.abs() < 0.5 {
            self.applied = 0.0;
        }
    }

    fn frame(&mut self) {
        for ((w, &b), &h) in self.work.iter_mut().zip(&self.buf).zip(&self.win) {
            *w = b * h;
        }
        self.fft.process_with_scratch(&mut self.work, &mut self.scratch);
        let off = (self.applied / self.bin_hz).round() as i64;
        let len = self.acc.len() as i64;
        for s in -self.lim..=self.lim {
            let i = s + off + self.zero;
            if i < 0 || i >= len {
                continue;
            }
            let k = if s < 0 { (s + FFT_LEN as i64) as usize } else { s as usize };
            self.acc[i as usize] += self.work[k].norm_sqr();
            self.cnt[i as usize] += 1;
        }
        self.frames += 1;
        if self.frames == FRAMES {
            self.frames = 0;
            self.analyse();
            self.acc.fill(0.0);
            self.cnt.fill(0);
        }
    }

    /// Mean power of absolute bin index `i` in this analysis (None when
    /// the channel did not cover it in most frames).
    fn power(&self, i: usize) -> Option<f32> {
        let c = self.cnt[i];
        (c as u32 * 2 > FRAMES).then(|| self.acc[i] / c as f32)
    }

    /// The long average and the spurs in it (see the module notes).
    fn learn(&mut self, floor: f64, dt: f64, calm: u32) {
        self.calm = calm + 1;
        if self.calm < CALM_ANALYSES {
            return;
        }
        let a = (dt / LONG_S).min(1.0) as f32;
        for i in 0..self.acc.len() {
            if let Some(p) = self.power(i) {
                let l = &mut self.long[i];
                *l = if self.long_set { *l + a * (p - *l) } else { p };
            }
        }
        self.long_set = true;
        self.spur.fill(false);
        let thr = 10.0 * floor as f32;
        let len = self.long.len();
        let mut found: Vec<(f64, f32)> = Vec::new();
        for i in 6..len.saturating_sub(6) {
            let v = self.long[i];
            if v > thr && v > 6.0 * self.long[i - 5].max(self.long[i + 5]) && v > 6.0 * self.long[i - 6].max(self.long[i + 6]) {
                self.spur[i - SPUR_BINS..=(i + SPUR_BINS).min(len - 1)].fill(true);
                if v >= self.long[i - 1] && v > self.long[i + 1] {
                    // The peak, refined between bins (log-parabola).
                    let (l, c, r) = (self.long[i - 1].max(1e-30).ln(), v.ln(), self.long[i + 1].max(1e-30).ln());
                    let den = l - 2.0 * c + r;
                    let d = if den < 0.0 { (0.5 * (l - r) / den).clamp(-0.5, 0.5) } else { 0.0 };
                    found.push(((i as i64 - self.zero) as f64 * self.bin_hz + d as f64 * self.bin_hz, v));
                }
            }
        }
        found.sort_by(|a, b| b.1.total_cmp(&a.1));
        found.truncate(MAX_CANCEL);
        // Keep the cancellers already locked on a spur still there.
        let bin = self.bin_hz;
        self.cancel.retain(|c| found.iter().any(|f| (f.0 - c.hz0).abs() <= bin));
        for (hz, power) in found {
            match self.cancel.iter_mut().find(|c| (hz - c.hz0).abs() <= bin) {
                Some(c) => c.power = power,
                None => self.cancel.push(Canceller { hz, hz0: hz, p: Complex32::new(1.0, 0.0), a: Complex32::new(0.0, 0.0), power }),
            }
        }
    }

    /// Takes the known fixed spurs out of channel samples taken with the
    /// shift `shift` (Hz); only while following, never the followed
    /// signal's own carrier.
    pub fn cancel_spurs(&mut self, ch: &mut [Complex32], shift: f64) {
        if !self.following || ch.is_empty() {
            return;
        }
        let alpha = (1.0 - (-2.0 * std::f64::consts::PI * CANCEL_HZ / self.fs).exp()) as f32;
        // Also beyond the analysed part, up to near the channel's edge.
        let edge = 0.48 * self.fs;
        let block_s = ch.len() as f64 / self.fs;
        for c in &mut self.cancel {
            let f = c.hz - shift;
            if (c.hz - self.target).abs() <= OWN_LINE_HZ + self.bin_hz || f.abs() > edge {
                continue;
            }
            let w = 2.0 * std::f64::consts::PI * f / self.fs;
            let step = Complex32::new(w.cos() as f32, w.sin() as f32);
            let a0 = c.a;
            for x in ch.iter_mut() {
                let est = *x * c.p.conj();
                c.a += (est - c.a) * alpha;
                *x -= c.a * c.p;
                c.p *= step;
            }
            c.p /= c.p.norm().max(1e-6);
            // Its frequency, from the rotation of the estimate.
            if a0.norm_sqr() > 0.0 && c.a.norm_sqr() > 0.0 {
                let rot = (c.a * a0.conj()).arg() as f64;
                c.hz = (c.hz + 0.3 * rot / (2.0 * std::f64::consts::PI * block_s)).clamp(c.hz0 - self.bin_hz, c.hz0 + self.bin_hz);
            }
        }
    }

    fn analyse(&mut self) {
        let dt = (FRAMES as usize * FFT_LEN) as f64 / self.fs;
        // Noise floor: the 25th percentile of the bins (the mean of noise
        // alone is about 1.28 times it for 8 averaged Hann frames).
        self.sorted.clear();
        for i in 0..self.acc.len() {
            if let Some(p) = self.power(i) {
                self.sorted.push(p);
            }
        }
        if self.sorted.len() < 16 {
            return;
        }
        let q = self.sorted.len() / 4;
        let floor = *self.sorted.select_nth_unstable_by(q, f32::total_cmp).1 as f64 * 1.28;
        if floor <= 0.0 {
            return;
        }
        let calm = std::mem::take(&mut self.calm);
        let own = self.following.then_some(self.target);
        let (zero, bin_hz, len) = (self.zero, self.bin_hz, self.acc.len() as i64);
        // Excess power over the noise of the absolute bin `b`.
        let excess = |me: &Self, b: i64| -> f64 {
            let i = b + zero;
            if i < 0 || i >= len {
                return 0.0;
            }
            let i = i as usize;
            if me.spur[i] && own.is_none_or(|t| (b as f64 * bin_hz - t).abs() > OWN_LINE_HZ) {
                return 0.0;
            }
            me.power(i).map_or(0.0, |p| p as f64 - floor)
        };
        let to_b = move |hz: f64| (hz / bin_hz).round() as i64;
        // Centre, RMS width and mean excess per bin in a window, Hz.
        let measure = |me: &Self, lo: f64, hi: f64| -> (f64, f64, f64) {
            let (mut s0, mut s1, mut s2, mut cnt) = (0.0, 0.0, 0.0, 0.0);
            for b in to_b(lo)..=to_b(hi) {
                let e = excess(me, b);
                let f = b as f64 * bin_hz;
                s0 += e;
                s1 += e * f;
                s2 += e * f * f;
                cnt += 1.0;
            }
            if s0 <= 0.0 || cnt == 0.0 {
                return (0.0, 0.0, 0.0);
            }
            let c = s1 / s0;
            let w = (s2 / s0 - c * c).max(0.0).sqrt();
            (c, w, s0 / cnt / floor)
        };
        if self.following {
            let (c, _, snr) = measure(self, self.target - WINDOW_HZ, self.target + WINDOW_HZ);
            if snr >= KEEP_SNR {
                self.quiet_s = 0.0;
                let lim_hz = self.range + 1_000.0;
                // The target has moved on with the rate since the last analysis.
                let e = c - self.target;
                if self.seen < FRESH_ANALYSES {
                    self.target += ALPHA_FRESH * e;
                } else {
                    self.target += ALPHA * e;
                    self.rate = (self.rate + BETA * e / dt).clamp(-MAX_RATE, MAX_RATE);
                }
                self.seen += 1;
                self.target = self.target.clamp(-lim_hz, lim_hz);
            } else {
                self.rate = 0.0;
                self.seen = 0;
                self.learn(floor, dt, calm);
                self.quiet_s += dt;
                if self.quiet_s >= HOLD_S {
                    self.following = false;
                    self.target = 0.0;
                    self.hits = 0;
                }
            }
            return;
        }
        // Not following: the strongest stretch of 2 x START_HALF_HZ in the range.
        let h = to_b(START_HALF_HZ);
        let (ba, bb) = (to_b(-self.range), to_b(self.range));
        let mut best = (f64::MIN, 0i64);
        let mut sum: f64 = (ba - h..=ba + h).map(|b| excess(self, b)).sum();
        for b in ba..=bb {
            if b > ba {
                sum += excess(self, b + h) - excess(self, b - h - 1);
            }
            if sum > best.0 {
                best = (sum, b);
            }
        }
        let snr = best.0 / (2 * h + 1) as f64 / floor;
        let centre = best.1 as f64 * bin_hz;
        if snr < START_SNR {
            self.hits = 0;
            self.learn(floor, dt, calm);
            return;
        }
        let (c, w, _) = measure(self, centre - WINDOW_HZ, centre + WINDOW_HZ);
        if w < MIN_WIDTH_HZ || c.abs() > self.range {
            self.hits = 0;
            if w < MIN_WIDTH_HZ {
                self.learn(floor, dt, calm);
            }
            return;
        }
        if self.hits > 0 && (c - self.hit_hz).abs() <= 1_500.0 {
            self.hits += 1;
        } else {
            self.hits = 1;
        }
        self.hit_hz = c;
        if self.hits >= START_HITS {
            self.following = true;
            self.target = c;
            self.rate = 0.0;
            self.seen = 1;
            self.quiet_s = 0.0;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::data::testutil::Rng;
    use std::f64::consts::PI;

    const FS: f64 = 50_000.0;

    /// `secs` of channel: FM voice-like (two tones and noise-like wobble,
    /// deviation about 3 kHz) at `off` Hz drifting `drift` Hz/s, keyed on
    /// for `on`, plus a steady carrier at `carrier` (Hz, None: none) and
    /// noise; C/N about 20 dB in 15 kHz.
    fn air(secs: f64, off: f64, drift: f64, modulated: bool, carrier: Option<f64>, on: impl Fn(f64) -> bool, seed: u64) -> Vec<Complex32> {
        let mut rng = Rng(seed);
        let sigma = (1.0 / (100.0 * 2.0 * 15e3 / FS)).sqrt();
        let (mut ph, mut pc) = (0.0f64, 0.0f64);
        (0..(secs * FS) as usize)
            .map(|i| {
                let t = i as f64 / FS;
                let a = if modulated { 0.6 * (2.0 * PI * 700.0 * t).sin() + 0.4 * (2.0 * PI * 1900.0 * t + (3.0 * t).sin()).sin() } else { 0.0 };
                ph += 2.0 * PI * (off + drift * t + 3000.0 * a) / FS;
                let mut z = if on(t) { Complex32::new(ph.cos() as f32, ph.sin() as f32) } else { Complex32::new(0.0, 0.0) };
                if let Some(c) = carrier {
                    pc += 2.0 * PI * c / FS;
                    z += Complex32::new((2.0 * pc.cos()) as f32, (2.0 * pc.sin()) as f32);
                }
                z + Complex32::new((sigma * rng.gauss()) as f32, (sigma * rng.gauss()) as f32)
            })
            .collect()
    }

    /// Runs the follower; the channel is shifted by the follower like the
    /// receiver's DDC. Returns (time, following) per 0.1 s.
    fn run(f: &mut Follower, x: &[Complex32]) -> Vec<(f64, Option<f64>)> {
        let mut out = Vec::new();
        let mut ph = 0.0f64;
        let blk = (FS / 10.0) as usize;
        let mut y = Vec::with_capacity(blk);
        for (b, chunk) in x.chunks(blk).enumerate() {
            y.clear();
            let w = -2.0 * PI * f.shift() / FS;
            for &z in chunk {
                ph = (ph + w) % (2.0 * PI);
                y.push(z * Complex32::new(ph.cos() as f32, ph.sin() as f32));
            }
            f.push(&y);
            out.push(((b + 1) as f64 / 10.0, f.following()));
        }
        out
    }

    #[test]
    fn a_steady_carrier_never_starts_it() {
        let mut f = Follower::new(FS, 12_000.0);
        let x = air(8.0, 0.0, 0.0, false, Some(8_000.0), |_| false, 3);
        assert!(run(&mut f, &x).iter().all(|r| r.1.is_none()));
        // An unmodulated signal keyed on and off neither.
        let mut f = Follower::new(FS, 12_000.0);
        let x = air(8.0, -5_000.0, 0.0, false, None, |t| t % 2.0 < 1.2, 4);
        assert!(run(&mut f, &x).iter().all(|r| r.1.is_none()));
        // Noise alone neither.
        let mut f = Follower::new(FS, 4_000.0);
        let x = air(6.0, 0.0, 0.0, false, None, |_| false, 5);
        assert!(run(&mut f, &x).iter().all(|r| r.1.is_none()));
    }

    #[test]
    fn a_modulated_signal_starts_it_and_is_followed() {
        // +9 kHz drifting down 400 Hz/s, with a fixed carrier 2.5 kHz above
        // the start (left out as a spur).
        let mut f = Follower::new(FS, 12_000.0);
        let x = air(12.0, 9_000.0, -400.0, true, Some(11_500.0), |t| t >= 2.0, 6);
        let r = run(&mut f, &x);
        let start = r.iter().find(|r| r.1.is_some()).map(|r| r.0).expect("it starts");
        assert!((2.3..=3.0).contains(&start), "started at {start}");
        for &(t, s) in r.iter().filter(|r| r.0 >= 4.0) {
            let want = 9_000.0 - 400.0 * t;
            let got = s.expect("still following");
            assert!((got - want).abs() < 400.0, "t {t}: {got:.0} against {want:.0}");
        }
    }

    #[test]
    fn gaps_hold_the_offset_and_reset_clears_it() {
        let mut f = Follower::new(FS, 12_000.0);
        let x = air(10.0, -7_000.0, 0.0, true, None, |t| t < 4.0, 7);
        let r = run(&mut f, &x);
        let last = r.last().unwrap().1.expect("held through the gap");
        assert!((last + 7_000.0).abs() < 300.0, "{last}");
        f.reset();
        assert_eq!(f.following(), None);
        assert_eq!(f.shift(), 0.0);
    }

    /// A birdie learned before the pass is taken out of the channel while
    /// following, the followed signal is not.
    #[test]
    fn spurs_are_cancelled_while_following() {
        let mut f = Follower::new(FS, 12_000.0);
        let x = air(6.0, 6_000.0, 0.0, true, Some(8_000.0), |t| t >= 2.0, 8);
        run(&mut f, &x);
        let shift = f.shift();
        assert!((shift - 6_000.0).abs() < 300.0, "{shift}");
        // The same air again (the birdie keeps its phase only roughly: the
        // canceller locks on by itself), shifted like the receiver does.
        let y: Vec<Complex32> = air(1.0, 6_000.0, 0.0, true, Some(8_000.0), |_| true, 9)
            .iter()
            .enumerate()
            .map(|(i, &z)| {
                let ph = -2.0 * PI * shift * i as f64 / FS;
                z * Complex32::new(ph.cos() as f32, ph.sin() as f32)
            })
            .collect();
        let tone = |v: &[Complex32], hz: f64| -> f64 {
            let s: Complex32 = v.iter().enumerate().map(|(i, &z)| {
                let ph = -2.0 * PI * hz * i as f64 / FS;
                z * Complex32::new(ph.cos() as f32, ph.sin() as f32)
            }).sum();
            (s.norm() / v.len() as f32) as f64
        };
        let mut z = y.clone();
        for c in z.chunks_mut(400) {
            f.cancel_spurs(c, shift);
        }
        let half = y.len() / 2;
        let before = tone(&y[half..], 8_000.0 - shift);
        let after = tone(&z[half..], 8_000.0 - shift);
        assert!(after < 0.05 * before, "birdie {before:.3} -> {after:.3}");
        // The signal's power is kept.
        let p = |v: &[Complex32]| v.iter().map(|z| z.norm_sqr() as f64).sum::<f64>() / v.len() as f64;
        let kept = p(&z[half..]) / (p(&y[half..]) - before * before);
        assert!((0.9..1.1).contains(&kept), "signal power kept {kept:.2}");
    }

    /// The end of each transmission of a drifting signal never leaves a
    /// "spur" behind (it would be cancelled on the next one).
    #[test]
    fn a_signal_never_becomes_a_spur() {
        let mut f = Follower::new(FS, 4_000.0);
        let x = air(40.0, 2_500.0, -60.0, true, None, |t| t % 8.0 < 6.0, 11);
        run(&mut f, &x);
        assert!(f.following().is_some());
        assert!(f.cancel.is_empty(), "{:?}", f.cancel.iter().map(|c| c.hz0).collect::<Vec<_>>());
    }

    #[test]
    fn segments() {
        assert_eq!(segment_range(145.825e6), Some(4_000.0));
        assert_eq!(segment_range(436.795e6), Some(12_000.0));
        assert_eq!(segment_range(145.7e6), None);
        assert_eq!(segment_range(433.5e6), None);
    }
}
