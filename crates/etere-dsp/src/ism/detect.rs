//! Burst detector: a coarse channeliser (one FFT of ~8 kHz bins per frame,
//! no overlap) with a per-bin noise floor, and a ring buffer of the raw
//! input from which each burst is cut out when it ends.
//!
//! Everything works on whole frames of `n` samples, so the bursts found do
//! not depend on how the input is split into blocks.

use num_complex::Complex32;
use rustfft::{Fft, FftPlanner};
use std::sync::Arc;

#[derive(Clone, Copy, Debug)]
pub struct DetectConfig {
    /// Input sampling rate (Hz).
    pub rate: f64,
    /// A bin is "hot" when its smoothed power exceeds the floor by this (dB).
    pub threshold_db: f32,
    /// A burst ends after this long without hot bins (s).
    pub hang_s: f64,
    /// Input kept before the first and after the last hot frame (s).
    pub margin_s: f64,
    /// Longer bursts are cut here and continue as a new burst (s).
    pub max_burst_s: f64,
    /// Bursts with fewer hot frames are dropped.
    pub min_hot_frames: u32,
    /// Input without a DC spike (a digitally mixed slice): the bins around
    /// DC are used and no DC offset is estimated or subtracted.
    pub dc_free: bool,
}

impl DetectConfig {
    pub fn new(rate: f64) -> Self {
        Self { rate, threshold_db: 8.0, hang_s: 0.012, margin_s: 0.002, max_burst_s: 1.2, min_hot_frames: 2, dc_free: false }
    }
}

/// A burst cut out of the input.
#[derive(Clone, Debug)]
pub struct RawBurst {
    /// Absolute index (from the start of the stream) of the first sample in `iq`.
    pub start: u64,
    /// Interleaved 8-bit IQ, `margin_s` of input before and after the burst.
    pub iq: Vec<i8>,
    /// Samples of `iq` before the first hot frame.
    pub lead: usize,
    /// Energy centroid, relative to the input centre (Hz).
    pub offset_hz: f64,
    /// Occupied band (bins within 10 dB of the strongest), relative to the centre (Hz).
    pub lo_hz: f64,
    pub hi_hz: f64,
    /// Strongest smoothed bin power over its floor (dB).
    pub peak_db: f32,
    pub hot_frames: u32,
    /// Cut at `max_burst_s` (continues in the next burst) or partly overwritten.
    pub truncated: bool,
    /// DC estimate of the input (counts, I and Q), to subtract.
    pub dc: (f32, f32),
}

impl RawBurst {
    pub fn samples(&self) -> usize {
        self.iq.len() / 2
    }
}

#[derive(Clone, Copy, Debug, Default)]
pub struct DetectStats {
    pub frames: u64,
    pub bursts: u64,
    /// Bursts dropped for having too few hot frames.
    pub too_short: u64,
    pub truncated: u64,
}

/// Power watch of a band for a narrow receiver that runs only when the
/// band is busy: the raw bin powers summed over `per` frames, reported as
/// the largest ratio of two adjacent bins to their floor.
struct Watch {
    lo: usize,
    hi: usize,
    per: u32,
    frames: u32,
    acc: Vec<f32>,
    log: Vec<(u64, f32)>,
}

struct Active {
    lo: usize,
    hi: usize,
    start_frame: u64,
    last_hot: u64,
    hot_frames: u32,
    peak: f32,
    energy: Vec<f32>,
}

pub struct Detector {
    cfg: DetectConfig,
    n: usize,
    fft: Arc<dyn Fft<f32>>,
    scratch: Vec<Complex32>,
    win: Vec<f32>,
    buf: Vec<Complex32>,
    fill: usize,
    dc_acc: (f32, f32),
    dc: (f32, f32),
    smooth: Vec<f32>,
    floor: Vec<f32>,
    hot: Vec<bool>,
    usable: Vec<bool>,
    frame: u64,
    total: u64,
    ring: Vec<i8>,
    cap: usize,
    active: Vec<Active>,
    hang_frames: u64,
    max_frames: u64,
    merge_bins: usize,
    margin: u64,
    thr: f32,
    /// Lower threshold inside the band of a burst in progress (hysteresis).
    thr_cont: f32,
    near: Vec<bool>,
    watch: Option<Watch>,
    pub stats: DetectStats,
}

/// Frames used to settle the noise floor before detecting.
const WARM_FRAMES: u64 = 256;
/// Bursts starting within this many frames (5 ms at 2 MS/s) of each other and at most
/// `MERGE_HZ` apart are merged.
const MERGE_START_FRAMES: u64 = 40;
const MERGE_HZ: f64 = 160e3;
/// Smoothing of the bin powers (one-pole, per frame).
const SMOOTH: f32 = 0.35;
/// The threshold inside a burst in progress is this much lower (dB).
const CONTINUE_DB: f32 = 3.0;

impl Detector {
    pub fn new(cfg: DetectConfig) -> Self {
        // ~8 kHz bins at any rate.
        let n = ((cfg.rate / 8000.0).log2().round().exp2() as usize).clamp(64, 4096);
        let mut planner = FftPlanner::new();
        let fft = planner.plan_fft_forward(n);
        let scratch = vec![Complex32::new(0.0, 0.0); fft.get_inplace_scratch_len()];
        let win = (0..n).map(|i| (0.5 - 0.5 * (2.0 * std::f64::consts::PI * i as f64 / n as f64).cos()) as f32).collect();
        // Shifted bin j: frequency (j - n/2) * rate / n. DC (+-1 bin) and the outer 6 % are not used.
        let usable = (0..n)
            .map(|j| {
                let k = j as i64 - (n / 2) as i64;
                (cfg.dc_free || k.unsigned_abs() > 1) && (k.unsigned_abs() as f64) < 0.47 * n as f64
            })
            .collect();
        let frame_s = n as f64 / cfg.rate;
        let margin = (cfg.margin_s * cfg.rate) as u64;
        let max_frames = (cfg.max_burst_s / frame_s).ceil() as u64;
        let hang_frames = (cfg.hang_s / frame_s).ceil() as u64;
        let cap = ((max_frames + hang_frames + 4) * n as u64 + 2 * margin + n as u64) as usize;
        Self {
            n,
            fft,
            scratch,
            win,
            buf: vec![Complex32::new(0.0, 0.0); n],
            fill: 0,
            dc_acc: (0.0, 0.0),
            dc: (0.0, 0.0),
            smooth: vec![0.0; n],
            floor: vec![0.0; n],
            hot: vec![false; n],
            usable,
            frame: 0,
            total: 0,
            ring: vec![0; 2 * cap],
            cap,
            active: Vec::new(),
            hang_frames,
            max_frames,
            merge_bins: (MERGE_HZ / (cfg.rate / n as f64)).round() as usize,
            margin,
            thr: 10f32.powf(cfg.threshold_db / 10.0),
            thr_cont: 10f32.powf((cfg.threshold_db - CONTINUE_DB) / 10.0),
            near: vec![false; n],
            watch: None,
            stats: DetectStats::default(),
            cfg,
        }
    }

    pub fn config(&self) -> &DetectConfig {
        &self.cfg
    }

    /// FFT size (bin width = rate / n).
    pub fn bins(&self) -> usize {
        self.n
    }

    /// Samples consumed so far.
    pub fn position(&self) -> u64 {
        self.total
    }

    /// Bursts in progress (count).
    pub fn active(&self) -> usize {
        self.active.len()
    }

    /// Active bursts as (lo, hi) offsets from the centre (Hz) and peak over floor (dB).
    pub fn active_bands(&self) -> impl Iterator<Item = (f64, f64, f32)> + '_ {
        let bw = self.cfg.rate / self.n as f64;
        let h = (self.n / 2) as f64;
        self.active.iter().map(move |a| ((a.lo as f64 - h) * bw, (a.hi as f64 - h) * bw, 10.0 * a.peak.max(1e-9).log10()))
    }

    /// Watches the band `lo_hz..hi_hz` (offsets from the centre): every
    /// `per` frames, the end of the period (absolute sample) and the largest
    /// mean power of two adjacent bins over their floor (infinite while the
    /// floor settles), for [`Detector::take_watch`].
    pub fn set_watch(&mut self, lo_hz: f64, hi_hz: f64, per: u32) {
        let bw = self.cfg.rate / self.n as f64;
        let h = (self.n / 2) as f64;
        let lo = ((lo_hz / bw + h).floor().max(0.0) as usize).min(self.n - 2);
        let hi = ((hi_hz / bw + h).ceil().max(0.0) as usize).clamp(lo + 1, self.n - 1);
        self.watch = Some(Watch { lo, hi, per: per.max(1), frames: 0, acc: vec![0.0; hi + 1 - lo], log: Vec::new() });
    }

    /// Samples per watch period (0: no watch).
    pub fn watch_samples(&self) -> usize {
        self.watch.as_ref().map_or(0, |w| w.per as usize * self.n)
    }

    /// The watch reports since the last call.
    pub fn take_watch(&mut self, out: &mut Vec<(u64, f32)>) {
        if let Some(w) = self.watch.as_mut() {
            out.append(&mut w.log);
        }
    }

    /// Median noise floor of the usable bins (power per bin, full scale = 1 per sample).
    pub fn noise_floor(&self) -> f32 {
        let mut v: Vec<f32> = self.floor.iter().zip(&self.usable).filter(|(_, &u)| u).map(|(&f, _)| f).collect();
        if v.is_empty() {
            return 0.0;
        }
        let m = v.len() / 2;
        *v.select_nth_unstable_by(m, |a, b| a.total_cmp(b)).1
    }

    pub fn process(&mut self, iq: &[i8], out: &mut Vec<RawBurst>) {
        let iq = &iq[..iq.len() & !1];
        // Ring buffer: positions modulo cap, stored twice-wide is not needed; copy with wrap.
        let mut pos = 0;
        while pos < iq.len() {
            let w = (self.total % self.cap as u64) as usize;
            let room = (self.cap - w).min((iq.len() - pos) / 2);
            let room = room.min(self.n - self.fill);
            let chunk = &iq[pos..pos + 2 * room];
            self.ring[2 * w..2 * (w + room)].copy_from_slice(chunk);
            for (i, s) in chunk.as_chunks::<2>().0.iter().enumerate() {
                let (a, b) = (s[0] as f32, s[1] as f32);
                self.dc_acc.0 += a;
                self.dc_acc.1 += b;
                let k = self.fill + i;
                let g = self.win[k] * (1.0 / 128.0);
                self.buf[k] = Complex32::new(a * g, b * g);
            }
            self.fill += room;
            self.total += room as u64;
            pos += 2 * room;
            if self.fill == self.n {
                self.fill = 0;
                self.frame_done(out);
            }
        }
    }

    /// Closes the bursts in progress (end of stream).
    pub fn flush(&mut self, out: &mut Vec<RawBurst>) {
        let act = std::mem::take(&mut self.active);
        for a in act {
            self.close(a, false, out);
        }
    }

    fn frame_done(&mut self, out: &mut Vec<RawBurst>) {
        let n = self.n;
        let inv = 1.0 / n as f32;
        let d = (self.dc_acc.0 * inv, self.dc_acc.1 * inv);
        self.dc_acc = (0.0, 0.0);
        if self.cfg.dc_free {
            self.dc = (0.0, 0.0);
        } else if self.frame == 0 {
            self.dc = d;
        } else {
            self.dc.0 += 0.02 * (d.0 - self.dc.0);
            self.dc.1 += 0.02 * (d.1 - self.dc.1);
        }
        self.fft.process_with_scratch(&mut self.buf, &mut self.scratch);
        let warm = self.frame < WARM_FRAMES;
        let first = self.frame == 0;
        let half = n / 2;
        let norm = 1.0 / (n as f32 * 0.375 * n as f32); // Hann: power per sample
        // Bins of the bursts in progress keep them alive at a lower threshold.
        self.near.iter_mut().for_each(|x| *x = false);
        for a in &self.active {
            for x in &mut self.near[a.lo..=a.hi] {
                *x = true;
            }
        }
        for j in 0..n {
            let k = (j + half) % n;
            let p = self.buf[k].norm_sqr() * norm;
            let s = &mut self.smooth[j];
            if first {
                *s = p;
            } else {
                *s += SMOOTH * (p - *s);
            }
            let s = *s;
            let f = &mut self.floor[j];
            if first {
                *f = s;
            } else if warm {
                *f += 0.05 * (s - *f);
            } else if s < 3.0 * *f {
                // Not under a burst in progress: its gaps and edges would lift the floor.
                if !self.near[j] {
                    *f += 0.01 * (s - *f);
                }
            } else {
                *f *= 1.0001;
            }
            self.hot[j] = !warm && self.usable[j] && s > self.thr * self.floor[j];
        }
        if let Some(w) = self.watch.as_mut() {
            for (a, j) in w.acc.iter_mut().zip(w.lo..=w.hi) {
                *a += self.buf[(j + half) % n].norm_sqr() * norm;
            }
            w.frames += 1;
            if w.frames == w.per {
                let mut best = 0.0f32;
                for i in 0..w.acc.len() - 1 {
                    let f = (self.floor[w.lo + i] + self.floor[w.lo + i + 1]) * w.per as f32;
                    best = best.max((w.acc[i] + w.acc[i + 1]) / f.max(1e-30));
                }
                w.log.push((self.total, if warm { f32::INFINITY } else { best }));
                w.acc.iter_mut().for_each(|a| *a = 0.0);
                w.frames = 0;
            }
        }
        self.stats.frames += 1;
        let fr = self.frame;
        self.frame += 1;
        if warm {
            return;
        }
        // Group hot bins (gaps of up to 2 bins) and attach them to bursts.
        let mut j = 0;
        while j < n {
            if !self.hot[j] {
                j += 1;
                continue;
            }
            let lo = j;
            let mut hi = j;
            let mut k = j + 1;
            while k < n && k <= hi + 3 {
                if self.hot[k] {
                    hi = k;
                }
                k += 1;
            }
            j = hi + 1;
            let idx = self.active.iter().position(|a| lo <= a.hi + 3 && a.lo <= hi + 3);
            let idx = match idx {
                Some(i) => i,
                None => {
                    self.active.push(Active { lo, hi, start_frame: fr, last_hot: fr, hot_frames: 0, peak: 0.0, energy: vec![0.0; n] });
                    self.active.len() - 1
                }
            };
            let a = &mut self.active[idx];
            a.lo = a.lo.min(lo);
            a.hi = a.hi.max(hi);
            a.last_hot = fr;
            a.hot_frames += 1;
            for b in lo..=hi {
                let e = (self.smooth[b] - self.floor[b]).max(0.0);
                a.energy[b] += e;
                a.peak = a.peak.max(self.smooth[b] / self.floor[b].max(1e-20));
            }
        }
        // A burst in progress without hot bins in this frame stays alive while
        // the mean power over its band exceeds a lower threshold, closer to the
        // floor the wider the band (the mean of B bins fluctuates 1/sqrt(B) as much).
        for a in &mut self.active {
            if a.last_hot == fr {
                continue;
            }
            let b = (a.hi + 1 - a.lo) as f32;
            let ms: f32 = self.smooth[a.lo..=a.hi].iter().sum();
            let mf: f32 = self.floor[a.lo..=a.hi].iter().sum();
            if ms > (1.0 + (self.thr_cont - 1.0) / b.sqrt()) * mf {
                a.last_hot = fr;
            }
        }
        // Two bursts that start together close in frequency are one (the two tones of a wide FSK).
        let mut i = 0;
        while i < self.active.len() {
            let mut k = i + 1;
            while k < self.active.len() {
                let (a, b) = (&self.active[i], &self.active[k]);
                let gap = if a.lo > b.hi { a.lo - b.hi } else { b.lo.saturating_sub(a.hi) };
                if gap <= self.merge_bins && a.start_frame.abs_diff(b.start_frame) <= MERGE_START_FRAMES {
                    let b = self.active.swap_remove(k);
                    let a = &mut self.active[i];
                    a.lo = a.lo.min(b.lo);
                    a.hi = a.hi.max(b.hi);
                    a.start_frame = a.start_frame.min(b.start_frame);
                    a.last_hot = a.last_hot.max(b.last_hot);
                    a.hot_frames = a.hot_frames.max(b.hot_frames);
                    a.peak = a.peak.max(b.peak);
                    for (x, y) in a.energy.iter_mut().zip(&b.energy) {
                        *x += y;
                    }
                } else {
                    k += 1;
                }
            }
            i += 1;
        }
        let mut i = 0;
        while i < self.active.len() {
            let a = &self.active[i];
            let ended = fr > a.last_hot + self.hang_frames;
            let long = fr + 1 - a.start_frame >= self.max_frames;
            if ended || long {
                let a = self.active.swap_remove(i);
                let (lo, hi) = (a.lo, a.hi);
                self.close(a, long && !ended, out);
                if long && !ended {
                    // Continue as a new burst from the next frame (an empty
                    // continuation is dropped by the hot-frame count).
                    self.active.push(Active { lo, hi, start_frame: fr + 1, last_hot: fr, hot_frames: 0, peak: 0.0, energy: vec![0.0; n] });
                }
            } else {
                i += 1;
            }
        }
    }

    fn close(&mut self, a: Active, truncated: bool, out: &mut Vec<RawBurst>) {
        if a.hot_frames < self.cfg.min_hot_frames {
            self.stats.too_short += 1;
            return;
        }
        let n = self.n as u64;
        let bin = self.cfg.rate / self.n as f64;
        let half = (self.n / 2) as f64;
        let emax = a.energy.iter().cloned().fold(0.0f32, f32::max);
        let (mut lo, mut hi) = (usize::MAX, 0usize);
        let (mut sw, mut sf) = (0.0f64, 0.0f64);
        for (j, &e) in a.energy.iter().enumerate() {
            if e > 0.0 && e >= 0.1 * emax {
                lo = lo.min(j);
                hi = hi.max(j);
                sw += e as f64;
                sf += e as f64 * (j as f64 - half);
            }
        }
        if lo > hi {
            self.stats.too_short += 1;
            return;
        }
        let first = (a.start_frame * n).saturating_sub(self.margin);
        let end = ((a.last_hot + 1) * n + self.margin).min(self.total);
        let oldest = self.total.saturating_sub(self.cap as u64);
        let start = first.max(oldest);
        let len = (end - start) as usize;
        let mut iq = vec![0i8; 2 * len];
        let mut done = 0;
        while done < len {
            let w = ((start + done as u64) % self.cap as u64) as usize;
            let m = (self.cap - w).min(len - done);
            iq[2 * done..2 * (done + m)].copy_from_slice(&self.ring[2 * w..2 * (w + m)]);
            done += m;
        }
        self.stats.bursts += 1;
        let truncated = truncated || start > first;
        if truncated {
            self.stats.truncated += 1;
        }
        out.push(RawBurst {
            start,
            iq,
            lead: (a.start_frame * n).saturating_sub(start) as usize,
            offset_hz: sf / sw * bin,
            lo_hz: (lo as f64 - half - 0.5) * bin,
            hi_hz: (hi as f64 - half + 0.5) * bin,
            peak_db: 10.0 * a.peak.max(1e-9).log10(),
            hot_frames: a.hot_frames,
            truncated,
            dc: self.dc,
        });
    }
}
