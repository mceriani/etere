//! Mode S demodulator: band selection, magnitude, preamble detection and
//! pulse-position bits by a two-state sequence detector.
//!
//! Front end ([`FrontEnd::Fir`], the default). At 2 and 4 MS/s the
//! magnitude is taken at the input rate (at 4 MS/s after averaging two
//! complex samples: the matched filter of the 0.5 µs pulse). Above 4 MS/s a
//! Hamming windowed-sinc low-pass (cut-off 2 MHz, about 1.3 MHz flat, 50 dB
//! down from 2.7 MHz) is computed in integers (16-bit taps on the board's
//! bytes) only at the output instants, decimating by an integer to 4-5 MS/s,
//! followed by the 2-sample average. A shift by the announced offset (in
//! floating point) comes first when the offset is more than 100 kHz.
//! [`FrontEnd::Boxcar`] (sum of the complex samples over 0.5 µs at the
//! decimated instants, additions only) was tried as a cheaper matched filter
//! and is kept for comparison only: on real captures it loses frames (12.5
//! MS/s: 129 against 187) and 15-20 points at 12 dB on the synthetic test.
//! The HackRF DC offset is removed (block means, smoothed). The input is
//! cut into segments of [`SEGMENT`] samples at fixed positions of the
//! stream (a partial segment waits for the next call, or [`Demod::flush`]):
//! the DC and noise estimates, updated once per segment, do not depend on
//! how the caller cuts its blocks.
//!
//! Bits. Each magnitude sample is modelled as the average of the ideal pulse
//! envelope over the window it sums; a frame start `t0` is a
//! fractional sample time. The preamble (pulses at 0, 1.0, 3.5, 4.5 µs) gives
//! the start and the pulse and quiet levels; the 1 Mbit/s pulse-position bits
//! are then chosen by a Viterbi search over the bit sequence (state = previous
//! bit), which accounts for the samples that straddle two half-bits. This is
//! what makes 2 MS/s work at any arrival phase and lets any rate (also
//! non-integer samples per bit) use the same code.

use super::frame::{frame_bits, RawFrame};
use super::modeac::{self, AcGate, AcReply};
use std::collections::VecDeque;

/// Counters of the demodulator.
#[derive(Clone, Copy, Debug, Default)]
pub struct DemodStats {
    /// Candidates that reached the least-squares preamble fit.
    pub fitted: u64,
    /// Preambles that passed the gate (each tried as a frame).
    pub preambles: u64,
    /// Frame attempts whose format is not one of those received here.
    pub unknown_df: u64,
    /// Attempts dropped because the bits explain the samples poorly.
    pub poor_fit: u64,
    /// 112-bit / 56-bit attempts rejected by the parity check.
    pub long_failed: u64,
    pub short_failed: u64,
    /// Input samples processed.
    pub samples: u64,
}

/// What the demodulator hands to the frame check.
#[derive(Clone, Copy, Debug)]
pub struct Candidate {
    pub frame: RawFrame,
    /// Seconds from the start of the stream (start of the preamble).
    pub time: f64,
    /// Peak pulse power over the noise power in the processing band (dB).
    pub level_db: f32,
}

const PULSES: [f64; 4] = [0.0, 1.0, 3.5, 4.5];
const QUIET: [(f64, f64); 3] = [(0.5, 1.0), (1.5, 3.5), (5.0, 8.0)];
/// Thresholds deciding which preambles are tried as frames.
#[derive(Clone, Copy, Debug)]
pub struct Gate {
    /// Mean of the four pulse-centre samples over the noise mean.
    pub pre: f32,
    /// Mean of the four pulse-centre samples over the mean of eight samples
    /// in the quiet stretches (2.0-3.0 and 5.5-7.5 µs); 0 = no test.
    pub quiet: f32,
    /// Every pulse-centre sample above every one of those quiet samples.
    pub strict: bool,
    /// Fitted pulse level over the noise mean.
    pub snr: f64,
    /// Correlation of the samples with the preamble template.
    pub corr: f64,
    /// Lower correlation accepted when the fitted pulse level is at least
    /// `strong` x the noise mean (a strong preamble over a weaker frame).
    pub corr_strong: f64,
    pub strong: f64,
    /// Share of the sample variance of the data explained by the decided
    /// bits (1 - residual / total); below this the attempt is dropped
    /// before the parity check.
    pub fit: f64,
}

impl Default for Gate {
    fn default() -> Self {
        Self { pre: 1.6, quiet: 1.8, strict: false, snr: 1.7, corr: 0.6, corr_strong: 0.4, strong: 3.5, fit: 0.45 }
    }
}
const VALID_DF: [u8; 9] = [0, 4, 5, 11, 16, 17, 18, 20, 21];

/// Band selection before the magnitude.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FrontEnd {
    /// Sum of the complex samples over 0.5 µs, decimated (matched filter).
    Boxcar,
    /// Windowed-sinc low-pass (2 MHz), decimated, then a 2-sample average.
    Fir,
}

/// Time spent in the three stages (only with [`Demod::profile`] set).
#[derive(Clone, Copy, Debug, Default)]
pub struct Profile {
    pub front_end: std::time::Duration,
    pub preamble: std::time::Duration,
    pub bits: std::time::Duration,
}

/// Preamble template for one start phase (multiple of 1/8 sample).
struct Template {
    /// First sample, relative to the integer part of the start.
    lo: isize,
    x: Vec<f32>,
    sx: f64,
    vx: f64,
}

fn templates(sp: f64, w: f64) -> Vec<Template> {
    (0..8)
        .map(|p| {
            let t0 = p as f64 / 8.0;
            let lo = (t0 - 0.5 * sp).floor() as isize;
            let hi = (t0 + 8.0 * sp + w - 1.0).ceil() as isize;
            let x: Vec<f32> = (lo..=hi)
                .map(|n| {
                    let (l, r) = (n as f64 + 0.5 - w, n as f64 + 0.5);
                    (PULSES.iter().map(|&s| (r.min(t0 + (s + 0.5) * sp) - l.max(t0 + s * sp)).max(0.0)).sum::<f64>() / w) as f32
                })
                .collect();
            let k = x.len() as f64;
            let sx: f64 = x.iter().map(|&v| v as f64).sum();
            let sxx: f64 = x.iter().map(|&v| (v as f64) * (v as f64)).sum();
            Template { lo, x, sx, vx: sxx - sx * sx / k }
        })
        .collect()
}

pub struct Demod {
    out_rate: f64,
    /// Samples per microsecond at the output rate.
    sp: f64,
    decim: usize,
    front: FrontEnd,
    /// Boxcar length in input samples.
    w_in: usize,
    taps: Vec<f32>,
    taps16: Vec<i16>,
    taps16_sum: i32,
    ci: Vec<i16>,
    cq: Vec<i16>,
    delay_s: f64,
    /// Interleaved input not yet consumed (boxcar without frequency shift).
    raw: Vec<i8>,
    /// Mixer step (cos, sin of -2 pi f / fs) and phasor; None = no shift.
    mix: Option<(f64, f64)>,
    ph: (f64, f64),
    dc: [f32; 2],
    dc_ready: bool,
    /// Input of the segment being collected (when the caller's blocks are
    /// not whole segments).
    pending_iq: Vec<i8>,
    pending_c: Vec<num_complex::Complex32>,
    bi: Vec<f32>,
    bq: Vec<f32>,
    next: usize,
    mag: Vec<f32>,
    /// Absolute output-sample index of `mag[0]`.
    base: u64,
    scan: usize,
    noise_mean: f32,
    noise_pow: f32,
    noise_ready: bool,
    pre_off: [usize; 4],
    quiet_off: [usize; 8],
    /// Length of the window behind each magnitude sample, in output
    /// samples: sample n stands for the time [n + 0.5 - win, n + 0.5).
    win: f64,
    templates: Vec<Template>,
    prev: [f32; 2],
    need: usize,
    margin: usize,
    back: [[u8; 2]; 112],
    pub gate: Gate,
    pub stats: DemodStats,
    /// Measure the time of each stage into `prof`.
    pub profile: bool,
    pub prof: Profile,
    /// Mode A/C replies (from 8 MS/s up; None below).
    ac: Option<AcScan>,
    /// Clean Mode A/C replies found, for the caller to take.
    pub ac_out: Vec<AcReply>,
}

/// The Mode A/C detector's state on the magnitude.
struct AcScan {
    /// Next sample of `mag` to look at.
    pos: usize,
    gate: AcGate,
    /// Spans of the Mode S frames found (absolute output samples).
    busy: VecDeque<(f64, f64)>,
    /// Candidates rejected, per reason ([`modeac::REJECTS`]), and those
    /// touching a Mode S frame.
    rejects: [u64; 9],
}

/// Lowest input rate at which Mode A/C replies are looked for (S/s).
pub const AC_MIN_RATE: f64 = 8.0e6;

fn design_lowpass(in_rate: f64) -> Vec<f32> {
    let n = ((3.3 * in_rate / 1.4e6).ceil() as usize) | 1;
    let fc = 2.0e6 / in_rate;
    let mid = (n - 1) as f64 / 2.0;
    let mut t: Vec<f32> = (0..n)
        .map(|k| {
            let x = k as f64 - mid;
            let s = if x == 0.0 { 2.0 * fc } else { (2.0 * std::f64::consts::PI * fc * x).sin() / (std::f64::consts::PI * x) };
            let w = 0.54 - 0.46 * (2.0 * std::f64::consts::PI * k as f64 / (n - 1) as f64).cos();
            (s * w) as f32
        })
        .collect();
    let g: f32 = t.iter().sum();
    t.iter_mut().for_each(|v| *v /= g);
    while !t.len().is_multiple_of(8) {
        t.push(0.0);
    }
    t
}

#[inline]
fn dot_i16(a: &[i16], b: &[i16]) -> i32 {
    let n = a.len().min(b.len());
    let (a, b) = (&a[..n], &b[..n]);
    let mut acc = [0i32; 8];
    for (x, y) in a.as_chunks::<8>().0.iter().zip(b.as_chunks::<8>().0) {
        for k in 0..8 {
            acc[k] += x[k] as i32 * y[k] as i32;
        }
    }
    acc.iter().sum()
}

#[inline]
fn dot(a: &[f32], b: &[f32]) -> f32 {
    let n = a.len().min(b.len());
    let (a, b) = (&a[..n], &b[..n]);
    let mut acc = [0f32; 8];
    for (x, y) in a.as_chunks::<8>().0.iter().zip(b.as_chunks::<8>().0) {
        for k in 0..8 {
            acc[k] += x[k] * y[k];
        }
    }
    acc.iter().sum()
}

/// Segment length, input samples (the board's block at 8-20 MS/s).
pub const SEGMENT: usize = 1 << 17;

impl Demod {
    /// `rate`: input sampling rate (Hz); `offset_hz`: where the 1090 MHz
    /// signal is relative to the centre of the input.
    pub fn new(rate: f64, offset_hz: f64) -> Self {
        Self::with_front_end(rate, offset_hz, FrontEnd::Fir)
    }

    pub fn with_front_end(rate: f64, offset_hz: f64, front: FrontEnd) -> Self {
        let decim = ((rate / 4.0e6 + 1e-9).floor() as usize).max(1);
        let w_in = ((0.5 * rate / 1e6).round() as usize).max(1);
        let fir = front == FrontEnd::Fir && decim > 1;
        let taps = if fir { design_lowpass(rate) } else { Vec::new() };
        let taps16: Vec<i16> = taps.iter().map(|&t| (t * 16384.0).round() as i16).collect();
        let taps16_sum = taps16.iter().map(|&t| t as i32).sum();
        let out_rate = rate / decim as f64;
        let sp = out_rate / 1e6;
        let (win, delay_s) = if fir {
            let real_taps = ((3.3 * rate / 1.4e6).ceil() as usize) | 1;
            (2.0, (real_taps - 1) as f64 / 2.0 / rate)
        } else {
            // Window of output n ends after input sample w_in - 1 + n * decim.
            (w_in as f64 / decim as f64, (w_in as f64 - 0.5 - 0.5 * decim as f64) / rate)
        };
        let mix = (decim > 1 && offset_hz.abs() > 100e3).then(|| {
            let w = -2.0 * std::f64::consts::PI * offset_hz / rate;
            (w.cos(), w.sin())
        });
        let pre_off = PULSES.map(|s| ((s + 0.25) * sp + (win - 1.0) * 0.5).round() as usize);
        let quiet_off = [2.0, 2.5, 3.0, 5.5, 6.0, 6.5, 7.0, 7.5].map(|s: f64| (s * sp + (win - 1.0) * 0.5).round() as usize);
        let need = ((8.0 + 112.0 + 1.5) * sp).ceil() as usize + 6;
        let margin = (1.5 * sp).ceil() as usize + 3;
        Self {
            out_rate,
            sp,
            decim,
            front: if fir { FrontEnd::Fir } else { FrontEnd::Boxcar },
            w_in,
            taps,
            taps16,
            taps16_sum,
            ci: Vec::new(),
            cq: Vec::new(),
            delay_s,
            raw: Vec::new(),
            mix,
            ph: (1.0, 0.0),
            dc: [0.0; 2],
            dc_ready: false,
            pending_iq: Vec::new(),
            pending_c: Vec::new(),
            bi: Vec::new(),
            bq: Vec::new(),
            next: if fir { 0 } else { w_in - 1 },
            mag: Vec::new(),
            base: 0,
            scan: margin,
            noise_mean: 0.0,
            noise_pow: 0.0,
            noise_ready: false,
            pre_off,
            quiet_off,
            win,
            templates: templates(sp, win),
            prev: [0.0; 2],
            need,
            margin,
            back: [[0; 2]; 112],
            gate: Gate::default(),
            stats: DemodStats::default(),
            profile: false,
            prof: Profile::default(),
            ac: (rate >= AC_MIN_RATE - 1.0).then(|| AcScan { pos: 0, gate: AcGate::default(), busy: VecDeque::new(), rejects: [0; 9] }),
            ac_out: Vec::new(),
        }
    }

    /// Whether Mode A/C replies are looked for (input rate of 8 MS/s or more).
    pub fn mode_ac(&self) -> bool {
        self.ac.is_some()
    }

    /// Thresholds of the Mode A/C detector (None below 8 MS/s).
    pub fn ac_gate_mut(&mut self) -> Option<&mut AcGate> {
        self.ac.as_mut().map(|a| &mut a.gate)
    }

    /// Mode A/C candidates rejected per reason ([`modeac::REJECTS`], then
    /// "touching a Mode S frame").
    pub fn ac_rejects(&self) -> [u64; 9] {
        self.ac.as_ref().map_or([0; 9], |a| a.rejects)
    }

    /// Stream seconds up to which the Mode A/C detector has looked.
    pub fn ac_time(&self) -> f64 {
        match &self.ac {
            Some(a) => (self.base as f64 + a.pos as f64) / self.out_rate + self.delay_s,
            None => 0.0,
        }
    }

    pub fn output_rate(&self) -> f64 {
        self.out_rate
    }

    /// Mean noise power in the processing band (full scale = 1).
    pub fn noise_power(&self) -> f32 {
        self.noise_pow
    }

    fn update_dc(&mut self, mean: [f32; 2]) {
        if self.dc_ready {
            self.dc[0] += 0.2 * (mean[0] - self.dc[0]);
            self.dc[1] += 0.2 * (mean[1] - self.dc[1]);
        } else {
            self.dc = mean;
            self.dc_ready = true;
        }
    }

    /// Interleaved signed 8-bit IQ, as delivered by the board. Whole
    /// segments are processed at once, the rest waits.
    pub fn process_iq(&mut self, iq: &[i8], accept: &mut dyn FnMut(&Candidate) -> bool) {
        let mut iq = &iq[..iq.len() & !1];
        if !self.pending_iq.is_empty() {
            let take = (2 * SEGMENT - self.pending_iq.len()).min(iq.len());
            self.pending_iq.extend_from_slice(&iq[..take]);
            iq = &iq[take..];
            if self.pending_iq.len() < 2 * SEGMENT {
                return;
            }
            let seg = std::mem::take(&mut self.pending_iq);
            self.segment_iq(&seg, accept);
            self.pending_iq = seg;
            self.pending_iq.clear();
        }
        while iq.len() >= 2 * SEGMENT {
            self.segment_iq(&iq[..2 * SEGMENT], accept);
            iq = &iq[2 * SEGMENT..];
        }
        self.pending_iq.extend_from_slice(iq);
    }

    /// Complex baseband (full scale = 1), by segments as [`Self::process_iq`].
    pub fn process(&mut self, x: &[num_complex::Complex32], accept: &mut dyn FnMut(&Candidate) -> bool) {
        let mut x = x;
        if !self.pending_c.is_empty() {
            let take = (SEGMENT - self.pending_c.len()).min(x.len());
            self.pending_c.extend_from_slice(&x[..take]);
            x = &x[take..];
            if self.pending_c.len() < SEGMENT {
                return;
            }
            let seg = std::mem::take(&mut self.pending_c);
            self.segment_c(&seg, accept);
            self.pending_c = seg;
            self.pending_c.clear();
        }
        while x.len() >= SEGMENT {
            self.segment_c(&x[..SEGMENT], accept);
            x = &x[SEGMENT..];
        }
        self.pending_c.extend_from_slice(x);
    }

    /// End of the input: the partial segment is processed as it is.
    pub fn flush(&mut self, accept: &mut dyn FnMut(&Candidate) -> bool) {
        if !self.pending_iq.is_empty() {
            let seg = std::mem::take(&mut self.pending_iq);
            self.segment_iq(&seg, accept);
        }
        if !self.pending_c.is_empty() {
            let seg = std::mem::take(&mut self.pending_c);
            self.segment_c(&seg, accept);
        }
    }

    fn segment_iq(&mut self, iq: &[i8], accept: &mut dyn FnMut(&Candidate) -> bool) {
        let n = iq.len() / 2;
        if n == 0 {
            return;
        }
        self.stats.samples += n as u64;
        let t = self.profile.then(std::time::Instant::now);
        let (mut si, mut sq) = (0i64, 0i64);
        for p in iq.as_chunks::<2>().0 {
            si += p[0] as i64;
            sq += p[1] as i64;
        }
        self.update_dc([si as f32 / n as f32 / 128.0, sq as f32 / n as f32 / 128.0]);
        let start = self.mag.len();
        if self.front == FrontEnd::Boxcar && self.mix.is_none() {
            self.boxcar_i8(iq);
        } else if self.front == FrontEnd::Fir && self.mix.is_none() {
            self.fir_i8(iq);
        } else {
            let [di, dq] = self.dc;
            let k = 1.0 / 128.0;
            self.bi.extend(iq.as_chunks::<2>().0.iter().map(|p| p[0] as f32 * k - di));
            self.bq.extend(iq.as_chunks::<2>().0.iter().map(|p| p[1] as f32 * k - dq));
            self.float_front(n);
        }
        if let Some(t) = t {
            self.prof.front_end += t.elapsed();
        }
        self.after_append(start, accept);
    }

    fn segment_c(&mut self, x: &[num_complex::Complex32], accept: &mut dyn FnMut(&Candidate) -> bool) {
        let n = x.len();
        if n == 0 {
            return;
        }
        self.stats.samples += n as u64;
        let s = x.iter().fold(num_complex::Complex32::new(0.0, 0.0), |a, &b| a + b) / n as f32;
        self.update_dc([s.re, s.im]);
        let [di, dq] = self.dc;
        let t = self.profile.then(std::time::Instant::now);
        let start = self.mag.len();
        self.bi.extend(x.iter().map(|c| c.re - di));
        self.bq.extend(x.iter().map(|c| c.im - dq));
        self.float_front(n);
        if let Some(t) = t {
            self.prof.front_end += t.elapsed();
        }
        self.after_append(start, accept);
    }

    /// FIR on the board's bytes in integers (16-bit taps, 32-bit sums),
    /// computed at every `decim`-th sample, then the 2-sample average.
    fn fir_i8(&mut self, iq: &[i8]) {
        let n = iq.len() / 2;
        let off = self.ci.len();
        self.ci.resize(off + n, 0);
        self.cq.resize(off + n, 0);
        for ((p, a), b) in iq.as_chunks::<2>().0.iter().zip(&mut self.ci[off..]).zip(&mut self.cq[off..]) {
            *a = p[0] as i16;
            *b = p[1] as i16;
        }
        let nt = self.taps16.len();
        let scale = 1.0 / (128.0 * self.taps16_sum as f32);
        let [di, dq] = self.dc;
        let mut e = self.next;
        while e + nt <= self.ci.len() {
            let i = dot_i16(&self.taps16, &self.ci[e..e + nt]) as f32 * scale - di;
            let q = dot_i16(&self.taps16, &self.cq[e..e + nt]) as f32 * scale - dq;
            let (a, b) = (i + self.prev[0], q + self.prev[1]);
            self.prev = [i, q];
            self.mag.push(0.5 * (a * a + b * b).sqrt());
            e += self.decim;
        }
        self.ci.drain(..e);
        self.cq.drain(..e);
        self.next = 0;
    }

    /// Boxcar on the board's bytes: integer sums over `w_in` samples at
    /// every `decim`-th sample.
    fn boxcar_i8(&mut self, iq: &[i8]) {
        self.raw.extend_from_slice(&iq[..iq.len() & !1]);
        let (w, d) = (self.w_in, self.decim);
        let ns = self.raw.len() / 2;
        let scale = 1.0 / (128.0 * w as f32);
        let [di, dq] = self.dc;
        let mut e = self.next;
        while e < ns {
            let (mut a, mut b) = (0i32, 0i32);
            for p in self.raw[2 * (e + 1 - w)..2 * (e + 1)].as_chunks::<2>().0 {
                a += p[0] as i32;
                b += p[1] as i32;
            }
            let (i, q) = (a as f32 * scale - di, b as f32 * scale - dq);
            self.mag.push((i * i + q * q).sqrt());
            e += d;
        }
        let drop = (e + 1 - w).min(ns);
        self.raw.drain(..2 * drop);
        self.next = e - drop;
    }

    /// Mixes the last `n` input samples (if needed), then filters and
    /// decimates everything available into `mag`.
    fn float_front(&mut self, n: usize) {
        if let Some((c, s)) = self.mix {
            let len = self.bi.len();
            let (mut pr, mut pi) = self.ph;
            for k in len - n..len {
                let (i, q) = (self.bi[k] as f64, self.bq[k] as f64);
                self.bi[k] = (i * pr - q * pi) as f32;
                self.bq[k] = (i * pi + q * pr) as f32;
                let nr = pr * c - pi * s;
                pi = pr * s + pi * c;
                pr = nr;
            }
            let g = 1.0 / (pr * pr + pi * pi).sqrt();
            self.ph = (pr * g, pi * g);
        }
        if self.front == FrontEnd::Boxcar {
            let (w, d) = (self.w_in, self.decim);
            let ns = self.bi.len();
            let k = 1.0 / w as f32;
            let mut e = self.next;
            while e < ns {
                let i: f32 = self.bi[e + 1 - w..=e].iter().sum();
                let q: f32 = self.bq[e + 1 - w..=e].iter().sum();
                let (i, q) = (i * k, q * k);
                self.mag.push((i * i + q * q).sqrt());
                e += d;
            }
            let drop = (e + 1 - w).min(ns);
            self.bi.drain(..drop);
            self.bq.drain(..drop);
            self.next = e - drop;
            return;
        }
        let nt = self.taps.len();
        while self.next + nt <= self.bi.len() {
            let i = dot(&self.taps, &self.bi[self.next..self.next + nt]);
            let q = dot(&self.taps, &self.bq[self.next..self.next + nt]);
            let (a, b) = (i + self.prev[0], q + self.prev[1]);
            self.prev = [i, q];
            self.mag.push(0.5 * (a * a + b * b).sqrt());
            self.next += self.decim;
        }
        let used = self.next;
        self.bi.drain(..used);
        self.bq.drain(..used);
        self.next = 0;
    }

    fn after_append(&mut self, start: usize, accept: &mut dyn FnMut(&Candidate) -> bool) {
        // Noise: mean and power of the new samples, ignoring those well above
        // the current floor (frames), smoothed over about 20 ms.
        let new = &self.mag[start..];
        let lim = if self.noise_ready { 3.0 * self.noise_mean } else { f32::MAX };
        let (mut s, mut s2, mut c) = (0.0f64, 0.0f64, 0usize);
        for &m in new {
            if m < lim {
                s += m as f64;
                s2 += (m * m) as f64;
                c += 1;
            }
        }
        if c > 0 {
            let (m, p) = ((s / c as f64) as f32, (s2 / c as f64) as f32);
            if self.noise_ready {
                let a = (c as f64 / (c as f64 + 0.02 * self.out_rate)) as f32;
                self.noise_mean += a * (m - self.noise_mean);
                self.noise_pow += a * (p - self.noise_pow);
            } else {
                self.noise_mean = m;
                self.noise_pow = p;
                self.noise_ready = true;
            }
        }
        let t = self.profile.then(std::time::Instant::now);
        let bits0 = self.prof.bits;
        self.scan_frames(accept);
        if let Some(t) = t {
            self.prof.preamble += t.elapsed().saturating_sub(self.prof.bits - bits0);
        }
        let mut keep = self.scan.saturating_sub(self.margin);
        if self.ac.is_some() {
            self.scan_ac();
            let before = (modeac::BEFORE_US * self.sp).ceil() as usize + 2;
            keep = keep.min(self.ac.as_ref().map_or(0, |a| a.pos.saturating_sub(before)));
        }
        if keep > 0 {
            self.mag.drain(..keep);
            self.base += keep as u64;
            self.scan -= keep;
            if let Some(a) = self.ac.as_mut() {
                a.pos -= keep;
            }
        }
    }

    /// Mode A/C replies on the magnitude, up to where every Mode S frame
    /// that could touch them is known.
    fn scan_ac(&mut self) {
        let Some(ac) = self.ac.as_mut() else { return };
        let sp = self.sp;
        let m = &self.mag;
        let before = (modeac::BEFORE_US * sp).ceil() as usize + 2;
        let after = (modeac::AFTER_US * sp).ceil() as usize + 2;
        let limit = self.scan.saturating_sub((32.0 * sp) as usize).min(m.len().saturating_sub(after));
        ac.pos = ac.pos.max(before);
        let sigma = self.noise_pow.max(1e-12).sqrt();
        let thr = 0.9 * ac.gate.snr * sigma;
        let base = self.base as f64;
        let edge = base + ac.pos as f64 - before as f64;
        while ac.busy.front().is_some_and(|b| b.1 < edge) {
            ac.busy.pop_front();
        }
        let margin = sp;
        let mut n = ac.pos;
        while n < limit {
            let v = m[n];
            if v > thr && v >= m[n - 1] && v > m[n + 1] {
                let r = modeac::try_reply(m, n, sp, self.win, sigma, &ac.gate);
                if let Err(k) = r {
                    ac.rejects[k] += 1;
                }
                if let Ok(f) = r {
                    let (s, e) = (base + f.span.0 - margin, base + f.span.1 + margin);
                    if !ac.busy.iter().any(|b| b.0 < e && b.1 > s) {
                        self.ac_out.push(AcReply {
                            time: (base + f.start) / self.out_rate + self.delay_s,
                            code: f.code,
                            ident: f.ident,
                            level_db: 20.0 * (f.level / sigma).log10(),
                        });
                        n = (f.span.1.floor() as usize).max(n + 1);
                        continue;
                    }
                    ac.rejects[8] += 1;
                }
            }
            n += 1;
        }
        ac.pos = n.max(ac.pos);
    }

    #[inline]
    fn pre(&self, n: usize) -> f32 {
        let m = &self.mag;
        m[n + self.pre_off[0]] + m[n + self.pre_off[1]] + m[n + self.pre_off[2]] + m[n + self.pre_off[3]]
    }

    /// Cheap test on samples already computed: the pulse samples against
    /// samples where the preamble is quiet.
    #[inline]
    fn quiet_ok(&self, n: usize, g: f32) -> bool {
        let m = &self.mag;
        let q = self.quiet_off.map(|o| m[n + o]);
        if self.gate.quiet > 0.0 && 2.0 * g <= self.gate.quiet * q.iter().sum::<f32>() {
            return false;
        }
        if self.gate.strict {
            let pmin = self.pre_off.iter().map(|&o| m[n + o]).fold(f32::MAX, f32::min);
            let qmax = q.iter().cloned().fold(0.0, f32::max);
            return pmin > qmax;
        }
        true
    }

    fn scan_frames(&mut self, accept: &mut dyn FnMut(&Candidate) -> bool) {
        let thr = 4.0 * self.gate.pre * self.noise_mean;
        // Pulse sums of n - 1, n, n + 1, rolled along.
        let mut at = usize::MAX;
        let (mut g1, mut g2) = (0.0f32, 0.0f32);
        while self.scan + self.need < self.mag.len() {
            let n = self.scan;
            let g0;
            if at.wrapping_add(1) == n {
                (g0, g1, g2) = (g1, g2, self.pre(n + 1));
            } else {
                (g0, g1, g2) = (self.pre(n - 1), self.pre(n), self.pre(n + 1));
            }
            at = n;
            if g1 > thr && g1 >= g0 && g1 > g2 && self.quiet_ok(n, g1) {
                if let Some(end) = self.try_frame(n, accept) {
                    self.scan = end.max(n + 1);
                    continue;
                }
            }
            self.scan += 1;
        }
    }

    /// Integral of the magnitude over [a, b) (sample-time units; sample n
    /// is treated as covering one sample period around its centre).
    fn integral(&self, a: f64, b: f64) -> f64 {
        let c = 0.5 * self.win;
        let (u, v) = (a + c, b + c);
        let (i0, i1) = (u.floor() as usize, v.floor() as usize);
        let m = &self.mag;
        if i0 == i1 {
            return m[i0] as f64 * (v - u);
        }
        let mut s = m[i0] as f64 * (i0 as f64 + 1.0 - u);
        for &x in &m[i0 + 1..i1] {
            s += x as f64;
        }
        if i1 < m.len() {
            s += m[i1] as f64 * (v - i1 as f64);
        }
        s
    }

    /// (pulse levels, mean quiet level) for a start at `t0`.
    fn preamble(&self, t0: f64) -> ([f64; 4], f64) {
        let sp = self.sp;
        let w = 0.5 * sp;
        let p = PULSES.map(|s| self.integral(t0 + s * sp, t0 + s * sp + w) / w);
        let q: f64 = QUIET.iter().map(|&(a, b)| self.integral(t0 + a * sp, t0 + b * sp)).sum::<f64>() / (5.5 * sp);
        (p, q)
    }

    /// Least-squares fit of the preamble template (four pulses, box
    /// sampled) at start `t0 = n + j / 8` to the samples from -0.5 to 8 µs:
    /// (correlation, quiet level, pulse level).
    fn fit(&self, n: usize, j: i32) -> (f64, f64, f64) {
        let tp = &self.templates[j.rem_euclid(8) as usize];
        let start = (n as isize + j.div_euclid(8) as isize + tp.lo) as usize;
        let y = &self.mag[start..start + tp.x.len()];
        let (mut sy, mut syy, mut sxy) = (0.0f32, 0.0f32, 0.0f32);
        for (&x, &v) in tp.x.iter().zip(y) {
            sy += v;
            syy += v * v;
            sxy += x * v;
        }
        let k = tp.x.len() as f64;
        let (sy, syy, sxy) = (sy as f64, syy as f64, sxy as f64);
        let cov = sxy - tp.sx * sy / k;
        let vy = syy - sy * sy / k;
        if tp.vx <= 0.0 || vy <= 0.0 {
            return (0.0, 0.0, 0.0);
        }
        let b = cov / tp.vx;
        let a = (sy - b * tp.sx) / k;
        (cov / (tp.vx * vy).sqrt(), a, a + b)
    }

    fn min_corr(&self, high: f64) -> f64 {
        if high >= self.gate.strong * self.noise_mean as f64 {
            self.gate.corr_strong
        } else {
            self.gate.corr
        }
    }

    fn try_frame(&mut self, n: usize, accept: &mut dyn FnMut(&Candidate) -> bool) -> Option<usize> {
        self.stats.fitted += 1;
        // Five starts half a sample apart, then halving steps around the
        // best down to 1/8 sample.
        let (mut bj, mut fit) = (0i32, (f64::MIN, 0.0, 0.0));
        for j in [-8, -4, 0, 4, 8] {
            let f = self.fit(n, j);
            if f.0 > fit.0 {
                fit = f;
                bj = j;
            }
        }
        if fit.0 < self.min_corr(fit.2) - 0.15 {
            return None;
        }
        for step in [2, 1] {
            let c = bj;
            for j in [c - step, c + step] {
                let f = self.fit(n, j);
                if f.0 > fit.0 {
                    fit = f;
                    bj = j;
                }
            }
        }
        let best = n as f64 + bj as f64 / 8.0;
        let (corr, q, high) = fit;
        let (p, _) = self.preamble(best);
        let low_p = p.iter().cloned().fold(f64::MAX, f64::min);
        if corr < self.min_corr(high) || high < self.gate.snr * self.noise_mean as f64 || low_p < q {
            return None;
        }
        self.stats.preambles += 1;
        let t_bits = self.profile.then(std::time::Instant::now);
        let r = self.decode_at(best, high, q, accept);
        if let Some(t) = t_bits {
            self.prof.bits += t.elapsed();
        }
        r
    }

    fn decode_at(&mut self, best: f64, high: f64, q: f64, accept: &mut dyn FnMut(&Candidate) -> bool) -> Option<usize> {
        let level_db = 10.0 * ((high * high) as f32 / self.noise_pow.max(1e-12)).log10();
        let dt = 0.125 * self.sp;
        for t0 in [best, best - dt, best + dt] {
            // The format first (eight bits), then the whole frame.
            let mut bytes = [0u8; 14];
            self.bits(t0, 8, high, q, &mut bytes, false);
            let df = bytes[0] >> 3;
            if !VALID_DF.contains(&df) {
                self.stats.unknown_df += 1;
                continue;
            }
            let nbits = frame_bits(df);
            bytes = [0u8; 14];
            let fit = self.bits(t0, nbits, high, q, &mut bytes, true);
            if bytes[0] >> 3 != df {
                self.stats.unknown_df += 1;
                continue;
            }
            if fit < self.gate.fit {
                self.stats.poor_fit += 1;
                continue;
            }
            let frame = RawFrame::new(&bytes[..nbits / 8]).expect("7 or 14 bytes");
            if let Some(ac) = self.ac.as_mut() {
                let b = self.base as f64;
                ac.busy.push_back((b + t0, b + t0 + (8.0 + nbits as f64) * self.sp + self.win));
            }
            let time = (self.base as f64 + t0) / self.out_rate + self.delay_s;
            if accept(&Candidate { frame, time, level_db }) {
                return Some((t0 + (8.0 + nbits as f64) * self.sp).ceil() as usize);
            }
            if nbits == 112 {
                self.stats.long_failed += 1;
            } else {
                self.stats.short_failed += 1;
            }
        }
        None
    }

    /// Viterbi detection of `nbits` pulse-position bits of a frame starting
    /// at `t0`, with pulse level `high` and quiet level `low`; `last`: the
    /// frame ends there (quiet after). Returns the share of the variance of
    /// the samples explained by the decided bits.
    fn bits(&mut self, t0: f64, nbits: usize, high: f64, low: f64, out: &mut [u8; 14], last: bool) -> f64 {
        let sp = self.sp;
        let td = t0 + 8.0 * sp;
        let hl = 0.5 * sp;
        let w = self.win;
        let amp = high - low;
        let end = td + nbits as f64 * sp;
        // cost[s]: s = value of the previous bit; before the data the line
        // is quiet, as after a 1.
        let mut cost = [f64::INFINITY, 0.0];
        let (mut sum, mut sum2, mut count) = (0.0f64, 0.0f64, 0usize);
        for i in 0..nbits {
            let lo_t = td + i as f64 * sp;
            let n_lo = (lo_t - 0.5).ceil() as usize;
            let n_hi = if i + 1 == nbits && last { (end - 0.5 + w).ceil() as usize } else { (lo_t + sp - 0.5).ceil() as usize };
            let mut br = [[0.0f64; 2]; 2];
            let h_prev = (lo_t - hl, lo_t);
            let h_a = (lo_t, lo_t + hl);
            let h_b = (lo_t + hl, lo_t + sp);
            for (nn, &m) in self.mag.iter().enumerate().take(n_hi).skip(n_lo) {
                let (l, r) = (nn as f64 + 0.5 - w, nn as f64 + 0.5);
                let ov = |h: (f64, f64)| (r.min(h.1) - l.max(h.0)).max(0.0) / w;
                let (op, oa, ob) = (ov(h_prev), ov(h_a), ov(h_b));
                let m = m as f64;
                sum += m;
                sum2 += m * m;
                count += 1;
                for (bp, row) in br.iter_mut().enumerate() {
                    let base = low + amp * op * (1 - bp) as f64;
                    let e1 = base + amp * oa;
                    let e0 = base + amp * ob;
                    row[1] += (m - e1) * (m - e1);
                    row[0] += (m - e0) * (m - e0);
                }
            }
            let mut next = [0.0; 2];
            for b in 0..2 {
                let (c0, c1) = (cost[0] + br[0][b], cost[1] + br[1][b]);
                if c0 <= c1 {
                    next[b] = c0;
                    self.back[i][b] = 0;
                } else {
                    next[b] = c1;
                    self.back[i][b] = 1;
                }
            }
            cost = next;
        }
        let best = cost[0].min(cost[1]);
        let mut b = if cost[0] <= cost[1] { 0u8 } else { 1u8 };
        for i in (0..nbits).rev() {
            if b == 1 {
                out[i / 8] |= 0x80 >> (i % 8);
            }
            b = self.back[i][b as usize];
        }
        let total = sum2 - sum * sum / count.max(1) as f64;
        if total > 0.0 {
            1.0 - best / total
        } else {
            0.0
        }
    }
}
