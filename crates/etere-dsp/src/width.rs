//! Listening width measured on the modulation itself.
//!
//! The width a demodulator needs is set by the loudest passages, not by the
//! averaged spectrum of a second of signal (a quiet FM passage occupies
//! little; the syllables that follow deviate much more). [`WidthTracker`]
//! takes channel-rate IQ and keeps a running figure:
//!
//! * FM: peak deviation = the largest, over windows of 0.5 s of
//!   modulation, of the 99.9th percentile of the instantaneous frequency
//!   (discriminator output, through a 4.5 kHz audio low-pass, carrier offset
//!   removed) over the modulated 20 ms blocks, corrected for the
//!   discriminator noise measured at 6-10 kHz (no voice there); highest audio
//!   frequency = where the discriminator spectrum stops standing 6 dB over
//!   its noise (which rises with f^2) and within 30 dB of its audio peak. Required occupied band = Carson,
//!   2 x (deviation + audio top).
//! * AM / SSB: the occupied band of a peak-hold spectrum (maximum of ~65 ms
//!   averages) at 20 dB below its strongest sideband bin and 4 dB over the
//!   held noise, measured outwards from the carrier while contiguous.
//!
//! The nominal width to set is the occupied band divided by
//! [`FILTER_FLAT_FRACTION`]: the demodulator's channel filter (Kaiser,
//! transition 20 % of the half-width, cut-off at the nominal half-width) is
//! flat only to 90 % of the nominal half-width, so a "12.5 kHz" setting passes
//! +-5.6 kHz flat.

use crate::demod::fast_atan2;
use num_complex::Complex32;
use rustfft::{Fft, FftPlanner};
use std::f64::consts::PI;
use std::sync::Arc;

/// Fraction of the nominal half-width the demodulator's channel filter
/// passes flat (see `Demodulator::set_bandwidth`: transition 0.2 x the
/// half-width, centred on it).
pub const FILTER_FLAT_FRACTION: f64 = 0.9;
/// Seconds of modulated signal before the figure is trusted.
pub const MIN_EVIDENCE_S: f64 = 2.0;
/// AM/SSB: sidebands reaching less than this from the carrier are not a
/// measure of the speech (nothing but the carrier's skirt was found).
pub const MIN_SIDEBAND_REACH_HZ: f64 = 1_000.0;
const BLOCK_S: f64 = 0.02;
const HIST_BIN_HZ: f64 = 25.0;
const HIST_BINS: usize = 1200; // 30 kHz
const AUDIO_LP_HZ: f64 = 4_500.0;
const SPEC_N: usize = 512;
const PERCENTILE: f64 = 0.999;
const AVG_FRAMES: usize = 8;
/// FM: modulated time per window of the held maximum, s.
/// (0.25 s let single noise clicks set the 99.9th percentile: on the board's
/// 173.761 MHz capture 18.5 kHz against ~10 kHz from an independent
/// measurement; 0.4 s gave 12.5, 0.5 s 10 kHz.)
const WINDOW_MOD_S: f64 = 0.5;
/// FM: blocks (20 ms) ignored after the carrier appears, and a completed
/// window waits this long with the carrier still there before it counts:
/// key-up and key-down transients never raise the figure.
const SETTLE_BLOCKS: u64 = 10;
/// FM: wall time within which a window's modulation must fall, s.
const WINDOW_SPAN_S: f64 = 1.0;
/// FM: a window whose mean carrier offset is this far from the running one
/// is a transient (a transmitter settling), not modulation.
const MAX_WINDOW_OFFSET_HZ: f64 = 150.0;
/// AM/SSB: the band edge is where the held spectrum falls 20 dB under the
/// strongest sideband (audio beyond that adds nothing audible: on the board's
/// airband captures the reproduced audio stops improving at that width).
const SIDEBAND_LEVEL: f64 = 0.01;
/// ... and 4 dB over the held noise.
const HELD_NOISE_FACTOR: f64 = 2.5;
/// Discriminator noise in the audio band above which a block has no usable
/// carrier (a carrier at ~6 dB over the noise in a 12.5 kHz channel).
const MAX_DISC_NOISE_HZ: f64 = 1_000.0;
/// FM: a carrier further than this fraction of the channel width from the
/// tracker's centre is another station (the neighbour 12.5 kHz away while
/// ours is silent), not ours mistuned: its blocks do not count. On the
/// board, with 173.761 MHz silent and 173.7488 MHz transmitting, the offset
/// slewed to 12.5 kHz and the required width went to 34-38 kHz, taking the
/// neighbour in. 0.4 of the channel (5 kHz at 12.5 kHz, 2.5 kHz at 6.25 kHz)
/// still takes a station on a 12.5 kHz raster heard from a 5 kHz step (2.5
/// kHz off) with 1.2 kHz of crystal error at 173 MHz.
const MAX_CARRIER_OFFSET_CHANNELS: f64 = 0.4;
/// FM: a sample whose power falls under this fraction of the running mean
/// (amplitude under a third) is a null of the signal-plus-noise vector: the
/// phase slips there and the discriminator gives a click, thousands of hertz
/// that are not modulation. The tracker works on the whole 62.5 kHz, 7 dB
/// under the channel's S/N, so a station at 10-14 dB in its channel clicks
/// many times a second: on the board 173.4613 and 173.7614 MHz read "11 kHz
/// of peak deviation" (the click through the 4.5 kHz low-pass) and the width
/// went to 31 kHz.
const CLICK_POWER_FRACTION: f32 = 1.0 / 9.0;
/// ... and the samples that follow, while the audio low-pass rings, s.
const CLICK_HOLD_S: f64 = 0.0008;
/// Running mean of the power for the null test, s.
const CLICK_MEAN_S: f64 = 0.01;
/// FM: a raw (not low-passed) instantaneous frequency this far from the
/// carrier is a click too, whatever the power did: no voice transmitter
/// deviates that much, and near the FM threshold many slips happen without a
/// deep null (prova_442_snr16, 9 dB in the tracker's 62.5 kHz: the 99.9th
/// percentile read 5-7 kHz for a 2.5 kHz station).
const CLICK_RAW_HZ: f64 = 15_000.0;
/// FM, robust hold: windows committed before the figure is solid.
const ROBUST_MIN_WINDOWS: usize = 4;
/// A block with more than this fraction of its samples lost to nulls has no
/// usable deviation.
const MAX_CLICK_FRACTION: f64 = 0.5;
/// The same where no channel width is known (scan data: no modulated
/// sighting peaks further than 3 kHz from its own carrier).
const MAX_CARRIER_OFFSET_HZ: f64 = 3_000.0;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WidthKind {
    Fm,
    Am,
    Usb,
    Lsb,
}

/// The running figure.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct WidthEstimate {
    /// Nominal width to set (`Demodulator::set_bandwidth` units), Hz.
    pub required_hz: Option<f32>,
    /// Occupied band it covers (Carson for FM), Hz.
    pub occupied_hz: Option<f32>,
    /// FM: peak deviation, Hz: the largest 99.9th percentile over windows of
    /// 0.25 s of modulation, held (it only rises until `reset`).
    pub peak_deviation_hz: Option<f32>,
    /// FM: highest significant audio frequency, Hz.
    pub audio_top_hz: Option<f32>,
    /// FM: carrier offset from the tracker's centre (the tuned frequency for
    /// `Receiver::set_width_tracking`), Hz; `required_hz` includes it.
    pub carrier_offset_hz: Option<f32>,
    /// FM: the same over the whole span (99.9th percentile of all the
    /// modulation), for comparison: it dilutes the loud passages.
    pub whole_span_deviation_hz: Option<f32>,
    pub whole_span_required_hz: Option<f32>,
    /// FM: signal time (s since the tracker started) at which the held
    /// requirement was last raised.
    pub raised_at_s: Option<f32>,
    /// Seconds of modulated signal the figure rests on.
    pub modulated_s: f32,
    /// Too little modulation yet to trust the figure (keep the present width).
    pub provisional: bool,
}

/// Running width measurement. Cheap enough to run on the channel while
/// listening (a few operations per sample plus a 512-point FFT per 512
/// samples of modulated signal).
pub struct WidthTracker {
    rate: f64,
    kind: WidthKind,
    /// NCO bringing the carrier (FM/AM) or suppressed carrier (SSB) to 0 Hz.
    nco: Complex32,
    nco_step: Complex32,
    prev: Complex32,
    have_prev: bool,
    // FM
    lp: [f64; 4],
    lp_coef: (f64, f64, f64, f64, f64),
    offset_hz: f64,
    block: Vec<f32>,
    block_raw: Vec<f32>,
    /// Per sample of `block`: not within a null of the signal (see
    /// `CLICK_POWER_FRACTION`).
    block_ok: Vec<bool>,
    power_avg: f32,
    click_hold: u32,
    hist: Vec<u64>,
    disc_spec: Vec<f64>,
    disc_frames: u64,
    spec_tmp: Vec<f64>,
    // AM / SSB
    iq_block: Vec<Complex32>,
    /// Short average (AVG_FRAMES frames, ~65 ms at 62.5 kHz) whose maximum
    /// is held: loud syllables are kept, single noise peaks are not.
    short: Vec<f64>,
    short_n: usize,
    peak: Vec<f64>,
    avg: Vec<f64>,
    frames: u64,
    fft: Arc<dyn Fft<f32>>,
    win: Vec<f32>,
    fbuf: Vec<Complex32>,
    /// FFT scratch, allocated once (no allocation while running).
    fscratch: Vec<Complex32>,
    modulated_blocks: u64,
    block_len: usize,
    // FM windowed maximum (see `estimate`).
    blocks_total: u64,
    carrier_blocks: u64,
    win_hist: Vec<u64>,
    win_mod_blocks: u64,
    win_offset: f64,
    win_start: u64,
    /// Completed window waiting to be committed: (deviation, its mean carrier
    /// offset, commit at block).
    pending: Option<(f64, f64, u64)>,
    held_dev: f64,
    held_required: f64,
    /// FM: largest window deviation so far (the hold uses the second).
    top_dev: f64,
    /// FM: hold the second-largest window instead of the largest.
    robust_hold: bool,
    last_carrier_block: Option<u64>,
    raised_at_blocks: Option<u64>,
    /// FM: carriers further than this from the centre are not ours (Hz).
    max_offset_hz: f64,
    /// FM: deviation of every committed window (diagnostics), Hz.
    window_devs: Vec<f32>,
}

impl WidthTracker {
    /// `rate`: channel sample rate; `centre_hz`: carrier (suppressed carrier
    /// for SSB) offset in the input, Hz.
    pub fn new(rate: f64, kind: WidthKind, centre_hz: f64) -> Self {
        let step = -2.0 * PI * centre_hz / rate;
        // Butterworth 2nd-order low-pass (bilinear) for the audio.
        let k = (PI * AUDIO_LP_HZ / rate).tan();
        let q = std::f64::consts::FRAC_1_SQRT_2;
        let norm = 1.0 / (1.0 + k / q + k * k);
        let b0 = k * k * norm;
        let coef = (b0, 2.0 * b0, b0, 2.0 * (k * k - 1.0) * norm, (1.0 - k / q + k * k) * norm);
        let mut p = FftPlanner::<f32>::new();
        let fft = p.plan_fft_forward(SPEC_N);
        let scratch_len = fft.get_inplace_scratch_len();
        WidthTracker {
            rate,
            kind,
            nco: Complex32::new(1.0, 0.0),
            nco_step: Complex32::new(step.cos() as f32, step.sin() as f32),
            prev: Complex32::new(0.0, 0.0),
            have_prev: false,
            lp: [0.0; 4],
            lp_coef: coef,
            offset_hz: f64::NAN,
            block: Vec::with_capacity(((BLOCK_S * rate) as usize).max(SPEC_N) + 1),
            block_raw: Vec::with_capacity(((BLOCK_S * rate) as usize).max(SPEC_N) + 1),
            block_ok: Vec::with_capacity(((BLOCK_S * rate) as usize).max(SPEC_N) + 1),
            power_avg: 0.0,
            click_hold: 0,
            hist: vec![0; HIST_BINS],
            disc_spec: vec![0.0; SPEC_N / 2],
            disc_frames: 0,
            spec_tmp: Vec::with_capacity(SPEC_N / 2),
            iq_block: Vec::with_capacity(SPEC_N),
            short: vec![0.0; SPEC_N],
            short_n: 0,
            peak: vec![0.0; SPEC_N],
            avg: vec![0.0; SPEC_N],
            frames: 0,
            fft,
            fscratch: vec![Complex32::new(0.0, 0.0); scratch_len],
            win: (0..SPEC_N).map(|i| (0.5 - 0.5 * (2.0 * PI * i as f64 / SPEC_N as f64).cos()) as f32).collect(),
            fbuf: vec![Complex32::new(0.0, 0.0); SPEC_N],
            modulated_blocks: 0,
            block_len: ((BLOCK_S * rate) as usize).max(SPEC_N),
            blocks_total: 0,
            carrier_blocks: 0,
            win_hist: vec![0; HIST_BINS],
            win_mod_blocks: 0,
            win_offset: 0.0,
            win_start: 0,
            pending: None,
            held_dev: 0.0,
            held_required: 0.0,
            top_dev: 0.0,
            robust_hold: false,
            last_carrier_block: None,
            raised_at_blocks: None,
            max_offset_hz: MAX_CARRIER_OFFSET_HZ,
            window_devs: Vec::with_capacity(4096),
        }
    }

    /// Width of the channel the tracker works in (Hz; 0 = unknown): an FM
    /// carrier further than 0.4 of it from the centre is another station.
    /// Without it, 3 kHz. Kept across `reset`.
    pub fn set_channel_width(&mut self, hz: f64) {
        self.max_offset_hz = if hz > 0.0 { MAX_CARRIER_OFFSET_CHANNELS * hz } else { MAX_CARRIER_OFFSET_HZ };
    }

    /// FM: hold the second-largest window deviation rather than the largest,
    /// so that one window inflated by clicks cannot widen the figure (needs
    /// two windows before it reports). Kept across `reset`.
    pub fn set_robust_hold(&mut self, on: bool) {
        self.robust_hold = on;
    }

    pub fn kind(&self) -> WidthKind {
        self.kind
    }

    /// A gap in the input (the next sample does not follow the last one).
    pub fn gap(&mut self) {
        self.have_prev = false;
        self.block.clear();
        self.block_raw.clear();
        self.block_ok.clear();
        self.iq_block.clear();
    }

    /// Forgets everything measured (a new station), in place: no allocation.
    pub fn reset(&mut self) {
        self.nco = Complex32::new(1.0, 0.0);
        self.have_prev = false;
        self.lp = [0.0; 4];
        self.offset_hz = f64::NAN;
        self.block.clear();
        self.block_raw.clear();
        self.block_ok.clear();
        self.power_avg = 0.0;
        self.click_hold = 0;
        self.hist.fill(0);
        self.disc_spec.fill(0.0);
        self.disc_frames = 0;
        self.iq_block.clear();
        self.short.fill(0.0);
        self.short_n = 0;
        self.peak.fill(0.0);
        self.avg.fill(0.0);
        self.frames = 0;
        self.modulated_blocks = 0;
        self.blocks_total = 0;
        self.carrier_blocks = 0;
        self.win_hist.fill(0);
        self.win_mod_blocks = 0;
        self.win_offset = 0.0;
        self.win_start = 0;
        self.pending = None;
        self.held_dev = 0.0;
        self.held_required = 0.0;
        self.top_dev = 0.0;
        self.last_carrier_block = None;
        self.raised_at_blocks = None;
        self.window_devs.clear();
    }

    /// FM: the deviation of every window counted so far, Hz (diagnostics).
    pub fn window_deviations(&self) -> &[f32] {
        &self.window_devs
    }

    pub fn push(&mut self, x: &[Complex32]) {
        for &v in x {
            let y = v * self.nco;
            self.nco *= self.nco_step;
            match self.kind {
                WidthKind::Fm => self.fm_sample(y),
                _ => {
                    self.iq_block.push(y);
                    if self.iq_block.len() == SPEC_N {
                        self.spectrum_frame();
                    }
                }
            }
        }
        // Keep the NCO on the unit circle.
        let m = self.nco.norm();
        if m > 0.0 {
            self.nco /= m;
        }
    }

    fn fm_sample(&mut self, y: Complex32) {
        if !self.have_prev {
            self.prev = y;
            self.have_prev = true;
            return;
        }
        let d = y * self.prev.conj();
        self.prev = y;
        // Nulls of the signal: the discriminator clicks there.
        let p = y.norm_sqr();
        if p < CLICK_POWER_FRACTION * self.power_avg {
            self.click_hold = (CLICK_HOLD_S * self.rate).ceil() as u32;
        }
        self.power_avg += (p - self.power_avg) / (CLICK_MEAN_S * self.rate) as f32;
        let ok = self.click_hold == 0;
        self.click_hold = self.click_hold.saturating_sub(1);
        let f = fast_atan2(d.im, d.re) as f64 * self.rate / (2.0 * PI);
        let off = if self.offset_hz.is_nan() { 0.0 } else { self.offset_hz };
        if (f - off).abs() > CLICK_RAW_HZ {
            self.click_hold = (CLICK_HOLD_S * self.rate).ceil() as u32;
        }
        let ok = ok && self.click_hold == 0;
        let (b0, b1, b2, a1, a2) = self.lp_coef;
        let o = b0 * f + b1 * self.lp[0] + b2 * self.lp[1] - a1 * self.lp[2] - a2 * self.lp[3];
        self.lp = [f, self.lp[0], o, self.lp[2]];
        self.block.push(o as f32);
        self.block_raw.push(f as f32);
        self.block_ok.push(ok);
        if self.block.len() >= self.block_len {
            self.fm_block();
        }
    }

    fn fm_block(&mut self) {
        // Mean and RMS over the samples clear of nulls (the clicks would
        // pass for modulation).
        let n_ok = self.block_ok.iter().filter(|&&k| k).count();
        let clear = n_ok as f64 >= (1.0 - MAX_CLICK_FRACTION) * self.block.len() as f64;
        let n = n_ok.max(1) as f64;
        // (A block mostly lost to nulls still tells where the carrier is:
        // a click moves the mean of a 20 ms block by some 50 Hz.)
        let mean = if clear {
            self.block.iter().zip(&self.block_ok).filter(|(_, &k)| k).map(|(&v, _)| v as f64).sum::<f64>() / n
        } else {
            self.block.iter().map(|&v| v as f64).sum::<f64>() / self.block.len() as f64
        };
        // Carrier offset: slow average of the block means (the tracker is
        // centred on the carrier only to the classifier's accuracy).
        let off = if self.offset_hz.is_nan() { mean } else { self.offset_hz };
        let rms = (self.block.iter().zip(&self.block_ok).filter(|(_, &k)| k).map(|(&v, _)| (v as f64 - off).powi(2)).sum::<f64>() / n).sqrt();
        // Discriminator spectrum of the raw output (audio and noise).
        let mut spec = std::mem::take(&mut self.spec_tmp);
        spec.clear();
        spec.resize(SPEC_N / 2, 0.0);
        let mut nf = 0;
        for ch in self.block_raw.as_chunks::<SPEC_N>().0 {
            for (i, (&v, &w)) in ch.iter().zip(&self.win).enumerate() {
                self.fbuf[i] = Complex32::new((v as f64 - off) as f32 * w, 0.0);
            }
            self.fft.process_with_scratch(&mut self.fbuf, &mut self.fscratch);
            for (s, b) in spec.iter_mut().zip(&self.fbuf) {
                *s += b.norm_sqr() as f64;
            }
            nf += 1;
        }
        // Noise of the discriminator: the 6-10 kHz band (nothing of a voice
        // there), parabolic in f; its RMS in the 0-4.5 kHz audio band.
        let bin = self.rate / SPEC_N as f64;
        let (a, b) = ((6_000.0 / bin) as usize, ((10_000.0 / bin) as usize).min(SPEC_N / 2 - 1));
        let mut noise_rms = 0.0;
        if nf > 0 && b > a {
            // Fit c * f^2 on [a, b]; the low-passed RMS = sqrt(c * sum_{f<4.5k} f^2 * |H|^2) normalised.
            let num: f64 = (a..=b).map(|k| spec[k] / nf as f64).sum();
            let den: f64 = (a..=b).map(|k| (k as f64 * bin).powi(2)).sum();
            let c = num / den;
            let top = ((AUDIO_LP_HZ / bin) as usize).min(SPEC_N / 2 - 1);
            let p_audio: f64 = (1..=top).map(|k| c * (k as f64 * bin).powi(2)).sum();
            // Power of a spectrum bin -> variance: Parseval with the Hann window.
            let wsum: f64 = self.win.iter().map(|&w| (w as f64).powi(2)).sum();
            noise_rms = (2.0 * p_audio / (SPEC_N as f64 * wsum)).sqrt();
        }
        // Modulated: the low-passed deviation clearly above its noise.
        // (and a carrier there at all: without one the discriminator gives
        // noise of ~rate/sqrt(12), thousands of Hz, at every frequency).
        self.blocks_total += 1;
        let carrier = noise_rms < MAX_DISC_NOISE_HZ && mean.abs() <= self.max_offset_hz;
        if carrier {
            self.carrier_blocks += 1;
            self.last_carrier_block = Some(self.blocks_total);
            // Carrier offset: slow average of the block means, carrier only.
            if self.offset_hz.is_nan() {
                self.offset_hz = mean;
            } else {
                self.offset_hz += 0.05 * (mean - self.offset_hz);
            }
        } else {
            // Carrier gone: what was collected since the last commit point
            // may hold the key-down transient.
            self.carrier_blocks = 0;
            self.win_hist.fill(0);
            self.win_mod_blocks = 0;
            self.win_offset = 0.0;
            self.pending = None;
        }
        // A window completed at least SETTLE_BLOCKS ago, with the carrier
        // still there (no key-down within it), counts.
        if carrier {
            if let Some((dev, w_off, at)) = self.pending {
                if self.blocks_total >= at {
                    self.pending = None;
                    if (w_off - self.offset_hz).abs() <= MAX_WINDOW_OFFSET_HZ {
                        if self.window_devs.len() < self.window_devs.capacity() {
                            self.window_devs.push(dev as f32);
                        }
                        // Robust hold: the second-largest window counts, so
                        // one window inflated by a click or a fade cannot
                        // widen the figure (a loud second is two windows).
                        let robust = if !self.robust_hold {
                            dev
                        } else if dev > self.top_dev {
                            let second = self.top_dev;
                            self.top_dev = dev;
                            second
                        } else {
                            dev
                        };
                        let req = self.fm_required(robust);
                        if req > self.held_required {
                            let dev = robust;
                            self.held_required = req;
                            self.held_dev = dev;
                            self.raised_at_blocks = Some(self.blocks_total);
                        }
                    }
                }
            }
        }
        // The first SETTLE_BLOCKS after the carrier appears are the key-up.
        let settled = self.carrier_blocks > SETTLE_BLOCKS;
        // A window must gather its modulation within WINDOW_SPAN_S: sparse
        // bursts of deviation with little modulation around them (a tone or
        // click at the end of an over) are not a loud passage.
        if self.win_mod_blocks > 0 && (self.blocks_total - self.win_start) as f64 * self.block_len as f64 / self.rate > WINDOW_SPAN_S {
            self.win_hist.fill(0);
            self.win_mod_blocks = 0;
            self.win_offset = 0.0;
        }
        if settled && clear && rms > 2.0 * noise_rms && rms > 100.0 {
            self.modulated_blocks += 1;
            for (&v, _) in self.block.iter().zip(&self.block_ok).filter(|(_, &k)| k) {
                let dv = (v as f64 - off).abs();
                // The noise only widens the peaks: at the 99.9th percentile
                // its share is about three times its RMS; take it off.
                let dv = (dv - 3.0 * noise_rms).max(0.0);
                let k = ((dv / HIST_BIN_HZ) as usize).min(HIST_BINS - 1);
                self.hist[k] += 1;
                self.win_hist[k] += 1;
            }
            if self.win_mod_blocks == 0 {
                self.win_start = self.blocks_total;
            }
            self.win_mod_blocks += 1;
            self.win_offset += mean;
            if self.win_mod_blocks as f64 * self.block_len as f64 / self.rate >= WINDOW_MOD_S {
                let dev = percentile(&self.win_hist, PERCENTILE);
                let w_off = self.win_offset / self.win_mod_blocks as f64;
                if self.pending.is_none() {
                    self.pending = Some((dev, w_off, self.blocks_total + SETTLE_BLOCKS));
                }
                self.win_hist.fill(0);
                self.win_mod_blocks = 0;
                self.win_offset = 0.0;
            }
            for (d, s) in self.disc_spec.iter_mut().zip(&spec) {
                *d += s;
            }
            self.disc_frames += nf as u64;
        }
        self.spec_tmp = spec;
        self.block.clear();
        self.block_raw.clear();
        self.block_ok.clear();
    }

    fn spectrum_frame(&mut self) {
        for (i, (&v, &w)) in self.iq_block.iter().zip(&self.win).enumerate() {
            self.fbuf[i] = v * w;
        }
        self.fft.process_with_scratch(&mut self.fbuf, &mut self.fscratch);
        // fftshift into 0..N with DC at N/2.
        let n = SPEC_N;
        let mut sideband = 0.0;
        let mut carrier = 0.0;
        for k in 0..n {
            let p = self.fbuf[k].norm_sqr() as f64;
            let j = (k + n / 2) % n;
            self.avg[j] += p;
            self.short[j] += p;
            let fk = if k < n / 2 { k as f64 } else { k as f64 - n as f64 } * self.rate / n as f64;
            if fk.abs() < 150.0 {
                carrier += p;
            } else if fk.abs() < 4_000.0 {
                sideband += p;
            }
        }
        self.frames += 1;
        self.short_n += 1;
        if self.short_n == AVG_FRAMES {
            for (pk, s) in self.peak.iter_mut().zip(self.short.iter_mut()) {
                let v = *s / AVG_FRAMES as f64;
                if v > *pk {
                    *pk = v;
                }
                *s = 0.0;
            }
            self.short_n = 0;
        }
        // Modulated frame: sideband power well above what noise alone gives
        // (judged against the running average spectrum's far bins).
        let far: f64 = {
            let lo = n / 2 + (6_000.0 * n as f64 / self.rate) as usize;
            let hi = (n / 2 + (12_000.0 * n as f64 / self.rate) as usize).min(n - 1);
            if hi > lo { self.avg[lo..=hi].iter().sum::<f64>() / (hi - lo + 1) as f64 / self.frames as f64 } else { 0.0 }
        };
        let nb = (2.0 * 3_850.0 * n as f64 / self.rate).max(1.0);
        if far > 0.0 && sideband > 2.0 * far * nb && carrier >= 0.0 {
            self.modulated_blocks += 1;
        }
        self.iq_block.clear();
    }

    /// FM: seconds since a block last had a carrier (infinite if never).
    pub fn seconds_without_carrier(&self) -> f64 {
        match self.last_carrier_block {
            Some(b) => (self.blocks_total - b) as f64 * self.block_len as f64 / self.rate,
            None => f64::INFINITY,
        }
    }

    /// Seconds of modulated signal seen.
    pub fn modulated_s(&self) -> f64 {
        match self.kind {
            WidthKind::Fm => self.modulated_blocks as f64 * self.block_len as f64 / self.rate,
            _ => self.modulated_blocks as f64 * SPEC_N as f64 / self.rate,
        }
    }

    /// AM/SSB diagnostics: the held spectrum, (Hz from the carrier, dB),
    /// and the held noise level (dB).
    pub fn held_spectrum_db(&self) -> (Vec<(f64, f64)>, f64) {
        let n = SPEC_N;
        let bin = self.rate / n as f64;
        let mut far: Vec<f64> = (0..n).filter(|&j| ((j as f64 - (n / 2) as f64) * bin).abs() > 12_000.0).map(|j| self.peak[j]).collect();
        far.sort_by(f64::total_cmp);
        let noise = far.get(far.len() / 2).copied().unwrap_or(0.0);
        let v = (0..n).map(|j| ((j as f64 - (n / 2) as f64) * bin, 10.0 * self.peak[j].max(1e-30).log10())).collect();
        (v, 10.0 * noise.max(1e-30).log10())
    }

    /// FM: highest significant audio frequency so far (discriminator
    /// spectrum against a c f^2 noise fitted at 6-10 kHz); 3 kHz before any.
    fn audio_top(&self) -> f64 {
        let bin = self.rate / SPEC_N as f64;
        let mut top = 3_000.0;
        if self.disc_frames > 0 {
            let nfr = self.disc_frames as f64;
            let sv = &self.disc_spec;
            let s = |k: usize| sv[k] / nfr;
            let (a, b) = ((6_000.0 / bin) as usize, ((10_000.0 / bin) as usize).min(SPEC_N / 2 - 1));
            let c = (a..=b).map(s).sum::<f64>() / (a..=b).map(|k| (k as f64 * bin).powi(2)).sum::<f64>();
            let lo = (300.0 / bin) as usize;
            let hi = ((6_000.0 / bin) as usize).min(sv.len() - 2);
            let top_level = (lo..=hi).map(s).fold(0.0, f64::max);
            let mut last = lo;
            for k in lo..=hi {
                let sm = (s(k - 1) + s(k) + s(k + 1)) / 3.0;
                // 6 dB over the noise and within 30 dB of the audio peak.
                if sm > 4.0 * c * (k as f64 * bin).powi(2) && sm > 1e-3 * top_level {
                    last = k;
                }
            }
            // The 3-bin smoothing spreads a tone by one bin.
            top = ((last as f64 - 0.5) * bin).clamp(1_000.0, 6_000.0);
        }
        top
    }

    /// FM: nominal width for peak deviation `dev` (Carson with the audio top
    /// so far, the carrier offset, the filter's flat fraction).
    fn fm_required(&self, dev: f64) -> f64 {
        let mis = if self.offset_hz.is_nan() { 0.0 } else { self.offset_hz.abs() };
        round_up((2.0 * (dev + self.audio_top()) + 2.0 * mis) / FILTER_FLAT_FRACTION, 500.0)
    }

    pub fn estimate(&self) -> WidthEstimate {
        let modulated_s = self.modulated_s() as f32;
        let provisional = (modulated_s as f64) < MIN_EVIDENCE_S;
        let mut e = WidthEstimate { modulated_s, provisional, ..WidthEstimate::default() };
        let bin = self.rate / SPEC_N as f64;
        match self.kind {
            WidthKind::Fm => {
                let total: u64 = self.hist.iter().sum();
                if total == 0 {
                    return e;
                }
                let whole_dev = percentile(&self.hist, PERCENTILE);
                // The filter must pass the loudest stretch, not the average
                // one: the held maximum over windows of 0.5 s of modulation
                // (key-up/down and sparse bursts excluded); the whole-span
                // figure until a window has counted. Held: it only rises.
                let dev = if self.raised_at_blocks.is_some() { self.held_dev } else { whole_dev };
                let top = self.audio_top();
                // Centred filter: a carrier off the tuned frequency needs the
                // filter wider by twice the offset.
                let mis = if self.offset_hz.is_nan() { 0.0 } else { self.offset_hz.abs() };
                let carson = 2.0 * (dev + top);
                e.whole_span_deviation_hz = Some(whole_dev as f32);
                e.whole_span_required_hz = Some(round_up((2.0 * (whole_dev + top) + 2.0 * mis) / FILTER_FLAT_FRACTION, 500.0) as f32);
                e.raised_at_s = self.raised_at_blocks.map(|b| (b as f64 * self.block_len as f64 / self.rate) as f32);
                e.provisional = e.provisional || self.raised_at_blocks.is_none();
                // Robust hold: the second-largest of two or three windows is
                // not yet the loud passages.
                if self.robust_hold && self.window_devs.len() < ROBUST_MIN_WINDOWS {
                    e.provisional = true;
                }
                e.carrier_offset_hz = Some(self.offset_hz as f32);
                e.peak_deviation_hz = Some(dev as f32);
                e.audio_top_hz = Some(top as f32);
                e.occupied_hz = Some(carson as f32);
                let now = round_up((carson + 2.0 * mis) / FILTER_FLAT_FRACTION, 500.0);
                e.required_hz = Some(if self.raised_at_blocks.is_some() { self.held_required } else { now } as f32);
            }
            WidthKind::Am | WidthKind::Usb | WidthKind::Lsb => {
                if self.frames == 0 {
                    return e;
                }
                let n = SPEC_N;
                // AM: measure from the carrier itself (strongest held bin
                // within +-2.5 kHz of the given centre: aircraft carriers sit
                // up to ~1 kHz off the channel); SSB: from the given centre.
                let c = if self.kind == WidthKind::Am {
                    let r = (2_500.0 / bin) as usize;
                    (n / 2 - r..=n / 2 + r).max_by(|&a, &b| self.peak[a].total_cmp(&self.peak[b])).unwrap_or(n / 2)
                } else {
                    n / 2
                };
                // Reference: the strongest held sideband bin within +-6 kHz
                // (the carrier, +-200 Hz, excluded: it says nothing of the
                // audio's reach).
                let span = (6_000.0 / bin) as usize;
                let cz = ((200.0 / bin).ceil() as usize).max(1);
                let pk = (c.saturating_sub(span)..=(c + span).min(n - 1)).filter(|&j| j.abs_diff(c) > cz).map(|j| self.peak[j]).fold(0.0, f64::max);
                // Peak-held noise: median of the far bins (beyond 12 kHz or the band edge).
                let mut far: Vec<f64> = (0..n).filter(|&j| ((j as f64 - c as f64) * bin).abs() > 12_000.0).map(|j| self.peak[j]).collect();
                if far.is_empty() {
                    far = self.peak.clone();
                }
                far.sort_by(f64::total_cmp);
                let noise = far[far.len() / 2];
                let thr = (pk * SIDEBAND_LEVEL).max(noise * HELD_NOISE_FACTOR);
                // Outwards from the carrier while contiguous: a gap of 800 Hz
                // below the level ends the emission (lines and neighbours
                // beyond it are not part of it).
                let gap = ((800.0 / bin).ceil() as i64).max(2);
                let reach = |dir: i64| -> f64 {
                    let mut last = 0i64;
                    let mut k = 1i64;
                    while (c as i64 + dir * k) > 0 && ((c as i64 + dir * k) as usize) < n && (k as f64 * bin) < 12_000.0 && k - last <= gap {
                        if self.peak[(c as i64 + dir * k) as usize] > thr {
                            last = k;
                        }
                        k += 1;
                    }
                    (last as f64 + 0.5) * bin
                };
                let (up, down) = (reach(1), reach(-1));
                // No sideband stands clear of the carrier and of the noise
                // yet (carrier keyed without speech, a weak station): there
                // is no figure, not a figure of a few hundred hertz.
                let reached = match self.kind {
                    WidthKind::Am => up.max(down),
                    WidthKind::Usb => up,
                    _ => down,
                };
                if reached < MIN_SIDEBAND_REACH_HZ {
                    e.provisional = true;
                    return e;
                }
                let occ = match self.kind {
                    WidthKind::Am => 2.0 * up.max(down),
                    WidthKind::Usb => up,
                    _ => down,
                };
                e.occupied_hz = Some(occ as f32);
                let need = if self.kind == WidthKind::Am { occ / FILTER_FLAT_FRACTION } else { occ };
                e.required_hz = Some(round_up(need, 100.0) as f32);
            }
        }
        e
    }
}

fn percentile(hist: &[u64], p: f64) -> f64 {
    let total: u64 = hist.iter().sum();
    let target = (p * total as f64) as u64;
    let mut acc = 0;
    for (k, &h) in hist.iter().enumerate() {
        acc += h;
        if acc >= target {
            return (k as f64 + 0.5) * HIST_BIN_HZ;
        }
    }
    0.0
}

fn round_up(x: f64, step: f64) -> f64 {
    (x / step).ceil() * step
}

#[cfg(test)]
mod tests {
    use super::*;

    fn fm(rate: f64, n: usize, dev: f64, tone: f64, off: f64, ph0: &mut f64) -> Vec<Complex32> {
        let mut out = Vec::with_capacity(n);
        for i in 0..n {
            let t = i as f64 / rate;
            *ph0 += 2.0 * PI * (off + dev * (2.0 * PI * tone * t).cos()) / rate;
            out.push(Complex32::new(ph0.cos() as f32, ph0.sin() as f32) * 0.1);
        }
        out
    }

    fn noisy(x: &mut [Complex32], sigma: f64, seed: &mut u64) {
        let mut u = || {
            *seed ^= *seed << 13;
            *seed ^= *seed >> 7;
            *seed ^= *seed << 17;
            ((*seed >> 11) as f64 + 0.5) / (1u64 << 53) as f64
        };
        for v in x {
            let (a, b) = (u(), u());
            let r = (-2.0 * a.ln()).sqrt() * sigma;
            *v += Complex32::new((r * (2.0 * PI * b).cos()) as f32, (r * (2.0 * PI * b).sin()) as f32);
        }
    }

    /// Quiet passage (20 % of the deviation) then loud: provisional during
    /// the quiet part, then within 10 % of Carson (2.5 and 5 kHz deviation,
    /// 1 kHz audio, 20 dB in a 12.5/25 kHz channel).
    #[test]
    fn fm_quiet_then_loud() {
        let rate = 62_500.0;
        for dev in [2_500.0, 5_000.0] {
            let mut ph = 0.0;
            let mut seed = 0x9E37_79B9_7F4A_7C15u64;
            let chan: f64 = if dev > 3_000.0 { 25_000.0 } else { 12_500.0 };
            // Carrier power 0.01; noise for 20 dB in the channel.
            let sigma = (0.01 / 100.0 * rate / chan / 2.0).sqrt();
            let mut w = WidthTracker::new(rate, WidthKind::Fm, 500.0);
            let mut q = fm(rate, (1.5 * rate) as usize, 0.2 * dev, 1_000.0, 500.0, &mut ph);
            noisy(&mut q, sigma, &mut seed);
            w.push(&q);
            let e = w.estimate();
            assert!(e.provisional, "{dev}: {e:?}");
            let mut l = fm(rate, (2.5 * rate) as usize, dev, 1_000.0, 500.0, &mut ph);
            noisy(&mut l, sigma, &mut seed);
            w.push(&l);
            let e = w.estimate();
            let carson = 2.0 * (dev + 1_000.0);
            println!("{dev}: {e:?}");
            assert!(!e.provisional, "{dev}: {e:?}");
            let occ = e.occupied_hz.unwrap() as f64;
            assert!((occ - carson).abs() <= 0.1 * carson, "{dev}: {e:?}");
            assert!(e.required_hz.unwrap() as f64 >= carson / FILTER_FLAT_FRACTION - 1.0);
        }
    }

    /// A weak station: the discriminator's clicks (the tracker works on the
    /// whole 62.5 kHz, 7 dB under the channel's S/N) are not deviation. On the
    /// board, 173.4613 and 173.7614 MHz at 12-14 dB in the channel both read
    /// "11 kHz of peak deviation" and the width went to 31 kHz.
    #[test]
    fn fm_weak_station_clicks_are_not_deviation() {
        let rate = 62_500.0;
        for snr_db in [10.0f64, 12.0, 14.0, 17.0, 20.0] {
            let (mut ph, mut t0) = (0.0, 0.0);
            let mut seed = 0x1234_5678_9ABC_DEF1u64;
            let sigma = (0.01 / 10f64.powf(snr_db / 10.0) * rate / 12_500.0 / 2.0).sqrt();
            let mut w = WidthTracker::new(rate, WidthKind::Fm, 300.0);
            w.set_channel_width(12_500.0);
            let mut x = fm_speechlike(rate, (12.0 * rate) as usize, 2_500.0, &mut ph, &mut t0);
            noisy(&mut x, sigma, &mut seed);
            w.push(&x);
            let e = w.estimate();
            println!("{snr_db} dB: dev {:?} required {:?} modulated {:.1} s provisional {}", e.peak_deviation_hz, e.required_hz, e.modulated_s, e.provisional);
            if !e.provisional {
                assert!(e.peak_deviation_hz.unwrap() < 3_300.0, "{snr_db} dB: {e:?}");
            }
        }
    }

    /// Multi-tone (speech-like) FM at a given peak deviation.
    fn fm_speechlike(rate: f64, n: usize, dev: f64, ph0: &mut f64, t0: &mut f64) -> Vec<Complex32> {
        let tones = [(400.0, 0.5), (900.0, 0.3), (1_700.0, 0.2)];
        let mut out = Vec::with_capacity(n);
        for _ in 0..n {
            let a: f64 = tones.iter().map(|&(f, w)| w * (2.0 * PI * f * *t0).cos()).sum();
            *t0 += 1.0 / rate;
            *ph0 += 2.0 * PI * (300.0 + dev * a) / rate;
            out.push(Complex32::new(ph0.cos() as f32, ph0.sin() as f32) * 0.1);
        }
        out
    }

    /// Quiet, normal, then one loud second: the held requirement after the
    /// loud second is within 10 % of its Carson; a keying transient (carrier
    /// off, then a 60 ms burst of large deviation as it comes back) does not
    /// raise it.
    /// Robust hold: the loud second (two windows) still counts.
    #[test]
    fn fm_robust_hold_keeps_a_loud_second() {
        let rate = 62_500.0;
        let (mut ph, mut t, mut seed) = (0.0, 0.0, 0x1234_5678_9ABC_DEF1u64);
        let sigma = (0.01 / 100.0 * rate / 12_500.0 / 2.0f64).sqrt();
        let mut w = WidthTracker::new(rate, WidthKind::Fm, 300.0);
        w.set_robust_hold(true);
        for (secs, dev) in [(1.0, 500.0), (2.0, 1_500.0), (1.0, 3_000.0), (1.0, 1_500.0)] {
            let mut x = fm_speechlike(rate, (secs * rate) as usize, dev, &mut ph, &mut t);
            noisy(&mut x, sigma, &mut seed);
            w.push(&x);
        }
        let e = w.estimate();
        let carson = 2.0 * (3_000.0 + 1_700.0);
        let held = e.required_hz.unwrap() as f64 * FILTER_FLAT_FRACTION;
        let devs = w.window_deviations();
        let mut sorted = devs.to_vec();
        sorted.sort_by(|a, b| b.total_cmp(a));
        println!("{e:?} windows {devs:?}");
        assert!((held - carson).abs() <= 0.15 * carson, "held occupied {held} vs Carson {carson}: {e:?}");
        // The figure is the second-largest window, never the largest alone.
        assert!(e.peak_deviation_hz.unwrap() <= sorted[1] + 1.0, "{e:?} {sorted:?}");
    }

    #[test]
    fn fm_held_maximum_and_transients() {
        let rate = 62_500.0;
        let (mut ph, mut t, mut seed) = (0.0, 0.0, 0x1234_5678_9ABC_DEF1u64);
        let sigma = (0.01 / 100.0 * rate / 12_500.0 / 2.0f64).sqrt();
        let mut w = WidthTracker::new(rate, WidthKind::Fm, 300.0);
        for (secs, dev) in [(1.0, 500.0), (2.0, 1_500.0), (1.0, 3_000.0), (1.0, 1_500.0)] {
            let mut x = fm_speechlike(rate, (secs * rate) as usize, dev, &mut ph, &mut t);
            noisy(&mut x, sigma, &mut seed);
            w.push(&x);
        }
        let e = w.estimate();
        let carson = 2.0 * (3_000.0 + 1_700.0);
        println!("{e:?}");
        assert!(!e.provisional, "{e:?}");
        let held = e.required_hz.unwrap() as f64 * FILTER_FLAT_FRACTION;
        assert!((held - carson).abs() <= 0.1 * carson, "held occupied {held} vs Carson {carson}: {e:?}");
        assert!(e.whole_span_required_hz.unwrap() < e.required_hz.unwrap(), "{e:?}");
        // Key-down: noise only; key-up with a burst of 8 kHz deviation.
        let mut gap = vec![Complex32::new(0.0, 0.0); (0.5 * rate) as usize];
        noisy(&mut gap, sigma, &mut seed);
        w.push(&gap);
        let mut burst = fm(rate, (0.06 * rate) as usize, 8_000.0, 300.0, 300.0, &mut ph);
        noisy(&mut burst, sigma, &mut seed);
        w.push(&burst);
        let mut quiet = fm_speechlike(rate, rate as usize, 800.0, &mut ph, &mut t);
        noisy(&mut quiet, sigma, &mut seed);
        w.push(&quiet);
        let e2 = w.estimate();
        assert_eq!(e2.required_hz, e.required_hz, "{e2:?}");
    }

    /// Our station falls silent and the neighbour 12.5 kHz below transmits
    /// (board: 173.761 and 173.7488 MHz): the neighbour is not our station
    /// mistuned, the requirement does not move. Nor does a tracker started
    /// while only the neighbour is on the air produce a figure.
    #[test]
    fn fm_neighbour_channel_is_not_ours() {
        let rate = 62_500.0;
        let sigma = (0.01 / 100.0 * rate / 12_500.0 / 2.0f64).sqrt();
        let shifted = |x: Vec<Complex32>, hz: f64| -> Vec<Complex32> {
            x.into_iter()
                .enumerate()
                .map(|(i, v)| {
                    let a = 2.0 * PI * hz * i as f64 / rate;
                    v * Complex32::new(a.cos() as f32, a.sin() as f32)
                })
                .collect()
        };
        let (mut ph, mut t, mut seed) = (0.0, 0.0, 0x0BAD_5EED_1234_5678u64);
        let mut w = WidthTracker::new(rate, WidthKind::Fm, 300.0);
        let mut ours = fm_speechlike(rate, (4.0 * rate) as usize, 2_000.0, &mut ph, &mut t);
        noisy(&mut ours, sigma, &mut seed);
        w.push(&ours);
        let e = w.estimate();
        assert!(!e.provisional, "{e:?}");
        let mut gap = vec![Complex32::new(0.0, 0.0); (0.5 * rate) as usize];
        noisy(&mut gap, sigma, &mut seed);
        w.push(&gap);
        let mut other = shifted(fm_speechlike(rate, (6.0 * rate) as usize, 2_500.0, &mut ph, &mut t), -12_500.0);
        noisy(&mut other, sigma, &mut seed);
        w.push(&other);
        let e2 = w.estimate();
        println!("{e:?}\n{e2:?}");
        assert_eq!(e2.required_hz, e.required_hz, "{e2:?}");
        assert!(e2.carrier_offset_hz.unwrap().abs() < 1_000.0, "{e2:?}");
        assert!(w.seconds_without_carrier() > 5.0, "the neighbour is not a carrier of ours");

        let mut w = WidthTracker::new(rate, WidthKind::Fm, 300.0);
        let mut other = shifted(fm_speechlike(rate, (6.0 * rate) as usize, 2_500.0, &mut ph, &mut t), -12_500.0);
        noisy(&mut other, sigma, &mut seed);
        w.push(&other);
        let e3 = w.estimate();
        assert!(e3.provisional && e3.required_hz.is_none(), "{e3:?}");
    }

    /// A station 3.7 kHz off the centre of a 12.5 kHz channel (a 5 kHz
    /// tuning step on a 12.5 kHz raster plus crystal error) is ours: the
    /// width leaves provisional and the offset is reported; without a
    /// channel width (3 kHz) it is not.
    #[test]
    fn fm_station_3_7_khz_off_is_tracked() {
        let rate = 62_500.0;
        let sigma = (0.01 / 100.0 * rate / 12_500.0 / 2.0f64).sqrt();
        for (width, tracked) in [(12_500.0, true), (0.0, false)] {
            let (mut ph, mut t, mut seed) = (0.0, 0.0, 0x5EED_0F0F_1234_9876u64);
            let mut w = WidthTracker::new(rate, WidthKind::Fm, 0.0);
            w.set_channel_width(width);
            // fm_speechlike's carrier sits at +300 Hz: shifted to +3.7 kHz.
            let x: Vec<Complex32> = fm_speechlike(rate, (4.0 * rate) as usize, 2_000.0, &mut ph, &mut t)
                .into_iter()
                .enumerate()
                .map(|(i, v)| {
                    let a = 2.0 * PI * 3_400.0 * i as f64 / rate;
                    v * Complex32::new(a.cos() as f32, a.sin() as f32)
                })
                .collect();
            let mut x = x;
            noisy(&mut x, sigma, &mut seed);
            w.push(&x);
            let e = w.estimate();
            println!("width {width}: {e:?}");
            if tracked {
                assert!(!e.provisional, "{e:?}");
                assert!((e.carrier_offset_hz.unwrap() - 3_700.0).abs() < 300.0, "{e:?}");
                assert!(w.seconds_without_carrier() < 0.1);
            } else {
                assert!(e.provisional, "{e:?}");
            }
        }
    }

    #[test]
    fn fm_tone_carson() {
        let rate = 62_500.0;
        let mut ph = 0.0;
        let mut w = WidthTracker::new(rate, WidthKind::Fm, 1_000.0);
        w.push(&fm(rate, (3.0 * rate) as usize, 2_500.0, 1_000.0, 1_000.0, &mut ph));
        let e = w.estimate();
        let carson = 2.0 * (2_500.0 + 1_000.0);
        assert!(!e.provisional, "{e:?}");
        let occ = e.occupied_hz.unwrap() as f64;
        assert!((occ - carson).abs() <= 0.1 * carson, "{e:?}");
    }
}
