//! Channel filter, demodulators, signal level and squelch. Everything here
//! runs at the channel rate (<= 400 kHz).

use crate::noisesq::NoiseSquelch;
use crate::width::{WidthKind, WidthTracker};
use crate::fir::{kaiser_taps, lowpass, FirStage};
use num_complex::Complex32;
use std::f64::consts::PI;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Mode {
    Wfm,
    Nfm,
    Am,
    Usb,
    Lsb,
}

impl Mode {
    pub const ALL: [Mode; 5] = [Mode::Wfm, Mode::Nfm, Mode::Am, Mode::Usb, Mode::Lsb];

    /// Default channel bandwidth in Hz (for USB/LSB: upper audio edge).
    pub fn default_bandwidth(self) -> f32 {
        match self {
            Mode::Wfm => 180_000.0,
            Mode::Nfm => 12_500.0,
            Mode::Am => 10_000.0,
            Mode::Usb | Mode::Lsb => 2_800.0,
        }
    }

    /// Wide modes run the channel at ~250 kHz, the others at ~48 kHz.
    pub fn is_wide(self) -> bool {
        matches!(self, Mode::Wfm)
    }

    pub(crate) fn index(self) -> usize {
        self as usize
    }

    /// Allowed bandwidth range at a given channel rate.
    pub fn bandwidth_range(self, channel_rate: f64) -> (f32, f32) {
        let r = channel_rate as f32;
        match self {
            Mode::Wfm => (30_000.0, 0.8 * r),
            Mode::Nfm => (3_000.0, 0.8 * r),
            Mode::Am => (2_000.0, 0.8 * r),
            Mode::Usb | Mode::Lsb => (500.0, (0.4 * r).min(6_000.0)),
        }
    }
}

const CHAN_ATTEN_DB: f64 = 60.0;
const CHUNK: usize = 4096;
/// WFM de-emphasis time constant (Europe).
const WFM_DEEMPH_S: f64 = 50e-6;
const WFM_DEVIATION: f64 = 75_000.0;
/// NFM reference deviation (full scale): the former 0.2 x width at the
/// default 12.5 kHz, now independent of the width.
const NFM_REF_DEVIATION: f64 = 2_500.0;
/// The reference follows a station only above this multiple of the default
/// (a 2.5 kHz station keeps today's level; measurement scatter is ~5 %).
const DEV_DEADBAND: f64 = 1.15;
const NFM_MAX_REF_DEVIATION: f64 = 7_500.0;
/// Gain ramp time constant, s.
const FM_GAIN_RAMP_S: f64 = 0.3;
/// Without carrier this long, the next station starts at the default gain.
const DEV_RESET_S: f64 = 1.0;
/// Samples between reference updates.
const DEV_GRID: usize = 1_024;
/// NFM audio band (voice).
const NFM_AUDIO_TOP_HZ: f64 = 3_400.0;
const NFM_AUDIO_LOW_HZ: f64 = 300.0;
/// NFM de-emphasis: one pole here, -6 dB/octave above (land-mobile voice is
/// pre-emphasised +6 dB/octave over 300-3000 Hz, TIA-603 / EN 300 086);
/// unity gain at NFM_DEEMPH_REF_HZ.
const NFM_DEEMPH_HZ: f64 = 300.0;
const NFM_DEEMPH_REF_HZ: f64 = 1_000.0;
/// FM click (phase slip) canceller: the discriminator's phase minus a
/// smoothed copy of it; a step past +-pi there is a 2 pi slip of threshold
/// noise, and 2 pi is taken back from the output (the click's whole area,
/// in one sample). The smoothing pole follows the channel width (2 kHz in a
/// 12.5 kHz channel): a station at the full deviation of its channel swings
/// the same 1.25 rad there whatever the width. The carrier's own offset (a
/// tuning error of a few kHz would add a constant to that swing) is taken
/// out first, with a slow average of the discriminator output.
const SLIP_SMOOTH_PER_WIDTH: f64 = 0.16;
const SLIP_OFFSET_HZ: f64 = 8.0;
/// SSB low audio edge.
const SSB_LOW_HZ: f64 = 100.0;
/// Level / squelch power averaging time constant.
const LEVEL_TAU_S: f64 = 0.02;
const SQUELCH_HYST_DB: f32 = 3.0;
const SQUELCH_RAMP_S: f64 = 0.005;
/// AM carrier (DC) tracker.
const AM_TAU_S: f64 = 0.025;
/// Fast envelope that catches carrier onsets and releases (no thump).
const AM_FAST_TAU_S: f64 = 0.002;
/// After a carrier step: muted while the fast envelope settles, then faded in.
const AM_STEP_S: f64 = 0.01;
/// Audio delay that lets a step be detected before it is heard.
const AM_LOOKAHEAD_S: f64 = 0.004;
/// Gain is capped so that noise alone (mean envelope `n`) is normalised to
/// `n * NOISE_HEADROOM` at most: noise-only output ~-18 dBFS RMS, ~15 dB
/// under a fully modulated tone.
const NOISE_HEADROOM: f32 = 4.0;
/// Same cap for the SSB AGC (it normalises to its envelope peak).
const SSB_NOISE_HEADROOM: f32 = 8.0;
/// The noise density is measured outside the channel filter (input power
/// minus channel power, over the rest of the band, assumed to be this
/// fraction of the channel rate after the DDC's own roll-off), so a carrier
/// that never drops does not become the noise reference.
const NOISE_BAND_FRACTION: f64 = 0.8;
/// Averaging of that density, and how fast its minimum may rise (dB/s)
/// after the first 0.3 s (adjacent-channel traffic is ignored, a gain
/// change is followed within seconds).
const NOISE_AVG_TAU_S: f64 = 0.3;
const NOISE_RISE_DB_S: f64 = 1.0;
/// Samples per noise-estimate update.
const NOISE_BLOCK: usize = 2048;
const AGC_DECAY_TAU_S: f64 = 0.5;
/// Lowest envelope the SSB AGC normalizes to (-100 dBFS): limits noise gain.
const AGC_FLOOR: f32 = 1e-5;
const DC_BLOCK_HZ: f64 = 20.0;

/// What the squelch listens to.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Default)]
pub enum SquelchKind {
    /// The channel power against a threshold in dBFS (every mode).
    #[default]
    Level,
    /// NFM only: the discriminator's noise above the voice band, which a
    /// carrier quiets (`crate::noisesq`); no threshold, independent of the
    /// gain. In the other modes the level squelch is used.
    Noise,
}

/// Squelch transitions remembered between two `take_squelch_events` calls.
const SQ_EVENTS: usize = 32;

pub struct Demodulator {
    mode: Mode,
    rate: f64,
    bandwidth: f32,
    chan: FirStage,
    /// Channel filter delay (samples), the same for every width: that of
    /// the longest filter of the mode (its narrowest width).
    chan_delay: usize,
    filt: Vec<f32>,
    // FM
    prev: (f32, f32),
    fm_gain: f32,
    /// NFM: gain the ramp moves towards, its rate, the reference deviation
    /// behind it, and the station's deviation tracker (see `update_fm_reference`).
    fm_gain_target: f32,
    /// NFM audio high-pass (2nd-order Butterworth): coefficients, state.
    hp_coef: (f32, f32, f32, f32, f32),
    hp_state: [f32; 4],
    fm_gain_a: f32,
    fm_ref: f64,
    dev: WidthTracker,
    dev_count: usize,
    deemph: f32,
    deemph_a: f32,
    /// NFM de-emphasis: on, pole state and coefficient, gain; the second
    /// high-pass section that keeps sub-audible tones out with it.
    nfm_deemph: bool,
    nde: f32,
    nde_a: f32,
    nde_gain: f32,
    hp2_state: [f32; 4],
    /// Phase-slip canceller: on, phase minus its smoothed copy, smoothing
    /// factor; slips seen (diagnostics, counted also while off).
    declick: bool,
    slip_d: f32,
    slip_keep: f32,
    slip_mean: f32,
    slip_mean_a: f32,
    pub clicks: u64,
    dc_x1: f32,
    dc_y1: f32,
    dc_r: f32,
    // AM
    am_avg: f32,
    am_a: f32,
    am_fast: f32,
    am_fast_a: f32,
    /// Carrier step handling: samples left following the fast envelope,
    /// their count, and the fade-in gain that follows.
    am_step_left: u32,
    am_step_len: u32,
    am_ramp: f32,
    am_ramp_step: f32,
    am_delay: Vec<f32>,
    am_delay_pos: usize,
    /// Mean envelope of noise alone in the channel (0 = unknown).
    noise_env: f32,
    /// Out-of-channel noise density: smoothed, and its tracked minimum.
    noise_avg: f64,
    noise_min: f64,
    /// Channel-rate samples seen by the noise estimator.
    samples: u64,
    /// Input power, channel power and samples since the last update.
    noise_acc: (f64, f64, usize),
    // SSB
    agc_peak: f32,
    agc_decay: f32,
    // Level / squelch
    pwr: f32,
    pwr_a: f32,
    squelch: Option<(f32, f32)>,
    /// Threshold and hysteresis as set (dBFS, dB).
    sq_db: Option<f32>,
    sq_hyst: f32,
    sq_open: bool,
    /// The squelch does not close (Auto's gain visits: the level jumps).
    sq_hold: bool,
    /// Hang time of the level squelch (samples under the closing level
    /// before it closes; 0 = at once) and what is left of it.
    sq_hang: u32,
    sq_hang_left: u32,
    sq_gain: f32,
    sq_step: f32,
    /// Squelch type chosen; the noise squelch runs only when it is chosen,
    /// the mode is NFM and the squelch is on (`nsq_on`).
    sq_kind: SquelchKind,
    pub(crate) nsq: NoiseSquelch,
    nsq_on: bool,
    /// Channel samples demodulated, and the squelch transitions since the
    /// last `take_squelch_events` (sample index, open), for test runs.
    sq_samples: u64,
    sq_events: [(u64, bool); SQ_EVENTS],
    sq_events_n: usize,
}

impl Demodulator {
    pub fn new(mode: Mode, channel_rate: f64, bandwidth: f32) -> Self {
        let rate = channel_rate;
        let a = |tau: f64| (1.0 - (-1.0 / (rate * tau)).exp()) as f32;
        let mut d = Demodulator {
            mode,
            rate,
            bandwidth: 0.0,
            chan: FirStage::new(1, CHUNK),
            chan_delay: {
                let (lo, _) = mode.bandwidth_range(rate);
                (channel_taps(mode, rate, lo as f64).0.len() - 1) / 2
            },
            filt: Vec::with_capacity(2 * CHUNK),
            prev: (0.0, 0.0),
            fm_gain: 0.0,
            fm_gain_target: 0.0,
            hp_coef: {
                let k = (PI * NFM_AUDIO_LOW_HZ / rate).tan();
                let q = std::f64::consts::FRAC_1_SQRT_2;
                let norm = 1.0 / (1.0 + k / q + k * k);
                (norm as f32, (-2.0 * norm) as f32, norm as f32, (2.0 * (k * k - 1.0) * norm) as f32, ((1.0 - k / q + k * k) * norm) as f32)
            },
            hp_state: [0.0; 4],
            fm_gain_a: (1.0 / (rate * FM_GAIN_RAMP_S)) as f32,
            fm_ref: NFM_REF_DEVIATION,
            dev: WidthTracker::new(rate, WidthKind::Fm, 0.0),
            dev_count: 0,
            deemph: 0.0,
            deemph_a: a(WFM_DEEMPH_S),
            nfm_deemph: true,
            nde: 0.0,
            nde_a: (1.0 - (-2.0 * PI * NFM_DEEMPH_HZ / rate).exp()) as f32,
            nde_gain: {
                // 1 / |a / (1 - (1 - a) e^-jw)| at the reference frequency.
                let a = 1.0 - (-2.0 * PI * NFM_DEEMPH_HZ / rate).exp();
                let w = 2.0 * PI * NFM_DEEMPH_REF_HZ / rate;
                let (re, im) = (1.0 - (1.0 - a) * w.cos(), (1.0 - a) * w.sin());
                ((re * re + im * im).sqrt() / a) as f32
            },
            hp2_state: [0.0; 4],
            declick: true,
            slip_d: 0.0,
            slip_keep: 0.0,
            slip_mean: 0.0,
            slip_mean_a: (1.0 - (-2.0 * PI * SLIP_OFFSET_HZ / rate).exp()) as f32,
            clicks: 0,
            dc_x1: 0.0,
            dc_y1: 0.0,
            dc_r: (-2.0 * PI * DC_BLOCK_HZ / rate).exp() as f32,
            am_avg: 0.0,
            am_a: a(AM_TAU_S),
            am_fast: 0.0,
            am_fast_a: a(AM_FAST_TAU_S),
            am_step_left: 0,
            am_step_len: (rate * AM_STEP_S) as u32,
            am_ramp: 1.0,
            am_ramp_step: (1.0 / (rate * AM_STEP_S)) as f32,
            am_delay: if mode == Mode::Am { vec![0.0; (rate * AM_LOOKAHEAD_S) as usize] } else { Vec::new() },
            am_delay_pos: 0,
            noise_env: 0.0,
            noise_avg: 0.0,
            noise_min: 0.0,
            samples: 0,
            noise_acc: (0.0, 0.0, 0),
            agc_peak: 0.0,
            agc_decay: (-1.0 / (rate * AGC_DECAY_TAU_S)).exp() as f32,
            pwr: 0.0,
            pwr_a: a(LEVEL_TAU_S),
            squelch: None,
            sq_db: None,
            sq_hyst: SQUELCH_HYST_DB,
            sq_open: true,
            sq_hold: false,
            sq_hang: 0,
            sq_hang_left: 0,
            sq_gain: 1.0,
            sq_step: (1.0 / (rate * SQUELCH_RAMP_S)) as f32,
            sq_kind: SquelchKind::Level,
            nsq: NoiseSquelch::new(rate),
            nsq_on: false,
            sq_samples: 0,
            sq_events: [(0, false); SQ_EVENTS],
            sq_events_n: 0,
        };
        d.set_bandwidth(bandwidth);
        d
    }

    pub fn mode(&self) -> Mode {
        self.mode
    }

    pub fn bandwidth(&self) -> f32 {
        self.bandwidth
    }

    pub fn channel_taps(&self) -> usize {
        self.chan.taps()
    }

    /// Sets the channel filter width (clamped to the mode's range). For
    /// USB/LSB the passband is 100 Hz .. `hz` on the selected side.
    pub fn set_bandwidth(&mut self, hz: f32) {
        let (lo, hi) = self.mode.bandwidth_range(self.rate);
        let bw = hz.clamp(lo, hi);
        self.bandwidth = bw;
        // The deviation tracker works in this channel.
        self.dev.set_channel_width(bw as f64);
        self.slip_keep = (-2.0 * PI * SLIP_SMOOTH_PER_WIDTH * bw as f64 / self.rate).exp() as f32;
        // The noise squelch's reference is measured again before the next block.
        self.nsq.dirty = true;
        // Click-free while running: the filter keeps its input history (long
        // enough for the longest filter of the mode) and the total delay is
        // the same for every width (an integer lag inside the filter makes up
        // the difference); the demodulator state is not touched.
        let (h, omega) = channel_taps(self.mode, self.rate, bw as f64);
        let lag = self.chan_delay.saturating_sub((h.len() - 1) / 2);
        self.chan.set_lag(lag, 2 * self.chan_delay + 64);
        match omega {
            Some(w) => self.chan.set_shifted_taps(&h, w),
            None => self.chan.set_real_taps(&h),
        }
        // FM audio gain: fixed for NFM (the reference deviation of a 12.5 kHz
        // channel), so the loudness does not move with the width; the output
        // is soft-limited for stations that deviate more.
        if self.mode == Mode::Wfm {
            self.fm_gain = (self.rate / (2.0 * PI * WFM_DEVIATION)) as f32;
        } else if self.fm_gain == 0.0 {
            // NFM: set once; afterwards it follows the station, not the width.
            self.fm_gain = self.fm_gain_for(self.fm_ref);
            self.fm_gain_target = self.fm_gain;
        }
    }

    fn fm_gain_for(&self, dev: f64) -> f32 {
        (self.rate / (2.0 * PI * dev)) as f32
    }

    /// NFM: the reference deviation (full scale) follows the station: its
    /// held peak deviation (`WidthTracker`, loud windows only, no keying
    /// transients, no noise without carrier) once it exceeds the default
    /// 2.5 kHz by 15 %, up to 7.5 kHz. It only ever goes up (the gain only
    /// down) while the station lasts, ramped over ~0.3 s; it returns to the
    /// default after 1 s without carrier, on a retune or a mode change.
    fn update_fm_reference(&mut self) {
        if self.dev.seconds_without_carrier() > DEV_RESET_S && self.fm_ref > NFM_REF_DEVIATION {
            self.reset_deviation();
            return;
        }
        let e = self.dev.estimate();
        if let (Some(_), Some(d)) = (e.raised_at_s, e.peak_deviation_hz) {
            let d = d as f64;
            if d > DEV_DEADBAND * NFM_REF_DEVIATION {
                let r = d.min(NFM_MAX_REF_DEVIATION);
                if r > self.fm_ref {
                    self.fm_ref = r;
                    self.fm_gain_target = self.fm_gain_for(r);
                }
            }
        }
    }

    /// NFM voice de-emphasis and FM click suppressor (NFM only; WFM has
    /// its own fixed de-emphasis).
    pub fn set_fm_options(&mut self, deemphasis: bool, declick: bool) {
        self.nfm_deemph = deemphasis;
        self.declick = declick;
    }

    /// Forgets the station's deviation (retune): back to the default gain.
    pub fn reset_deviation(&mut self) {
        self.dev.reset();
        self.fm_ref = NFM_REF_DEVIATION;
        self.fm_gain_target = self.fm_gain_for(NFM_REF_DEVIATION);
    }

    /// Squelch on (`Some`) or off; the value is the threshold of the level
    /// squelch on the channel power in dBFS (unused by the noise squelch).
    pub fn set_squelch(&mut self, dbfs: Option<f32>) {
        let was_noise = self.nsq_on;
        self.set_level_squelch(dbfs);
        self.nsq_on = self.sq_kind == SquelchKind::Noise && self.mode == Mode::Nfm && dbfs.is_some();
        if self.nsq_on && !was_noise {
            self.start_noise_squelch();
        }
    }

    /// Chooses the squelch type (see `SquelchKind`); the noise squelch
    /// applies in NFM only, the level squelch elsewhere.
    pub fn set_squelch_kind(&mut self, kind: SquelchKind) {
        if kind != self.sq_kind {
            self.sq_kind = kind;
            // Level: back to the level state exactly as `set_squelch` sets it.
            self.nsq_on = false;
            self.set_squelch(self.sq_db);
        }
    }

    pub fn squelch_kind(&self) -> SquelchKind {
        self.sq_kind
    }

    /// The noise squelch is the one running (NFM, chosen, squelch on).
    pub fn noise_squelch_active(&self) -> bool {
        self.nsq_on
    }

    /// Noise squelch: band power of noise alone (the reference, rad^2) and
    /// the present band power relative to it, dB (diagnostics).
    pub fn noise_squelch_reading(&self) -> (f32, f32) {
        (self.nsq.reference(), self.nsq.ratio_db())
    }

    /// The noise squelch starts closed, from noise alone.
    fn start_noise_squelch(&mut self) {
        self.sq_open = false;
        self.nsq.reset();
        if self.pwr == 0.0 {
            self.sq_gain = 0.0;
        }
    }

    /// Measures the noise squelch's reference for the present width (see
    /// `NoiseSquelch::calibrate`): once after a change, not per sample.
    fn calibrate_noise_squelch(&mut self) {
        let (taps, _) = channel_taps(self.mode, self.rate, self.bandwidth as f64);
        let open = self.sq_open;
        self.nsq.calibrate(&taps, self.bandwidth as f64, open);
    }

    /// Calls `f(sample index, open)` for every squelch transition since the
    /// last call (at most the latest 32), sample indices counted in channel
    /// samples since this demodulator was made (see `channel_samples`).
    pub fn take_squelch_events(&mut self, mut f: impl FnMut(u64, bool)) {
        for &(i, o) in &self.sq_events[..self.sq_events_n] {
            f(i, o);
        }
        self.sq_events_n = 0;
    }

    /// Channel samples demodulated since this demodulator was made.
    pub fn channel_samples(&self) -> u64 {
        self.sq_samples
    }

    fn set_level_squelch(&mut self, dbfs: Option<f32>) {
        let lin = |db: f32| 10f32.powf(db / 10.0);
        self.sq_db = dbfs;
        let h = self.sq_hyst;
        self.squelch = dbfs.map(|t| (lin(t), lin(t - h)));
        match self.squelch {
            None => self.sq_open = true,
            Some((open, _)) => {
                self.sq_open = self.pwr > open;
                if self.pwr == 0.0 {
                    // Nothing received yet: start closed instead of ramping down.
                    self.sq_gain = 0.0;
                }
            }
        }
    }

    /// Squelch hysteresis (the squelch closes this far under the
    /// threshold), dB; 3 dB by default, clamped to 0.5..=6.
    pub fn set_squelch_hysteresis(&mut self, db: f32) {
        self.sq_hyst = if db.is_finite() { db.clamp(0.5, 6.0) } else { SQUELCH_HYST_DB };
        if let Some(t) = self.sq_db {
            let lin = |db: f32| 10f32.powf(db / 10.0);
            self.squelch = Some((lin(t), lin(t - self.sq_hyst)));
        }
    }

    /// Moves the level squelch's threshold (dBFS) without touching its
    /// state (open or closed, hang): the automatic threshold follows the
    /// noise. Nothing happens while the squelch is off.
    pub fn set_level_threshold(&mut self, dbfs: f32) {
        if self.squelch.is_some() && self.sq_db != Some(dbfs) {
            let lin = |db: f32| 10f32.powf(db / 10.0);
            self.sq_db = Some(dbfs);
            self.squelch = Some((lin(dbfs), lin(dbfs - self.sq_hyst)));
        }
    }

    /// Hang time of the level squelch, s: it closes only after the level has
    /// stayed under the closing level this long (0 = at once, the default).
    pub fn set_squelch_hang(&mut self, seconds: f64) {
        self.sq_hang = (seconds.max(0.0) * self.rate) as u32;
        self.sq_hang_left = self.sq_hang;
    }

    /// While `hold`, an open squelch does not close (Auto's gain visits: the
    /// level jumps with the gain); a closed one still opens on the level, or
    /// a visit begun with it closed would keep a station muted.
    pub fn hold_squelch(&mut self, hold: bool) {
        self.sq_hold = hold;
    }

    pub fn squelch_open(&self) -> bool {
        self.sq_open
    }

    /// Smoothed channel power (after the channel filter), dBFS.
    pub fn level_dbfs(&self) -> f32 {
        10.0 * self.pwr.max(1e-20).log10()
    }

    /// Cut-off the audio resampler should apply for this mode.
    pub fn audio_cutoff(&self) -> f64 {
        match self.mode {
            Mode::Wfm => 15_000.0,
            // Narrow FM is voice: nothing useful above ~3.4 kHz, and FM
            // noise rises with frequency (a wider channel would add it).
            // Fixed, so a width change needs no change of the audio filter.
            Mode::Nfm => NFM_AUDIO_TOP_HZ,
            Mode::Am => (self.bandwidth as f64 / 2.0).max(2_000.0),
            Mode::Usb | Mode::Lsb => self.bandwidth as f64 + 200.0,
        }
    }

    /// Demodulates `input` (channel-rate baseband) and appends audio at the
    /// channel rate to `audio`.
    pub fn process(&mut self, input: &[Complex32], audio: &mut Vec<f32>) {
        if self.nsq_on && self.nsq.dirty {
            self.calibrate_noise_squelch();
        }
        for blk in input.chunks(CHUNK) {
            self.filt.clear();
            self.chan.process_complex(blk, &mut self.filt);
            audio.reserve(self.filt.len() / 2);
            let mut filt = std::mem::take(&mut self.filt);
            match self.mode {
                Mode::Wfm => self.run(&filt, audio, Self::fm),
                Mode::Nfm => {
                    // The station's deviation is tracked on the channel input
                    // and the reference updated on a fixed grid of samples
                    // (independent of how the input is cut).
                    let mut k = 0;
                    while k < blk.len() {
                        let take = (DEV_GRID - self.dev_count).min(blk.len() - k);
                        self.run(&filt[2 * k..2 * (k + take)], audio, Self::fm);
                        self.dev.push(&blk[k..k + take]);
                        self.dev_count += take;
                        if self.dev_count == DEV_GRID {
                            self.dev_count = 0;
                            self.update_fm_reference();
                        }
                        k += take;
                    }
                }
                _ => {
                    // The noise estimate is updated on a fixed grid of
                    // NOISE_BLOCK samples (independent of how the input is
                    // cut), after demodulating the samples before each update.
                    let mut k = 0;
                    while k < blk.len() {
                        let take = (NOISE_BLOCK - self.noise_acc.2).min(blk.len() - k);
                        let piece = &filt[2 * k..2 * (k + take)];
                        if self.mode == Mode::Am {
                            self.run(piece, audio, Self::am);
                        } else {
                            self.run(piece, audio, Self::ssb);
                        }
                        self.accumulate_noise(&blk[k..k + take], piece);
                        k += take;
                    }
                }
            }
            filt.clear();
            self.filt = filt;
        }
    }

    #[inline(always)]
    fn run<F: Fn(&mut Self, f32, f32) -> f32>(&mut self, filt: &[f32], audio: &mut Vec<f32>, demod: F) {
        let mut last = self.sq_open;
        for (i, p) in filt.as_chunks::<2>().0.iter().enumerate() {
            let (re, im) = (p[0], p[1]);
            self.pwr += self.pwr_a * (re * re + im * im - self.pwr);
            let target = match self.squelch {
                // The noise squelch decides in `fm` (one sample earlier).
                _ if self.nsq_on => {
                    if self.sq_open {
                        1.0
                    } else {
                        0.0
                    }
                }
                None => 1.0,
                Some((open, close)) => {
                    if self.sq_open {
                        // Held: a visit at a lower gain must not close it.
                        if self.pwr < close && !self.sq_hold {
                            if self.sq_hang_left == 0 {
                                self.sq_open = false;
                            } else {
                                self.sq_hang_left -= 1;
                            }
                        } else if self.pwr > open {
                            // Between the two levels the hang only pauses (a
                            // noise peak over the closing level must not restart it).
                            self.sq_hang_left = self.sq_hang;
                        }
                    } else if self.pwr > open {
                        self.sq_open = true;
                        self.sq_hang_left = self.sq_hang;
                    }
                    if self.sq_open {
                        1.0
                    } else {
                        0.0
                    }
                }
            };
            if self.sq_gain < target {
                self.sq_gain = (self.sq_gain + self.sq_step).min(target);
            } else if self.sq_gain > target {
                self.sq_gain = (self.sq_gain - self.sq_step).max(target);
            }
            let v = demod(self, re, im);
            audio.push(v * self.sq_gain);
            if self.sq_open != last {
                last = self.sq_open;
                self.log_squelch(self.sq_samples + i as u64, last);
            }
        }
        self.sq_samples += (filt.len() / 2) as u64;
    }

    #[cold]
    fn log_squelch(&mut self, at: u64, open: bool) {
        if self.sq_events_n == SQ_EVENTS {
            self.sq_events.copy_within(1.., 0);
            self.sq_events_n -= 1;
        }
        self.sq_events[self.sq_events_n] = (at, open);
        self.sq_events_n += 1;
    }

    #[inline(always)]
    fn dc_block(&mut self, x: f32) -> f32 {
        let y = x - self.dc_x1 + self.dc_r * self.dc_y1;
        self.dc_x1 = x;
        self.dc_y1 = y;
        y
    }

    #[inline(always)]
    fn fm(&mut self, re: f32, im: f32) -> f32 {
        let (pr, pi) = self.prev;
        self.prev = (re, im);
        // x[n] * conj(x[n-1])
        let dr = re * pr + im * pi;
        let di = im * pr - re * pi;
        if self.fm_gain != self.fm_gain_target {
            // Ramp towards the target (~0.3 s), no step.
            self.fm_gain += (self.fm_gain_target - self.fm_gain) * self.fm_gain_a;
            if (self.fm_gain - self.fm_gain_target).abs() < 1e-6 * self.fm_gain_target {
                self.fm_gain = self.fm_gain_target;
            }
        }
        let raw = fast_atan2(di, dr);
        if self.mode == Mode::Wfm {
            let v = raw * self.fm_gain;
            self.deemph += self.deemph_a * (v - self.deemph);
            return self.dc_block(self.deemph);
        }
        if self.nsq_on {
            // Noise squelch: on the discriminator itself, clicks included.
            self.sq_open = self.nsq.step(raw, self.sq_open, self.sq_hold, self.pwr > 1e-20);
        }
        // NFM: 2 pi phase slips (the clicks of FM threshold noise), found on
        // the phase against a smoothed copy; taken out if enabled.
        let mut raw = raw;
        self.slip_mean += self.slip_mean_a * (raw - self.slip_mean);
        self.slip_d += raw - self.slip_mean;
        let tau = 2.0 * PI as f32;
        if self.slip_d.abs() > PI as f32 {
            let k = tau.copysign(self.slip_d);
            self.slip_d -= k;
            self.clicks += 1;
            if self.declick {
                raw -= k;
            }
        }
        self.slip_d *= self.slip_keep;
        let v = raw * self.fm_gain;
        // NFM: speech band from 300 Hz (sub-audible tones and hum out), full
        // scale at the reference deviation; more is soft-limited.
        let y = self.dc_block(v);
        let (b0, b1, b2, a1, a2) = self.hp_coef;
        let mut o = b0 * y + b1 * self.hp_state[0] + b2 * self.hp_state[1] - a1 * self.hp_state[2] - a2 * self.hp_state[3];
        self.hp_state = [y, self.hp_state[0], o, self.hp_state[2]];
        if self.nfm_deemph {
            // A second high-pass section (the de-emphasis lifts the low end),
            // then the de-emphasis pole.
            let x = o;
            o = b0 * x + b1 * self.hp2_state[0] + b2 * self.hp2_state[1] - a1 * self.hp2_state[2] - a2 * self.hp2_state[3];
            self.hp2_state = [x, self.hp2_state[0], o, self.hp2_state[2]];
            self.nde += self.nde_a * (o - self.nde);
            o = self.nde * self.nde_gain;
        }
        soft_limit_fm(o)
    }

    /// Updates the in-channel noise reference from one block: the power
    /// outside the channel filter gives the noise density.
    fn accumulate_noise(&mut self, input: &[Complex32], filt: &[f32]) {
        self.noise_acc.0 += input.iter().map(|c| (c.re as f64).powi(2) + (c.im as f64).powi(2)).sum::<f64>();
        self.noise_acc.1 += filt.iter().map(|&v| (v as f64).powi(2)).sum::<f64>();
        self.noise_acc.2 += input.len();
        if self.noise_acc.2 >= NOISE_BLOCK {
            let (p_in, p_f, n) = self.noise_acc;
            self.noise_acc = (0.0, 0.0, 0);
            self.measure_noise(p_in / n as f64, p_f / n as f64, n);
        }
    }

    fn measure_noise(&mut self, p_in: f64, p_f: f64, n: usize) {
        let inside = match self.mode {
            Mode::Usb | Mode::Lsb => self.bandwidth as f64 - SSB_LOW_HZ,
            _ => self.bandwidth as f64,
        };
        let outside = NOISE_BAND_FRACTION * self.rate - inside;
        if outside < 0.2 * self.rate {
            self.noise_env = 0.0;
            return;
        }
        let density = (p_in - p_f) / outside;
        if density <= 0.0 {
            return;
        }
        let settle = (self.rate * NOISE_AVG_TAU_S) as u64;
        self.samples += n as u64;
        if self.samples <= settle || self.noise_avg == 0.0 {
            // Running mean while the average settles.
            let w = n as f64 / self.samples.min(settle).max(n as u64) as f64;
            self.noise_avg += w * (density - self.noise_avg);
            self.noise_min = self.noise_avg;
        } else {
            let a = 1.0 - (-(n as f64) / (self.rate * NOISE_AVG_TAU_S)).exp();
            self.noise_avg += a * (density - self.noise_avg);
            let rise = 10f64.powf(NOISE_RISE_DB_S * n as f64 / self.rate / 10.0);
            self.noise_min = (self.noise_min * rise).min(self.noise_avg);
        }
        // Rayleigh mean of complex noise of power N0 * B.
        self.noise_env = (0.886 * (self.noise_min * inside).sqrt()) as f32;
    }

    #[inline(always)]
    fn am(&mut self, re: f32, im: f32) -> f32 {
        let env = (re * re + im * im).sqrt();
        if self.am_avg == 0.0 {
            self.am_avg = env;
            self.am_fast = env;
        }
        self.am_fast += self.am_fast_a * (env - self.am_fast);
        self.am_avg += self.am_a * (env - self.am_avg);
        // A carrier that appears or disappears is a step, not modulation
        // (speech troughs and peaks do not survive the 2 ms average): the DC
        // estimate follows the fast one while it settles and the output is
        // faded back in, so there is no thump.
        if self.am_fast > 2.0 * self.am_avg || self.am_fast < 0.35 * self.am_avg {
            self.am_step_left = self.am_step_len;
            self.am_ramp = 0.0;
        }
        if self.am_step_left > 0 {
            self.am_step_left -= 1;
            self.am_avg = self.am_fast;
        } else if self.am_ramp < 1.0 {
            self.am_ramp = (self.am_ramp + self.am_ramp_step).min(1.0);
        }
        // Removing the carrier (DC) and dividing by it is the AGC, but never
        // with more gain than would bring noise alone near full scale.
        let reference = self.am_avg.max(NOISE_HEADROOM * self.noise_env).max(1e-9);
        // The envelope is delayed a few ms so the mute starts before the
        // step reaches the output.
        let delayed = if self.am_delay.is_empty() {
            env
        } else {
            let d = std::mem::replace(&mut self.am_delay[self.am_delay_pos], env);
            self.am_delay_pos = (self.am_delay_pos + 1) % self.am_delay.len();
            d
        };
        soft_limit((delayed - self.am_avg) / reference) * self.am_ramp
    }

    #[inline(always)]
    fn ssb(&mut self, re: f32, im: f32) -> f32 {
        let mag = (re * re + im * im).sqrt();
        if mag > self.agc_peak {
            self.agc_peak = mag;
        } else {
            self.agc_peak *= self.agc_decay;
        }
        let reference = self.agc_peak.max(SSB_NOISE_HEADROOM * self.noise_env).max(AGC_FLOOR);
        soft_limit(re * 0.5 / reference)
    }
}

/// Channel filter for `mode` at width `bw`: low-pass taps (odd length, so
/// the delay is a whole number of samples) and, for SSB, the shift (rad/sample).
fn channel_taps(mode: Mode, rate: f64, bw: f64) -> (Vec<f32>, Option<f64>) {
    let odd = |n: usize| n | 1;
    match mode {
        Mode::Usb | Mode::Lsb => {
            let half = (bw - SSB_LOW_HZ) / 2.0;
            let centre = (bw + SSB_LOW_HZ) / 2.0;
            let tw = (0.2 * half).max(300.0);
            let n = odd(kaiser_taps(CHAN_ATTEN_DB, tw / rate));
            let sign = if mode == Mode::Usb { 1.0 } else { -1.0 };
            (lowpass(half / rate, n, CHAN_ATTEN_DB), Some(sign * 2.0 * PI * centre / rate))
        }
        _ => {
            let fc = bw / 2.0;
            let tw = (0.2 * fc).max(200.0);
            let n = odd(kaiser_taps(CHAN_ATTEN_DB, tw / rate));
            (lowpass(fc / rate, n, CHAN_ATTEN_DB), None)
        }
    }
}

/// NFM: linear up to 0.85 (the reference deviation reaches 1.0 and is only
/// slightly rounded), then compressed smoothly towards 0.97: stations that
/// deviate more never reach full scale (the audio resampler adds a few %
/// of overshoot on top).
#[inline(always)]
fn soft_limit_fm(x: f32) -> f32 {
    let a = x.abs();
    if a <= 0.85 {
        x
    } else {
        (0.85 + 0.12 * ((a - 0.85) / 0.12).tanh()).copysign(x)
    }
}

/// Linear up to 0.6, then compressed smoothly towards (never reaching) 1.0.
#[inline(always)]
fn soft_limit(x: f32) -> f32 {
    let a = x.abs();
    if a <= 0.6 {
        x
    } else {
        let y = 0.6 + 0.4 * ((a - 0.6) / 0.4).tanh();
        y.copysign(x)
    }

}

/// `atan2(y, x)` via octant reduction and an 11th-order minimax polynomial
/// (max error ~1e-6 rad), several times faster than libm's. Returns 0 for (0, 0).
#[inline(always)]
pub(crate) fn fast_atan2(y: f32, x: f32) -> f32 {
    use std::f32::consts::{FRAC_PI_2, PI};
    let ax = x.abs();
    let ay = y.abs();
    let mx = ax.max(ay);
    let mn = ax.min(ay);
    let z = if mx > 0.0 { mn / mx } else { 0.0 };
    let z2 = z * z;
    let mut r = z
        * (0.999_977_26
            + z2 * (-0.332_623_47
                + z2 * (0.193_543_46 + z2 * (-0.116_432_87 + z2 * (0.052_653_32 + z2 * -0.011_721_2)))));
    if ay > ax {
        r = FRAC_PI_2 - r;
    }
    if x < 0.0 {
        r = PI - r;
    }
    if y < 0.0 {
        -r
    } else {
        r
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fast_atan2_is_accurate() {
        let mut worst = 0.0f32;
        for i in 0..100_000 {
            let a = i as f32 * 0.000_062_83 - std::f32::consts::PI;
            let (r, s) = (0.37 + (i % 7) as f32, a);
            let (y, x) = (r * s.sin(), r * s.cos());
            worst = worst.max((fast_atan2(y, x) - y.atan2(x)).abs());
        }
        assert!(worst < 2e-5, "worst error {worst}");
        assert_eq!(fast_atan2(0.0, 0.0), 0.0);
    }

    /// Complex white Gaussian noise (xorshift + Box-Muller), RMS `sigma` per component.
    fn noise(n: usize, sigma: f32, seed: u64) -> Vec<Complex32> {
        let mut s = seed | 1;
        let mut u = || {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            ((s >> 11) as f64 + 0.5) / (1u64 << 53) as f64
        };
        (0..n)
            .map(|_| {
                let (a, b) = (u(), u());
                let r = (-2.0 * a.ln()).sqrt() * sigma as f64;
                let t = 2.0 * std::f64::consts::PI * b;
                Complex32::new((r * t.cos()) as f32, (r * t.sin()) as f32)
            })
            .collect()
    }

    fn rms_db(x: &[f32]) -> f32 {
        10.0 * (x.iter().map(|v| v * v).sum::<f32>() / x.len() as f32).log10()
    }

    const RATE: f64 = 62_500.0;

    fn run(d: &mut Demodulator, x: &[Complex32]) -> Vec<f32> {
        let mut out = Vec::new();
        d.process(x, &mut out);
        out
    }

    /// Fully modulated AM tone (1 kHz, m = 0.9) on a carrier `amp`, plus noise.
    fn am_tone(n: usize, amp: f32, sigma: f32, seed: u64) -> Vec<Complex32> {
        let mut x = noise(n, sigma, seed);
        for (i, v) in x.iter_mut().enumerate() {
            let m = 1.0 + 0.9 * (2.0 * std::f32::consts::PI * 1000.0 * i as f32 / RATE as f32).sin();
            v.re += amp * m;
        }
        x
    }

    /// The deviation tracker of an NFM demodulator in a 12.5 kHz channel
    /// follows a station 3.7 kHz off the centre (a 5 kHz tuning step on a
    /// 12.5 kHz raster plus crystal error): it counts as a carrier, its
    /// offset is reported and its width is measured.
    #[test]
    fn nfm_deviation_tracker_follows_a_station_3_7_khz_off() {
        let n = (RATE * 4.0) as usize;
        let mut x = noise(n, 0.001, 77);
        let mut ph = 0.0f64;
        for (i, v) in x.iter_mut().enumerate() {
            let t = i as f64 / RATE;
            let a = 0.5 * (2.0 * std::f64::consts::PI * 400.0 * t).cos() + 0.3 * (2.0 * std::f64::consts::PI * 900.0 * t).cos();
            ph += 2.0 * std::f64::consts::PI * (3_700.0 + 2_000.0 * a) / RATE;
            *v += Complex32::new(ph.cos() as f32, ph.sin() as f32) * 0.1;
        }
        let mut d = Demodulator::new(Mode::Nfm, RATE, 12_500.0);
        run(&mut d, &x);
        let e = d.dev.estimate();
        println!("{e:?}");
        assert!(d.dev.seconds_without_carrier() < 0.1);
        assert!(!e.provisional, "{e:?}");
        assert!((e.carrier_offset_hz.unwrap() - 3_700.0).abs() < 300.0, "{e:?}");
    }

    #[test]
    fn am_noise_alone_is_well_under_a_modulated_carrier() {
        let n = (RATE * 4.0) as usize;
        let mut d = Demodulator::new(Mode::Am, RATE, 8_330.0);
        let a = run(&mut d, &noise(n, 0.001, 3));
        let noise_db = rms_db(&a[n / 2..]);
        let mut d = Demodulator::new(Mode::Am, RATE, 8_330.0);
        let t = run(&mut d, &am_tone(n, 0.05, 0.001, 4));
        let tone_db = rms_db(&t[n / 2..]);
        let clipped = t.iter().filter(|v| v.abs() >= 0.999).count();
        assert!(tone_db - noise_db >= 12.0, "tone {tone_db:.1} dB, noise {noise_db:.1} dB");
        assert_eq!(clipped, 0);
    }

    #[test]
    fn am_onset_and_release_have_no_thump() {
        // 1 s noise, 1 s unmodulated carrier, 1 s noise: no step transient.
        let n = RATE as usize;
        let mut x = noise(3 * n, 0.001, 5);
        for v in &mut x[n..2 * n] {
            v.re += 0.05;
        }
        let mut d = Demodulator::new(Mode::Am, RATE, 8_330.0);
        let a = run(&mut d, &x);
        let peak = |s: &[f32]| s.iter().fold(0f32, |m, v| m.max(v.abs()));
        let base = rms_db(&a[n / 2..n - 1000]);
        let on = 20.0 * peak(&a[n..n + n / 20]).log10();
        let off = 20.0 * peak(&a[2 * n..2 * n + n / 20]).log10();
        assert!(on < base + 15.0 && off < base + 15.0, "base {base:.1} on {on:.1} off {off:.1}");
    }

    #[test]
    fn ssb_noise_alone_is_quiet() {
        let n = (RATE * 4.0) as usize;
        let mut d = Demodulator::new(Mode::Usb, RATE, 2_700.0);
        let a = run(&mut d, &noise(n, 0.001, 7));
        let noise_db = rms_db(&a[n / 2..]);
        // A full-scale single tone normalised by the AGC sits near -9 dBFS.
        assert!(noise_db < -21.0, "noise {noise_db:.1} dB");
    }

    /// NFM tone at `dev` Hz deviation on a carrier of amplitude 1, plus noise.
    fn fm_tone(n: usize, f: f64, dev: f64, sigma: f32, seed: u64) -> Vec<Complex32> {
        let w = noise(n, sigma, seed);
        (0..n)
            .map(|i| {
                let t = i as f64 / RATE;
                let ph = dev / f * (2.0 * std::f64::consts::PI * f * t).sin();
                Complex32::new(ph.cos() as f32, ph.sin() as f32) + w[i]
            })
            .collect()
    }

    fn nfm(deemph: bool, declick: bool, x: &[Complex32]) -> Vec<f32> {
        let mut d = Demodulator::new(Mode::Nfm, RATE, 12_500.0);
        d.set_fm_options(deemph, declick);
        run(&mut d, x)
    }

    #[test]
    fn nfm_deemphasis_falls_6_db_per_octave_with_1_khz_unchanged() {
        let n = (RATE * 1.0) as usize;
        let gain = |f: f64| {
            let x = fm_tone(n, f, 1_000.0, 0.0, 1);
            rms_db(&nfm(true, false, &x)[n / 2..]) - rms_db(&nfm(false, false, &x)[n / 2..])
        };
        let (g500, g1k, g2k, g3k) = (gain(500.0), gain(1_000.0), gain(2_000.0), gain(3_000.0));
        assert!(g1k.abs() < 0.3, "1 kHz {g1k:+.2} dB");
        assert!((3.0..6.0).contains(&g500), "500 Hz {g500:+.2} dB");
        assert!((-7.0..-4.5).contains(&g2k), "2 kHz {g2k:+.2} dB");
        assert!((-10.5..-8.0).contains(&g3k), "3 kHz {g3k:+.2} dB");
    }

    #[test]
    fn click_canceller_leaves_a_good_signal_alone_and_cleans_a_weak_one() {
        let n = (RATE * 3.0) as usize;
        // Strong: 2.5 kHz deviation, about 40 dB over the noise in the channel.
        let x = fm_tone(n, 1_000.0, 2_500.0, 0.005, 2);
        let (a, b) = (nfm(true, false, &x), nfm(true, true, &x));
        // (After the start-up transient of the channel filter.)
        let diff = a[n / 6..].iter().zip(&b[n / 6..]).fold(0f32, |m, (p, q)| m.max((p - q).abs()));
        assert!(diff < 1e-5, "differs by {diff}");
        // Unmodulated carrier about 5 dB over the noise in 12.5 kHz: the
        // clicks go, the audio noise drops.
        let x = fm_tone(n, 1_000.0, 0.0, 0.9, 3);
        let mut d = Demodulator::new(Mode::Nfm, RATE, 12_500.0);
        d.set_fm_options(true, false);
        let a = run(&mut d, &x);
        assert!(d.clicks > 10, "{} clicks", d.clicks);
        let b = nfm(true, true, &x);
        let gain = rms_db(&a[n / 3..]) - rms_db(&b[n / 3..]);
        assert!(gain > 1.0, "noise down {gain:.1} dB");
    }

    /// The level squelch gives sample-identical audio to the code before
    /// the noise squelch existed: the old gating, replayed here on the
    /// channel filter's output, applied to the ungated demodulator output.
    /// Also with the noise squelch chosen where it does not apply (AM) and
    /// after switching back from it (NFM).
    #[test]
    fn level_squelch_audio_is_unchanged() {
        let n = (RATE * 3.0) as usize;
        // Noise with a carrier keyed on and off around the threshold.
        let mut x = fm_tone(n, 1_000.0, 2_000.0, 0.0, 1);
        let w = noise(n, 0.01, 9);
        for (i, v) in x.iter_mut().enumerate() {
            let on = (i / 9_000) % 2 == 1;
            *v = *v * if on { 0.02 } else { 0.0 } + w[i];
        }
        for (mode, bw, kind) in [(Mode::Nfm, 12_500.0, SquelchKind::Level), (Mode::Am, 8_330.0, SquelchKind::Noise), (Mode::Nfm, 12_500.0, SquelchKind::Noise)] {
            let threshold = -37.0;
            let mut d = Demodulator::new(mode, RATE, bw);
            if kind == SquelchKind::Noise {
                d.set_squelch_kind(SquelchKind::Noise);
            }
            if mode == Mode::Nfm {
                // Back to the level squelch before any sample.
                d.set_squelch_kind(SquelchKind::Level);
            }
            d.set_squelch(Some(threshold));
            let mut got = Vec::new();
            for c in x.chunks(3_001) {
                d.process(c, &mut got);
            }
            // Ungated audio and the channel filter output, same chunking.
            let mut u = Demodulator::new(mode, RATE, bw);
            let mut ungated = Vec::new();
            let mut filt = Vec::new();
            for c in x.chunks(3_001) {
                u.process(c, &mut ungated);
            }
            let mut f = Demodulator::new(mode, RATE, bw);
            for c in x.chunks(3_001) {
                for b in c.chunks(CHUNK) {
                    f.chan.process_complex(b, &mut filt);
                }
            }
            // The old gating (`run` before the noise squelch).
            let lin = |db: f32| 10f32.powf(db / 10.0);
            let (open, close) = (lin(threshold), lin(threshold - SQUELCH_HYST_DB));
            let (mut pwr, mut sq_open, mut sq_gain) = (0.0f32, false, 0.0f32);
            let pwr_a = (1.0 - (-1.0 / (RATE * LEVEL_TAU_S)).exp()) as f32;
            let step = (1.0 / (RATE * SQUELCH_RAMP_S)) as f32;
            let mut want = Vec::with_capacity(ungated.len());
            for (p, v) in filt.as_chunks::<2>().0.iter().zip(&ungated) {
                let (re, im) = (p[0], p[1]);
                pwr += pwr_a * (re * re + im * im - pwr);
                if sq_open {
                    if pwr < close {
                        sq_open = false;
                    }
                } else if pwr > open {
                    sq_open = true;
                }
                let target = if sq_open { 1.0 } else { 0.0 };
                if sq_gain < target {
                    sq_gain = (sq_gain + step).min(target);
                } else if sq_gain > target {
                    sq_gain = (sq_gain - step).max(target);
                }
                want.push(v * sq_gain);
            }
            assert_eq!(got.len(), want.len());
            let differ = got.iter().zip(&want).filter(|(a, b)| a.to_bits() != b.to_bits()).count();
            let opened = want.iter().filter(|v| **v != 0.0).count();
            println!("{mode:?} ({kind:?} chosen): {differ} samples differ of {}, {opened} audible", want.len());
            assert_eq!(differ, 0);
            assert!(opened > n / 4 && opened < 3 * n / 4, "{opened}");
        }
    }
}
