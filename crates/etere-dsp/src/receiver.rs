//! The complete receive chain: DDC -> channel filter + demodulator -> 48 kHz.

use crate::ddc::{Ddc, DdcInfo};
use crate::follow::Follower;
use crate::demod::{fast_atan2, Demodulator, Mode, SquelchKind};
use crate::rds::RdsDecoder;
use crate::sqauto::{self, ChannelNoise};
use crate::resample::Resampler;
use crate::width::{WidthEstimate, WidthKind, WidthTracker};
use num_complex::Complex32;

/// Output audio rate.
pub const AUDIO_RATE: f64 = 48_000.0;
/// Minimum channel rate for wide (WFM) and narrow modes.
const WIDE_RATE: f64 = 250_000.0;
const NARROW_RATE: f64 = 48_000.0;
/// Input bytes handled per internal pass (bounds the intermediate buffers).
const SUB_BLOCK: usize = 1 << 17;

pub struct Receiver {
    input_rate: u32,
    offset: f64,
    mode: Mode,
    bandwidths: [f32; 5],
    squelch: Option<f32>,
    /// Automatic squelch: the noise squelch in NFM, a level squelch whose
    /// threshold follows the noise beside the channel in the other modes
    /// (`spectrum_frame`); otherwise the level squelch at `squelch`.
    sq_auto: bool,
    noise: ChannelNoise,
    auto_thr: Option<f32>,
    /// NFM de-emphasis and click suppressor (kept across rebuilds).
    fm_opts: (bool, bool),
    sq_hyst: f32,
    width_gate: bool,
    trim: f64,
    ddc: Ddc,
    /// Optional running measurement of the width the signal needs.
    width: Option<WidthTracker>,
    demod: Demodulator,
    resampler: Resampler,
    ch: Vec<Complex32>,
    aud: Vec<f32>,
    /// RDS (WFM only): its own FM discriminator on the DDC output, before
    /// the channel filter, so the audio width setting cannot cut the 57 kHz
    /// subcarrier; the audio path is not touched.
    rds_on: bool,
    rds: Option<RdsDecoder>,
    /// The frequency listened to, for the RDS lists of other frequencies.
    rds_hz: f64,
    rds_prev: Complex32,
    mpx: Vec<f32>,
    /// Satellite frequency follower (see [`crate::follow`]): when on, the
    /// DDC is at `offset` plus its shift; `offset` stays the dial's.
    follow: Option<Follower>,
    /// The shift last given to the DDC, Hz.
    follow_set: f64,
}

impl Receiver {
    /// Default mode NFM, offset 0, squelch off.
    pub fn new(input_rate: u32) -> Self {
        let mode = Mode::Nfm;
        let bandwidths = Mode::ALL.map(|m| m.default_bandwidth());
        let ddc = Self::make_ddc(input_rate, mode, 0.0);
        let demod = Demodulator::new(mode, ddc.output_rate(), bandwidths[mode.index()]);
        let resampler = Resampler::new(ddc.output_rate(), AUDIO_RATE, demod.audio_cutoff());
        let mut r = Receiver {
            input_rate,
            offset: 0.0,
            mode,
            bandwidths,
            squelch: None,
            sq_auto: false,
            noise: ChannelNoise::new(),
            auto_thr: None,
            fm_opts: (true, true),
            sq_hyst: 3.0,
            width_gate: true,
            trim: 1.0,
            ddc,
            demod,
            resampler,
            ch: Vec::new(),
            aud: Vec::new(),
            width: None,
            rds_on: true,
            rds: None,
            rds_hz: 0.0,
            rds_prev: Complex32::new(0.0, 0.0),
            mpx: Vec::new(),
            follow: None,
            follow_set: 0.0,
        };
        r.reserve_buffers();
        r
    }

    fn make_ddc(input_rate: u32, mode: Mode, offset: f64) -> Ddc {
        let target = if mode.is_wide() { WIDE_RATE } else { NARROW_RATE };
        Ddc::new(input_rate as f64, target, offset)
    }

    fn reserve_buffers(&mut self) {
        let info = self.ddc.info();
        let per_pass = SUB_BLOCK / 2 / (info.decim1 * info.decim2) + 64;
        self.ch.clear();
        self.ch.reserve(per_pass);
        self.aud.clear();
        self.aud.reserve(per_pass);
        self.mpx.clear();
        self.mpx.reserve(per_pass);
    }

    /// (Re)builds the RDS decoder for the present mode and channel rate.
    fn rebuild_rds(&mut self) {
        let mut new = if self.rds_on && self.mode == Mode::Wfm { RdsDecoder::new(self.ddc.output_rate()) } else { None };
        if let (Some(n), Some(old)) = (new.as_mut(), self.rds.as_ref()) {
            n.follow(old);
        }
        if let Some(n) = new.as_mut() {
            n.set_frequency(self.rds_hz);
        }
        self.rds = new;
        self.rds_prev = Complex32::new(0.0, 0.0);
    }

    /// RDS decoding in WFM mode (on by default). Off, nothing of it runs.
    pub fn set_rds(&mut self, on: bool) {
        if on != self.rds_on {
            self.rds_on = on;
            self.rebuild_rds();
        }
    }

    /// Starts RDS decoding afresh (e.g. after the hardware centre moved).
    pub fn reset_rds(&mut self) {
        if let Some(r) = self.rds.as_mut() {
            r.reset();
        }
    }

    /// Tells the RDS decoder the frequency listened to, Hz (stations that send
    /// several lists of other frequencies say which one each is for).
    pub fn set_rds_frequency(&mut self, hz: f64) {
        self.rds_hz = hz;
        if let Some(r) = self.rds.as_mut() {
            r.set_frequency(hz);
        }
    }

    /// The recording started again: the clock of the station goes back.
    pub fn forget_station_clock(&mut self) {
        if let Some(r) = self.rds.as_mut() {
            r.forget_clock();
        }
    }

    /// The RDS decoder, in WFM mode at a channel rate that carries 57 kHz.
    pub fn rds(&self) -> Option<&RdsDecoder> {
        self.rds.as_ref()
    }

    fn rebuild_demod(&mut self) {
        let rate = self.ddc.output_rate();
        self.demod = Demodulator::new(self.mode, rate, self.bandwidths[self.mode.index()]);
        self.bandwidths[self.mode.index()] = self.demod.bandwidth();
        self.apply_squelch();
        self.demod.set_fm_options(self.fm_opts.0, self.fm_opts.1);
        self.resampler = Resampler::new(rate, AUDIO_RATE, self.demod.audio_cutoff());
        self.resampler.set_trim(self.trim);
    }

    /// Rebuilds the whole chain for a new input rate (Hz).
    pub fn set_input_rate(&mut self, hz: u32) {
        self.input_rate = hz;
        self.ddc = Self::make_ddc(hz, self.mode, self.offset);
        // The follower starts again at 0 at the new channel rate.
        self.follow_set = 0.0;
        if let Some(r) = self.follow.as_ref().map(Follower::range) {
            self.follow = Some(Follower::new(self.ddc.output_rate(), r));
        }
        if let Some(k) = self.width.as_ref().map(|w| w.kind()) {
            self.width = Some(self.width_tracker(k));
        }
        self.offset = self.ddc.offset();
        self.rebuild_demod();
        self.reserve_buffers();
        self.rebuild_rds();
    }

    /// Channel offset from the hardware centre frequency, Hz (clamped to
    /// +-input_rate/2). Phase-continuous, no click.
    pub fn set_offset(&mut self, hz: f64) {
        let lim = self.input_rate as f64 / 2.0;
        let hz = hz.clamp(-lim, lim);
        // A retune: the next station starts at the default NFM gain, the
        // follower back at 0.
        if hz != self.offset {
            self.demod.reset_deviation();
            self.reset_rds();
            self.noise.reset();
            if let Some(f) = self.follow.as_mut() {
                f.reset();
            }
            self.follow_set = 0.0;
        }
        self.offset = hz;
        self.ddc.set_offset(hz + self.follow_set);
    }

    /// The satellite frequency follower on (`Some(range)`: search range
    /// either side of the dial, Hz) or off. Turned off, the channel goes
    /// back to the dial at once.
    pub fn set_follow(&mut self, range: Option<f64>) {
        match range {
            Some(r) => {
                if self.follow.as_ref().is_none_or(|f| f.range() != r || f.channel_rate() != self.ddc.output_rate()) {
                    self.follow = Some(Follower::new(self.ddc.output_rate(), r));
                    self.set_follow_shift(0.0);
                }
            }
            None => {
                if self.follow.take().is_some() {
                    self.set_follow_shift(0.0);
                }
            }
        }
    }

    /// The follower starts again at 0 (e.g. the hardware centre moved).
    pub fn reset_follow(&mut self) {
        if let Some(f) = self.follow.as_mut() {
            f.reset();
            self.set_follow_shift(0.0);
        }
    }

    /// `Some(shift)` (Hz) while the follower follows a signal.
    pub fn following(&self) -> Option<f64> {
        self.follow.as_ref().and_then(Follower::following)
    }

    /// The shift the follower applies to the channel now, Hz.
    pub fn follow_shift(&self) -> f64 {
        self.follow_set
    }

    fn set_follow_shift(&mut self, s: f64) {
        if s != self.follow_set {
            self.follow_set = s;
            self.ddc.set_offset(self.offset + s);
        }
    }

    pub fn set_mode(&mut self, m: Mode) {
        if m == self.mode {
            return;
        }
        let rebuild_ddc = m.is_wide() != self.mode.is_wide();
        self.mode = m;
        if let Some(f) = self.follow.as_mut() {
            f.reset();
        }
        if rebuild_ddc {
            self.follow_set = 0.0;
            self.ddc = Self::make_ddc(self.input_rate, m, self.offset);
            if let Some(k) = self.width.as_ref().map(|w| w.kind()) {
                self.width = Some(self.width_tracker(k));
            }
            self.reserve_buffers();
        }
        self.noise.reset();
        self.auto_thr = None;
        self.rebuild_demod();
        self.rebuild_rds();
        let bw = self.bandwidths[self.mode.index()] as f64;
        if let Some(w) = self.width.as_mut() {
            w.set_channel_width(bw);
        }
    }

    /// Channel bandwidth for the current mode, Hz (clamped to the mode's
    /// range; for USB/LSB it is the upper audio edge). Remembered per mode.
    pub fn set_bandwidth(&mut self, hz: f32) {
        if hz != self.demod.bandwidth() {
            self.noise.reset();
        }
        self.demod.set_bandwidth(hz);
        self.bandwidths[self.mode.index()] = self.demod.bandwidth();
        let bw = self.demod.bandwidth() as f64;
        if let Some(w) = self.width.as_mut() {
            w.set_channel_width(bw);
        }
    }

    /// A width tracker on the channel samples, for the present width.
    fn width_tracker(&self, k: WidthKind) -> WidthTracker {
        let mut w = WidthTracker::new(self.ddc.output_rate(), k, 0.0);
        w.set_channel_width(self.bandwidths[self.mode.index()] as f64);
        w.set_robust_hold(true);
        w
    }

    /// Squelch on (`Some`) or off; the value is the manual threshold on the
    /// channel power, dBFS (unused while the squelch is automatic).
    pub fn set_squelch(&mut self, dbfs: Option<f32>) {
        if dbfs.is_some() != self.squelch.is_some() || !self.sq_auto {
            self.squelch = dbfs;
            self.apply_squelch();
        }
        self.squelch = dbfs;
    }

    /// Automatic squelch (see `sq_auto`) or manual. Kept across mode changes.
    pub fn set_squelch_auto(&mut self, on: bool) {
        if on != self.sq_auto {
            self.sq_auto = on;
            self.apply_squelch();
        }
    }

    pub fn squelch_auto(&self) -> bool {
        self.sq_auto
    }

    /// The squelch is on (automatic or manual).
    pub fn squelch_on(&self) -> bool {
        self.squelch.is_some()
    }

    /// The automatic level squelch is the one running (automatic, not NFM).
    fn auto_level(&self) -> bool {
        self.sq_auto && self.mode != Mode::Nfm
    }

    /// Hands the squelch settings to the demodulator. Manual: exactly the
    /// level squelch as before (threshold, the user's hysteresis, no hang).
    fn apply_squelch(&mut self) {
        let auto_level = self.auto_level();
        self.demod.set_squelch_hysteresis(if auto_level { sqauto::HYSTERESIS_DB } else { self.sq_hyst });
        self.demod.set_squelch_hang(if auto_level { sqauto::hang_s(self.mode) } else { 0.0 });
        self.demod.set_squelch_kind(if self.sq_auto && self.mode == Mode::Nfm { SquelchKind::Noise } else { SquelchKind::Level });
        let thr = if auto_level { self.squelch.map(|_| self.auto_thr.unwrap_or(sqauto::CLOSED_DBFS)) } else { self.squelch };
        self.demod.set_squelch(thr);
    }

    /// The threshold the automatic level squelch uses now (dBFS), once the
    /// noise beside the channel has been measured; `None` in NFM, in manual
    /// mode or before the first spectrum frame.
    pub fn auto_threshold(&self) -> Option<f32> {
        if self.auto_level() {
            self.auto_thr
        } else {
            None
        }
    }

    /// One display spectrum frame of the input (`Spectrum::compute`),
    /// `dt_s` after the previous one: the automatic level squelch measures
    /// the noise beside the channel in it and moves its threshold. Nothing
    /// is done unless that squelch is chosen (a few microseconds otherwise).
    pub fn spectrum_frame(&mut self, db: &[f32], dt_s: f64) {
        if !self.auto_level() {
            return;
        }
        let bw = self.demod.bandwidth() as f64;
        let (lo, hi) = sqauto::channel_edges(self.mode, self.offset, bw);
        let nbw = sqauto::noise_bandwidth_hz(self.mode, bw);
        if let Some(n) = self.noise.frame(db, self.input_rate as f64, lo, hi, nbw, dt_s) {
            let thr = n + sqauto::margin_db(self.mode);
            self.auto_thr = Some(thr);
            self.demod.set_level_threshold(thr);
        }
    }

    /// The noise squelch is the one running (NFM, chosen, squelch on).
    pub fn noise_squelch_active(&self) -> bool {
        self.demod.noise_squelch_active()
    }

    /// Noise squelch: reference band power and the present power relative
    /// to it, dB (diagnostics).
    pub fn noise_squelch_reading(&self) -> (f32, f32) {
        self.demod.noise_squelch_reading()
    }

    /// Squelch transitions since the last call (see
    /// `Demodulator::take_squelch_events`): channel-sample index, open.
    pub fn take_squelch_events(&mut self, f: impl FnMut(u64, bool)) {
        self.demod.take_squelch_events(f);
    }

    /// Channel samples demodulated since the demodulator was last rebuilt
    /// (mode or input rate change).
    pub fn channel_samples(&self) -> u64 {
        self.demod.channel_samples()
    }

    /// NFM voice de-emphasis and FM click (phase slip) canceller.
    pub fn set_fm_options(&mut self, deemphasis: bool, declick: bool) {
        self.fm_opts = (deemphasis, declick);
        self.demod.set_fm_options(deemphasis, declick);
    }

    /// FM phase slips (clicks) seen so far (diagnostics).
    pub fn fm_clicks(&self) -> u64 {
        self.demod.clicks
    }

    /// Holds the squelch state (see `Demodulator::hold_squelch`); not kept
    /// across a demodulator rebuild.
    pub fn hold_squelch(&mut self, hold: bool) {
        self.demod.hold_squelch(hold);
    }

    /// Output-rate trim: audio comes out at `48 kHz * ratio`, ratio clamped to
    /// 0.99..=1.01. Use it to follow the sound card clock; changes are click-free.
    pub fn set_resample_trim(&mut self, ratio: f64) {
        self.resampler.set_trim(ratio);
        self.trim = self.resampler.trim();
    }

    /// Processes a block of interleaved i8 IQ at the input rate and appends
    /// mono 48 kHz audio to `audio_48k`. Blocks may have any length (an odd
    /// trailing byte is carried over). Does not allocate once the internal
    /// buffers are sized (they are sized at construction).
    pub fn process(&mut self, iq: &[i8], audio_48k: &mut Vec<f32>) {
        for blk in iq.chunks(SUB_BLOCK) {
            self.ch.clear();
            self.ddc.process(blk, &mut self.ch);
            if let Some(f) = self.follow.as_mut() {
                f.push(&self.ch);
                f.cancel_spurs(&mut self.ch, self.follow_set);
                let s = f.shift();
                // Small steps are not worth new DDC taps.
                if (s - self.follow_set).abs() >= 2.0 || (s == 0.0 && self.follow_set != 0.0) {
                    self.set_follow_shift(s);
                }
            }
            self.aud.clear();
            self.demod.process(&self.ch, &mut self.aud);
            if self.width_gate {
                if let Some(w) = self.width.as_mut() {
                    w.push(&self.ch);
                }
            }
            self.resampler.process(&self.aud, audio_48k);
            if let Some(r) = self.rds.as_mut() {
                // x[n] * conj(x[n-1]): the multiplex, radians per sample.
                self.mpx.clear();
                let mut prev = self.rds_prev;
                for &z in &self.ch {
                    let d = z * prev.conj();
                    self.mpx.push(fast_atan2(d.im, d.re));
                    prev = z;
                }
                self.rds_prev = prev;
                r.process(&self.mpx);
            }
        }
    }

    /// Starts (or restarts, e.g. after a retune) a running measurement of the
    /// listening width the signal needs, on the channel samples (before the
    /// channel filter, so it is never limited by the present width); `None`
    /// stops it. A few operations per channel sample. The VFO should be on
    /// the signal (the classifier's centre offset applied).
    pub fn set_width_tracking(&mut self, kind: Option<WidthKind>) {
        self.width = kind.map(|k| self.width_tracker(k));
    }

    /// The width tracker, if running (diagnostics).
    pub fn width_measurement(&self) -> Option<&WidthTracker> {
        self.width.as_ref()
    }

    /// The running width figure (see [`WidthTracker::estimate`]).
    pub fn width_estimate(&self) -> Option<WidthEstimate> {
        self.width.as_ref().map(|w| w.estimate())
    }

    /// Smoothed power in the channel (after the channel filter), dBFS.
    /// A full-scale carrier reads ~0 dBFS.
    pub fn signal_level_dbfs(&self) -> f32 {
        self.demod.level_dbfs()
    }

    /// Squelch hysteresis, dB (see `Demodulator::set_squelch_hysteresis`).
    pub fn set_squelch_hysteresis(&mut self, db: f32) {
        self.sq_hyst = db;
        if !self.auto_level() {
            self.demod.set_squelch_hysteresis(db);
        }
    }

    /// Feeds the width measurement (true) or holds it without losing what
    /// it measured (false: e.g. no station on the channel, or Auto trying
    /// other gains). The next sample fed after a hold does not follow the
    /// last one (`WidthTracker::gap`).
    pub fn set_width_gate(&mut self, open: bool) {
        if open != self.width_gate {
            self.width_gate = open;
            if !open {
                if let Some(w) = self.width.as_mut() {
                    w.gap();
                }
            }
        }
    }

    pub fn squelch_open(&self) -> bool {
        self.demod.squelch_open()
    }

    pub fn input_rate(&self) -> u32 {
        self.input_rate
    }

    pub fn offset(&self) -> f64 {
        self.offset
    }

    pub fn mode(&self) -> Mode {
        self.mode
    }

    pub fn bandwidth(&self) -> f32 {
        self.demod.bandwidth()
    }

    pub fn resample_trim(&self) -> f64 {
        self.trim
    }

    /// Rate at which the channel filter and demodulator run.
    pub fn channel_rate(&self) -> f64 {
        self.ddc.output_rate()
    }

    /// Decimation plan in use (for diagnostics).
    pub fn ddc_info(&self) -> DdcInfo {
        self.ddc.info()
    }

    /// Tap count of the channel filter (for diagnostics).
    pub fn channel_taps(&self) -> usize {
        self.demod.channel_taps()
    }
}
