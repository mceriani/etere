//! Signal classifier for the "Auto" button and for scan identification.
//!
//! # Streaming operation
//!
//! The classifier is fed raw i8 IQ continuously (alongside the receiver) and
//! waits, without any timeout, until it has seen enough of a signal:
//!
//! * one DDC brings a ~500 kHz band around the VFO down ("wide", for
//!   broadcast FM), and a decimate-by-8 FIR derives a ~62.5 kHz band from it
//!   ("narrow", 15 Hz FFT bins, for everything else);
//! * every *tick* (2048 narrow samples, ~33 ms of signal) one narrow and four
//!   wide spectra are computed. The noise floor is learnt continuously as the
//!   30th percentile of the smoothed spectrum, so it needs no idle period and
//!   also works when the signal is already present at the start;
//! * a tick is *active* when the smoothed narrow spectrum within +-12 kHz of
//!   the VFO exceeds the floor by 6 dB, or when more than 40 kHz of the wide
//!   spectrum does (broadcast FM). Only runs of at least 3 consecutive active
//!   ticks (~100 ms) count, so impulses are ignored;
//! * spectra and samples of the counted ticks are accumulated (bounded
//!   buffers) across any number of transmissions; once 1 s of active signal
//!   is collected the analysis runs. If the analysis finds no signal after
//!   all (SNR < 3 dB), the accumulation is discarded and waiting resumes.
//!
//! Memory is fixed at construction (~3 MB); the cost while waiting is the DDC
//! plus 5 FFTs of 4096 points per tick (see the bench).
//!
//! # Quick mode
//!
//! [`Classifier::quick`] analyses a fixed short dwell (default 0.25 s) with no
//! activity gating, for scan identification of continuous carriers. Same
//! result type.
//!
//! # Analysis
//!
//! Measured on the accumulated active data: averaged spectrum, noise floor,
//! the region nearest the VFO, its 99% occupied bandwidth, power-weighted
//! centre, spectral flatness and in-band SNR; envelope modulation index (CV of
//! |x| in a band filter around the signal, minus the exact Rician
//! contribution of the measured noise, so ~0 for constant-envelope signals);
//! fraction of power in a discrete carrier line and its position; spectral
//! tilt across the band; and the strongest symbol-rate line in the spectrum
//! of |x|^2 between 6 and 30 kHz.
//!
//! Only the emission at the VFO is analysed: the region chosen is the
//! strongest one containing the VFO or centred within half the channel
//! (`set_channel_width`; without one, 5 kHz), and every time-domain feature
//! is measured through a filter no wider than the channel. A verdict whose
//! centre lies further than half the channel (without a width: further
//! than its own half occupied band plus 2 kHz, and than 5 kHz) is about a
//! neighbour: `NoSignal`, the neighbour's kind as the runner-up, no centre.
//!
//! Modulation is measured directly in the voice band (300-3000 Hz) through
//! that filter: the power of the relative envelope and of the phase, each
//! against its noise (measured at 3.8-4.2 kHz, or predicted from the S/N in
//! the filter), and a sub-audible tone as a line in the phase spectrum.
//! Envelope variation below 60 Hz (fading) counts for nothing.
//!
//! Decision: no region / SNR < 3 dB -> `NoSignal`; > 40 kHz wide -> `Wfm`;
//! a line with nothing measurable on it -> `Carrier` (the hint decides);
//! symbol line -> `Tetra` / `Digital`; frequency modulation (a sub-audible
//! tone, or voice-band phase modulation with a flat envelope, at a clean
//! S/N) -> `Nfm`; constant envelope over more than a line -> `Nfm`;
//! amplitude modulation (voice-band envelope over its noise, not far below
//! the phase modulation) on a symmetric or dominant carrier -> `Am`;
//! single sideband only with envelope modulation, a clean S/N and the
//! SSB spectral shape -> `Usb`/`Lsb`; anything else -> `Unknown` (a weak
//! envelope on a carrier: AM the runner-up, the hint deciding).
//!
//! Known blind spot: constant-envelope digital modulations (4-level FSK such
//! as DMR/dPMR) have no envelope line and are reported as `Nfm`.
//!
//! Inherent ambiguities are reported, not guessed: an unmodulated carrier is
//! the same in AM and FM (`Carrier`), and `NoSignal` has nothing to classify;
//! in both cases, and whenever confidence < 0.5, the band-plan hint decides
//! the mode and `decided_by_hint` is set.

use crate::ddc::Ddc;
use crate::demod::Mode;
use crate::width::{WidthEstimate, WidthKind, WidthTracker};
use crate::fir::{kaiser_taps, lowpass, FirStage};
use num_complex::Complex32;
use rustfft::{Fft, FftPlanner};
use std::f64::consts::PI;
use std::sync::Arc;

/// Active signal needed by the streaming classifier, seconds.
pub const DEFAULT_ACTIVE_S: f64 = 1.0;
/// Dwell analysed by the quick classifier, seconds.
pub const DEFAULT_DWELL_S: f64 = 0.25;
/// Below this confidence the mode hint, if any, decides.
pub const LOW_CONFIDENCE: f32 = 0.5;
/// TETRA symbol rate and the tolerance on the measured rate.
pub const TETRA_SYMBOL_RATE: f64 = 18_000.0;
pub const TETRA_RATE_TOLERANCE: f64 = 100.0;

const WIDE_RATE: f64 = 500_000.0;
const NARROW_DECIM: usize = 8;
const FFT_LEN: usize = 4096;
const TICK_N: usize = FFT_LEN / 2;
const TICK_W: usize = TICK_N * NARROW_DECIM;
const WIDE_FRAMES: usize = TICK_W / FFT_LEN;
const MIN_RUN_TICKS: usize = 3;
const ACTIVE_DB: f64 = 6.0;
const NARROW_SMOOTH: usize = 21;
const WIDE_SMOOTH: usize = 33;
const WIDE_ACTIVE_MIN_HZ: f64 = 40_000.0;
const WIDE_ACTIVE_SPAN_HZ: f64 = 150_000.0;
const FLOOR_EMA: f64 = 0.1;
const WIDE_KEEP_S: f64 = 0.5;
/// Fraction of each analysis band treated as usable (filter passband).
const USABLE: f64 = 0.4;
const FLOOR_PERCENTILE: f64 = 0.3;
const WIDE_SEARCH_HZ: f64 = 20_000.0;
const NARROW_SEARCH_HZ: f64 = 12_000.0;
const WIDE_THRESHOLD_DB: f64 = 5.0;
const NARROW_THRESHOLD_DB: f64 = 6.0;
const WFM_MIN_OCC_HZ: f64 = 40_000.0;
const CARRIER_MAX_OCC_HZ: f64 = 250.0;
const M_THRESHOLD: f64 = 0.07;
const CARRIER_FRACTION_AM: f64 = 0.25;
const MIN_SNR_DB: f64 = 3.0;
const SSB_LOW_EDGE_HZ: f64 = 300.0;
/// Narrowest occupied band accepted as single sideband voice (board: a weak
/// NFM signal collapsed to 0.4-0.6 kHz around its residual carrier; SSB
/// speech occupies 2-2.5 kHz).
const SSB_MIN_OCC_HZ: f64 = 1_500.0;
/// Widest occupied band accepted as single sideband voice.
const SSB_MAX_OCC_HZ: f64 = 4_500.0;
const LINE_MIN_HZ: f64 = 6_000.0;
const LINE_MAX_HZ: f64 = 30_000.0;
const LINE_DB: f64 = 10.0;
/// A narrow line present this many consecutive ticks (~3 s) is steady. Longer
/// than the 1 s of activity needed, so a transmission that starts (with a
/// carrier or tones) is collected before its lines count as steady.
const STEADY_TICKS: u16 = 90;
/// Bins masked around a steady line (its 21-bin smoothing spreads +-10).
const STEADY_MASK_BINS: usize = 15;
/// Per-tick update of the learnt background on ticks without activity
/// (time constant ~50 ticks = 1.6 s).
const BG_ALPHA: f64 = 0.02;
/// Analog verdicts below this confidence are reported as `Unknown`.
pub const UNKNOWN_BELOW: f32 = 0.25;
/// Valleys at least this deep (dB below both neighbouring peaks, after
/// smoothing) separate two emissions.
const VALLEY_DB: f64 = 8.0;
/// Half-width of the envelope filter when the occupied band is led by a line
/// (see `analyze`): a narrow FM channel (12.5 kHz, +-5 kHz occupied).
const ENV_MIN_HALF_HZ: f64 = 5_000.0;
/// Noise-estimate uncertainty (power ratio, ~0.2 dB) for the envelope index.
const NOISE_UNCERTAINTY: f64 = 1.05;
/// Carrier fraction above which the line dominates the occupied band.
const CARRIER_DOMINANT: f64 = 0.5;
/// Carrier fraction of a signal that is practically all carrier.
const CARRIER_ALONE: f64 = 0.9;
/// Widest occupied band accepted as narrowband FM (25 kHz channel, 5 kHz deviation).
const NFM_MAX_OCC_HZ: f64 = 20_000.0;
/// A narrow-band region closer than this to the analysis band edge is cut off.
const EDGE_MARGIN_HZ: f64 = 2_000.0;

/// What kind of signal was found. New kinds will be added (non-exhaustive);
/// variant names are stable. The application owns the user-facing labels.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum SignalKind {
    Wfm,
    Nfm,
    Am,
    Usb,
    Lsb,
    /// TETRA downlink (pi/4-DQPSK, 18 000 symbols/s). Recognised only, never demodulated.
    Tetra,
    /// Linear digital modulation with a measurable symbol rate that is not a
    /// known system (`Features::symbol_rate_hz` holds the rate).
    Digital,
    /// A single unmodulated line: AM and FM look identical.
    Carrier,
    /// A modulated signal that fits none of the above (e.g. too wide for SSB
    /// but without an AM carrier or a measurable symbol rate). Not guessed.
    Unknown,
    NoSignal,
}

impl SignalKind {
    /// Receiver mode for analog kinds; `None` for the others.
    pub fn mode(self) -> Option<Mode> {
        match self {
            SignalKind::Wfm => Some(Mode::Wfm),
            SignalKind::Nfm => Some(Mode::Nfm),
            SignalKind::Am => Some(Mode::Am),
            SignalKind::Usb => Some(Mode::Usb),
            SignalKind::Lsb => Some(Mode::Lsb),
            _ => None,
        }
    }

    /// True for kinds that carry digital data (nothing to listen to).
    pub fn is_digital(self) -> bool {
        matches!(self, SignalKind::Tetra | SignalKind::Digital)
    }
}

/// Raw measurements behind the verdict. Frequencies are relative to the VFO.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Features {
    /// The wide (broadcast FM) analysis found the signal.
    pub wide: bool,
    /// 99% occupied bandwidth and its edges, Hz.
    pub occupied_bw_hz: f32,
    pub occupied_lo_hz: f32,
    pub occupied_hi_hz: f32,
    /// Power-weighted centre, Hz.
    pub centroid_hz: f32,
    /// Spectral flatness over the occupied band: 10*log10(geometric /
    /// arithmetic mean of the power). 0 dB = perfectly flat, more negative =
    /// peakier. A flat-topped digital carrier reads about -1..-3 dB.
    pub flatness_db: f32,
    /// Envelope modulation index (0 for constant envelope; a 30% AM tone reads 0.3).
    pub envelope_mod_index: f32,
    /// Fraction of the signal power in the strongest line (+-60 Hz).
    pub carrier_fraction: f32,
    /// Frequency of the strongest line, Hz.
    pub carrier_offset_hz: f32,
    /// Strongest line position inside the occupied band, 0 = lower edge, 1 = upper.
    pub carrier_position: f32,
    /// 10*log10(power in lower third / power in upper third) of the occupied band.
    pub tilt_db: f32,
    /// Strongest line in the |x|^2 spectrum between 6 and 30 kHz (the symbol
    /// rate of a linear digital signal), whether or not it was judged real.
    pub symbol_rate_hz: Option<f32>,
    /// Height of that line above its surroundings, dB (>= 10 is a clear line).
    pub symbol_line_db: f32,
    /// In-band SNR over the occupied bandwidth, dB.
    pub snr_db: f32,
    /// 10*log10(power below / power above the strongest line), sidebands
    /// only (AM: ~0 dB; SSB: large).
    pub symmetry_db: f32,
    /// Envelope index range over the noise-estimate uncertainty.
    pub envelope_mod_index_lo: f32,
    pub envelope_mod_index_hi: f32,
    /// Envelope against phase modulation in the voice band (300-3000 Hz),
    /// measured through the channel filter around the signal: power of the
    /// relative envelope over power of the phase (rad^2), dB. FM reads far
    /// below 0 (its envelope is constant), AM near or above 0 (a
    /// transmitter's incidental phase modulation stays comparable).
    pub am_pm_db: f32,
    /// Voice-band envelope and phase modulation over what noise alone puts
    /// there, dB (0 or negative: nothing measurable).
    pub am_band_db: f32,
    pub pm_band_db: f32,
    /// Strongest line of the phase spectrum 60-270 Hz (a sub-audible tone)
    /// over the median of 60-300 Hz, dB.
    pub ampm_noise_db: f32,
    /// S/N in the channel filter the above were measured through, dB.
    pub filter_snr_db: f32,
}

#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Classification {
    pub kind: SignalKind,
    /// Confidence in `kind`, 0..1 (also meaningful for Carrier / NoSignal).
    pub confidence: f32,
    /// Second most likely interpretation when the decision was close.
    pub runner_up: Option<SignalKind>,
    /// Mode to apply: the detected analog mode, or the hint when the result is
    /// ambiguous (Carrier, NoSignal, or confidence < 0.5). `None` when there
    /// is nothing to apply (digital signal, or ambiguous without a hint).
    pub mode: Option<Mode>,
    /// `mode` comes from the hint, not from the signal: the UI must say so.
    pub decided_by_hint: bool,
    /// Suggested channel bandwidth for `mode` (Receiver::set_bandwidth units).
    pub bandwidth_hz: Option<f32>,
    /// Add this to the VFO to centre it on the signal (for SSB: on the
    /// estimated suppressed carrier, +-~150 Hz). `None` with no signal.
    pub centre_offset_hz: Option<f64>,
    pub snr_db: f32,
    pub occupied_bw_hz: f32,
    pub features: Features,
    /// Noise density beside the signal, dBFS/Hz: an *estimate from the
    /// spectrum adjacent to the occupied band* of the analysed data (not from
    /// an idle period), so it exists even when the signal was there from the
    /// start. Add 10*log10(bandwidth) for the noise in a channel. `None` if
    /// there was not enough clean spectrum to estimate it.
    pub noise_dbfs_per_hz: Option<f32>,
    /// FM: peak deviation of the modulation (99.9th percentile of the
    /// instantaneous frequency), Hz. See [`crate::width`].
    pub peak_deviation_hz: Option<f32>,
    /// FM: highest significant audio frequency, Hz.
    pub audio_top_hz: Option<f32>,
    /// Seconds of modulated signal the width figure (`bandwidth_hz`, when
    /// measured) rests on.
    pub width_evidence_s: f32,
    /// Too little modulation to trust the width figure: keep the present
    /// width (and keep measuring, `Receiver::set_width_tracking`).
    pub width_provisional: bool,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum ClassifierState {
    /// No signal yet. `noise_dbfs_per_hz`: current noise density estimate
    /// (`None` until the first spectra are in, ~0.1 s).
    Waiting { noise_dbfs_per_hz: Option<f32> },
    /// Signal seen; `progress` 0..1 of the active time needed. The noise
    /// estimate keeps being updated from the spectrum beside the signal.
    Collecting { progress: f32, active_s: f32, noise_dbfs_per_hz: Option<f32> },
    Done(Classification),
}

/// Streaming / quick classifier. See the module documentation.
pub struct Classifier {
    vfo: f64,
    hint: Option<Mode>,
    quick: bool,
    need_ticks: usize,
    wide_rate: f64,
    narrow_rate: f64,
    ddc: Ddc,
    nfir: FirStage,
    wide_in: Vec<Complex32>,
    nf_tmp: Vec<f32>,
    narrow_in: Vec<Complex32>,
    hist: Vec<Complex32>,
    fft: Arc<dyn Fft<f32>>,
    win: Vec<f32>,
    w2: f64,
    fbuf: Vec<Complex32>,
    fscratch: Vec<Complex32>,
    tick_n: Vec<f64>,
    tick_w: Vec<f64>,
    /// Half-width of the activity window around the VFO, Hz.
    search_hz: f64,
    /// Half the channel width set by the application, Hz.
    channel_half: Option<f64>,
    /// Kinds plausible in this band (bit = SignalKind as index); all by default.
    plausible: u32,
    /// Consecutive ticks a narrow line has been present at each bin.
    line_age: Vec<u16>,
    line_age_next: Vec<u16>,
    /// Diagnostics: strongest activity bin of the last tick (Hz from the
    /// VFO, smoothed level over the threshold), narrow and wide activity.
    last_activity: (f64, f64, bool, bool),
    /// Learnt background (smoothed, as the activity test sees it) of the
    /// narrow and wide spectra: what is always there. 0 = not learnt yet.
    bg_n: Vec<f64>,
    bg_w: Vec<f64>,
    bg_tmp: Vec<f64>,
    /// Diagnostics: the last verdict rejected as not-a-transmission.
    last_rejected: Option<Classification>,
    smooth: Vec<f64>,
    sel: Vec<f64>,
    floor_n: f64,
    floor_w: f64,
    floor_init: bool,
    run_len: usize,
    run_n: Vec<f64>,
    run_w: Vec<f64>,
    run_ns: usize,
    run_ws: usize,
    /// Trailing ticks of the current run that appended samples (narrow, wide).
    last_app: (usize, usize),
    /// Start offsets of the accumulated segments in `nsamp` / `wsamp`.
    nseg: Vec<usize>,
    wseg: Vec<usize>,
    acc_n: Vec<f64>,
    acc_w: Vec<f64>,
    acc_ticks: usize,
    nsamp: Vec<Complex32>,
    wsamp: Vec<Complex32>,
    ncap: usize,
    wcap: usize,
    ticks: u64,
    state: ClassifierState,
}

impl Classifier {
    /// Streaming classifier: waits for 1 s of active signal. `vfo_offset_hz`
    /// is relative to the hardware centre; `hint` is the band-plan mode.
    pub fn new(input_rate: u32, vfo_offset_hz: f64, hint: Option<Mode>) -> Self {
        Self::build(input_rate, vfo_offset_hz, hint, DEFAULT_ACTIVE_S, false)
    }

    /// Streaming classifier needing `active_s` seconds of signal (0.3 ..= 10).
    pub fn with_active_time(input_rate: u32, vfo_offset_hz: f64, hint: Option<Mode>, active_s: f64) -> Self {
        Self::build(input_rate, vfo_offset_hz, hint, active_s.clamp(0.3, 10.0), false)
    }

    /// Quick classifier: analyses the next `dwell_s` seconds (0.1 ..= 2) as
    /// they are, without waiting for activity. For continuous signals.
    pub fn quick(input_rate: u32, vfo_offset_hz: f64, hint: Option<Mode>, dwell_s: f64) -> Self {
        Self::build(input_rate, vfo_offset_hz, hint, dwell_s.clamp(0.1, 2.0), true)
    }

    fn build(input_rate: u32, vfo: f64, hint: Option<Mode>, secs: f64, quick: bool) -> Self {
        let fs = (input_rate as f64).max(1.0);
        let ddc = Ddc::new(fs, WIDE_RATE, vfo);
        let wide_rate = ddc.output_rate();
        let narrow_rate = wide_rate / NARROW_DECIM as f64;
        // Narrow decimator: keep +-0.4*narrow_rate, stopband at narrow_rate - that.
        let tw = (narrow_rate - 2.0 * USABLE * narrow_rate) / wide_rate;
        let mut nfir = FirStage::new(NARROW_DECIM, 4096);
        nfir.set_real_taps(&lowpass(0.5 / NARROW_DECIM as f64, kaiser_taps(60.0, tw), 60.0));
        let need_ticks = ((secs * narrow_rate / TICK_N as f64).ceil() as usize).max(MIN_RUN_TICKS);
        let ncap = need_ticks * TICK_N;
        let wcap = ((WIDE_KEEP_S.min(secs) * wide_rate) as usize / TICK_W + 1) * TICK_W;
        let fft = FftPlanner::new().plan_fft_forward(FFT_LEN);
        let win: Vec<f32> = (0..FFT_LEN).map(|i| bh(i, FFT_LEN) as f32).collect();
        let w2 = win.iter().map(|&w| (w * w) as f64).sum();
        let fscratch = vec![Complex32::new(0.0, 0.0); fft.get_inplace_scratch_len()];
        Classifier {
            vfo,
            hint,
            quick,
            need_ticks,
            wide_rate,
            narrow_rate,
            ddc,
            nfir,
            wide_in: Vec::with_capacity(TICK_W + 70_000),
            nf_tmp: Vec::with_capacity(2 * 70_000 / NARROW_DECIM + 64),
            narrow_in: Vec::with_capacity(TICK_N + 70_000 / NARROW_DECIM + 64),
            hist: vec![Complex32::new(0.0, 0.0); FFT_LEN],
            fft,
            win,
            w2,
            fbuf: vec![Complex32::new(0.0, 0.0); FFT_LEN],
            fscratch,
            tick_n: vec![0.0; FFT_LEN],
            tick_w: vec![0.0; FFT_LEN],
            search_hz: NARROW_SEARCH_HZ,
            channel_half: None,
            plausible: u32::MAX,
            line_age: vec![0; FFT_LEN],
            line_age_next: vec![0; FFT_LEN],
            last_activity: (0.0, 0.0, false, false),
            bg_n: vec![0.0; FFT_LEN],
            bg_w: vec![0.0; FFT_LEN],
            bg_tmp: vec![0.0; FFT_LEN],
            last_rejected: None,
            smooth: vec![0.0; FFT_LEN],
            sel: Vec::with_capacity(FFT_LEN),
            floor_n: 0.0,
            floor_w: 0.0,
            floor_init: false,
            run_len: 0,
            run_n: vec![0.0; FFT_LEN],
            run_w: vec![0.0; FFT_LEN],
            run_ns: 0,
            run_ws: 0,
            last_app: (0, 0),
            nseg: Vec::with_capacity(need_ticks + 1),
            wseg: Vec::with_capacity(need_ticks + 1),
            acc_n: vec![0.0; FFT_LEN],
            acc_w: vec![0.0; FFT_LEN],
            acc_ticks: 0,
            nsamp: Vec::with_capacity(ncap),
            wsamp: Vec::with_capacity(wcap),
            ncap,
            wcap,
            ticks: 0,
            state: ClassifierState::Waiting { noise_dbfs_per_hz: None },
        }
    }

    pub fn vfo_offset_hz(&self) -> f64 {
        self.vfo
    }

    /// Channel width of the band (from the band plan, e.g. 8 330 or 25 000
    /// Hz): activity is looked for only within +-(width/2 + 500 Hz) of the
    /// VFO, so a steady line or a neighbour outside the channel does not count.
    /// Default +-12 kHz.
    pub fn set_channel_width(&mut self, hz: f64) {
        self.search_hz = (hz / 2.0 + 500.0).clamp(1_500.0, NARROW_SEARCH_HZ);
        self.channel_half = (hz > 0.0).then_some(hz / 2.0);
    }

    /// Kinds plausible in this band (from the band plan). A verdict outside
    /// this set is reported only with confidence >= 0.9; otherwise it becomes
    /// `Unknown` with the implausible guess as `runner_up`. Empty = all.
    pub fn set_plausible(&mut self, kinds: &[SignalKind]) {
        self.plausible = if kinds.is_empty() { u32::MAX } else { kinds.iter().fold(0, |m, &k| m | kind_bit(k)) };
    }

    /// The band says AM: a plausible set was given, it holds `Am` and it
    /// does not hold `Nfm`. Where both voices are possible (military
    /// 138-144 and 225-380 MHz, CB, amateur bands) an idle FM carrier must
    /// not pass for AM on the relaxed evidence: the strict test decides.
    fn am_in_band(&self) -> bool {
        self.plausible != u32::MAX
            && self.plausible & kind_bit(SignalKind::Am) != 0
            && self.plausible & kind_bit(SignalKind::Nfm) == 0
    }

    pub fn is_quick(&self) -> bool {
        self.quick
    }

    /// Seconds of signal processed so far (signal time, not wall-clock).
    pub fn signal_time_s(&self) -> f64 {
        self.ticks as f64 * TICK_N as f64 / self.narrow_rate
    }

    pub fn state(&self) -> ClassifierState {
        self.state
    }

    /// The result, once `Done`.
    pub fn result(&self) -> Option<Classification> {
        match self.state {
            ClassifierState::Done(c) => Some(c),
            _ => None,
        }
    }

    /// Drops what has been accumulated and starts waiting again (the noise
    /// floor estimate is kept).
    pub fn reset(&mut self) {
        self.clear_accumulation();
        self.state = ClassifierState::Waiting { noise_dbfs_per_hz: self.noise_dbfs_per_hz() };
    }

    /// Feeds raw interleaved i8 IQ at the input rate and returns the state.
    /// After `Done`, input is ignored.
    pub fn push(&mut self, iq: &[i8]) -> ClassifierState {
        for blk in iq.chunks(65_536) {
            if matches!(self.state, ClassifierState::Done(_)) {
                break;
            }
            let start = self.wide_in.len();
            self.ddc.process(blk, &mut self.wide_in);
            self.nf_tmp.clear();
            self.nfir.process_complex(&self.wide_in[start..], &mut self.nf_tmp);
            self.narrow_in
                .extend(self.nf_tmp.as_chunks::<2>().0.iter().map(|p| Complex32::new(p[0], p[1])));
            while self.wide_in.len() >= TICK_W && self.narrow_in.len() >= TICK_N {
                self.tick();
                self.wide_in.drain(..TICK_W);
                self.narrow_in.drain(..TICK_N);
                if matches!(self.state, ClassifierState::Done(_)) {
                    break;
                }
            }
        }
        self.state
    }

    /// Same as [`Classifier::push`] but starting from the wide baseband (the
    /// DDC output, `wide_rate()` samples/s). Lets tests run hours of
    /// equivalent signal cheaply.
    #[doc(hidden)]
    pub fn push_wide_baseband(&mut self, x: &[Complex32]) -> ClassifierState {
        for blk in x.chunks(65_536 / 2) {
            if matches!(self.state, ClassifierState::Done(_)) {
                break;
            }
            let start = self.wide_in.len();
            self.wide_in.extend_from_slice(blk);
            self.nf_tmp.clear();
            self.nfir.process_complex(&self.wide_in[start..], &mut self.nf_tmp);
            self.narrow_in
                .extend(self.nf_tmp.as_chunks::<2>().0.iter().map(|p| Complex32::new(p[0], p[1])));
            while self.wide_in.len() >= TICK_W && self.narrow_in.len() >= TICK_N {
                self.tick();
                self.wide_in.drain(..TICK_W);
                self.narrow_in.drain(..TICK_N);
                if matches!(self.state, ClassifierState::Done(_)) {
                    break;
                }
            }
        }
        self.state
    }

    /// Diagnostics: (Hz from the VFO of the strongest unmasked bin in the
    /// activity window, its smoothed level relative to the threshold, narrow
    /// activity, wide activity) for the last tick.
    #[doc(hidden)]
    pub fn debug_activity(&self) -> (f64, f64, bool, bool) {
        self.last_activity
    }

    /// Diagnostics: the last analysis rejected as not-a-transmission.
    #[doc(hidden)]
    pub fn debug_last_rejected(&self) -> Option<Classification> {
        self.last_rejected
    }

    #[doc(hidden)]
    pub fn wide_rate(&self) -> f64 {
        self.wide_rate
    }

    /// Current noise density estimate, dBFS/Hz (`None` before the first spectra).
    pub fn noise_dbfs_per_hz(&self) -> Option<f32> {
        let d = self.floor_n / (self.narrow_rate / FFT_LEN as f64);
        (self.floor_init && d > 0.0).then(|| (10.0 * d.log10()) as f32)
    }

    fn clear_accumulation(&mut self) {
        self.run_len = 0;
        self.run_n.fill(0.0);
        self.run_w.fill(0.0);
        self.acc_n.fill(0.0);
        self.acc_w.fill(0.0);
        self.acc_ticks = 0;
        self.nsamp.clear();
        self.wsamp.clear();
        self.nseg.clear();
        self.wseg.clear();
    }

    fn end_run(&mut self) {
        if self.run_len >= MIN_RUN_TICKS || (self.quick && self.run_len > 0) {
            for (a, r) in self.acc_n.iter_mut().zip(&self.run_n) {
                *a += r;
            }
            for (a, r) in self.acc_w.iter_mut().zip(&self.run_w) {
                *a += r;
            }
            self.acc_ticks += self.run_len;
            if !self.quick {
                // Each analysis window spans two ticks, so activity outlasts the
                // transmission by one tick: drop the last two ticks' samples.
                let tn = self.last_app.0.min(2) * TICK_N;
                let tw = self.last_app.1.min(2) * TICK_W;
                self.nsamp.truncate(self.nsamp.len().saturating_sub(tn).max(self.run_ns));
                self.wsamp.truncate(self.wsamp.len().saturating_sub(tw).max(self.run_ws));
            }
        } else {
            self.nsamp.truncate(self.run_ns);
            self.wsamp.truncate(self.run_ws);
        }
        if self.nseg.last() == Some(&self.nsamp.len()) {
            self.nseg.pop();
        }
        if self.wseg.last() == Some(&self.wsamp.len()) {
            self.wseg.pop();
        }
        self.last_app = (0, 0);
        self.run_len = 0;
        self.run_n.fill(0.0);
        self.run_w.fill(0.0);
    }

    fn tick(&mut self) {
        self.hist.copy_within(TICK_N.., 0);
        self.hist[FFT_LEN - TICK_N..].copy_from_slice(&self.narrow_in[..TICK_N]);
        self.ticks += 1;
        if self.ticks < 3 {
            // Window not yet full of real data / filter transients.
            return;
        }
        let norm = 1.0 / (FFT_LEN as f64 * self.w2);
        psd_into(&*self.fft, &self.win, &mut self.fbuf, &mut self.fscratch, &self.hist, norm, &mut self.tick_n, false);
        self.tick_w.fill(0.0);
        for f in 0..WIDE_FRAMES {
            let src = &self.wide_in[f * FFT_LEN..(f + 1) * FFT_LEN];
            psd_into(&*self.fft, &self.win, &mut self.fbuf, &mut self.fscratch, src, norm / WIDE_FRAMES as f64, &mut self.tick_w, true);
        }

        // Floors and activity.
        let (nr, wr) = (self.narrow_rate, self.wide_rate);
        // Wide floor first: the narrow band may be fully occupied.
        smooth_into(&self.tick_w, WIDE_SMOOTH, &mut self.smooth);
        let pw = percentile_range(&self.smooth, wr, USABLE * wr, FLOOR_PERCENTILE, &mut self.sel);
        let fwid = noise_mean(&self.tick_w, wr, pw, &mut self.smooth);
        smooth_into(&self.tick_n, NARROW_SMOOTH, &mut self.smooth);
        let pn = percentile_range(&self.smooth, nr, USABLE * nr, FLOOR_PERCENTILE, &mut self.sel);
        let fnar = noise_mean(&self.tick_n, nr, pn, &mut self.smooth).min(fwid / NARROW_DECIM as f64);
        smooth_into(&self.tick_n, NARROW_SMOOTH, &mut self.smooth);
        let (sa, sb) = (freq_bin(-self.search_hz, nr), freq_bin(self.search_hz, nr));
        let fnow = if self.floor_init { self.floor_n } else { fnar };
        // Steady narrow lines (internal spurs, an idle carrier) are not
        // "a transmission starting": a narrow line present in every tick for
        // ~3 s is masked from the activity test. Narrow = the bin is 6 dB
        // above the 21-bin average around it (a line's power is spread over
        // ~2 of the 21 bins).
        let (la, lb) = (freq_bin(-NARROW_SEARCH_HZ - 2_000.0, nr), freq_bin(NARROW_SEARCH_HZ + 2_000.0, nr));
        self.line_age_next.fill(0);
        for k in la.max(2)..=lb.min(FFT_LEN - 3) {
            let v = self.tick_n[k];
            if v > fnow * 10.0 && v >= self.tick_n[k - 1] && v >= self.tick_n[k + 1] && v > 4.0 * self.smooth[k] {
                let prev = self.line_age[k - 2..=k + 2].iter().copied().max().unwrap_or(0);
                self.line_age_next[k] = prev.saturating_add(1);
            }
        }
        std::mem::swap(&mut self.line_age, &mut self.line_age_next);
        // Against both the learnt floor and this tick's own floor: broadband
        // impulses raise the whole spectrum and so are not "signal".
        let thr_n = fnow.max(fnar) * 10f64.powf(ACTIVE_DB / 10.0);
        let steady = |k: usize| {
            let a = k.saturating_sub(STEADY_MASK_BINS);
            let b = (k + STEADY_MASK_BINS).min(FFT_LEN - 1);
            self.line_age[a..=b].iter().any(|&g| g >= STEADY_TICKS)
        };
        // A bin is active above the noise threshold *and* 6 dB above the
        // learnt background (steady structure: lines, humps, combs).
        let bgf = 10f64.powf(ACTIVE_DB / 10.0);
        let lvl_n = |k: usize| self.smooth[k] / thr_n.max(self.bg_n[k] * bgf);
        let active_n = (sa..=sb).any(|k| lvl_n(k) > 1.0 && !steady(k));
        if let Some(k) = (sa..=sb).filter(|&k| !steady(k)).max_by(|&a, &b| lvl_n(a).total_cmp(&lvl_n(b))) {
            self.last_activity = (bin_freq(k, nr), lvl_n(k), active_n, false);
        }
        // The narrow smoothed PSD is learnt below, once the wide test has
        // also found the tick idle.
        std::mem::swap(&mut self.smooth, &mut self.bg_tmp);
        smooth_into(&self.tick_w, WIDE_SMOOTH, &mut self.smooth);
        let fwnow = if self.floor_init { self.floor_w } else { fwid };
        let thr_w = fwnow.max(fwid) * 10f64.powf(ACTIVE_DB / 10.0);
        // Wide activity: one contiguous region (gaps up to 4 kHz) at least
        // 40 kHz wide, above the noise and the learnt background, that covers
        // the VFO (+-20 kHz): a broadcast station on the VFO, not steady
        // structure or a neighbour somewhere in the +-150 kHz view.
        let (wa, wb) = (freq_bin(-WIDE_ACTIVE_SPAN_HZ, wr), freq_bin(WIDE_ACTIVE_SPAN_HZ, wr));
        let (va, vb) = (freq_bin(-WIDE_SEARCH_HZ, wr), freq_bin(WIDE_SEARCH_HZ, wr));
        let gap = (4_000.0 / (wr / FFT_LEN as f64)) as usize;
        let mut active_w = false;
        let mut run: Option<(usize, usize)> = None;
        let mut close = |r: (usize, usize)| {
            let w = (r.1 - r.0 + 1) as f64 * wr / FFT_LEN as f64;
            if w >= WIDE_ACTIVE_MIN_HZ && r.0 <= vb && r.1 >= va {
                active_w = true;
            }
        };
        for k in wa..=wb {
            if self.smooth[k] > thr_w.max(self.bg_w[k] * bgf) {
                run = match run {
                    Some((a, e)) if k - e <= gap + 1 => Some((a, k)),
                    Some(r) => {
                        close(r);
                        Some((k, k))
                    }
                    None => Some((k, k)),
                };
            }
        }
        if let Some(r) = run {
            close(r);
        }
        // Learn the backgrounds only on idle ticks (no activity of either
        // kind): a transmission on the VFO (a broadcast station in a quiet
        // passage is only a carrier and pilot lines, not a wide region) must
        // never become background.
        if !active_n && !active_w {
            for (b, &v) in self.bg_w.iter_mut().zip(self.smooth.iter()) {
                *b = if *b == 0.0 { v } else { *b + BG_ALPHA * (v - *b) };
            }
            for (b, &v) in self.bg_n.iter_mut().zip(self.bg_tmp.iter()) {
                *b = if *b == 0.0 { v } else { *b + BG_ALPHA * (v - *b) };
            }
        }
        self.last_activity.3 = active_w;
        if self.floor_init {
            self.floor_n += FLOOR_EMA * (fnar - self.floor_n);
            self.floor_w += FLOOR_EMA * (fwid - self.floor_w);
        } else {
            self.floor_n = fnar;
            self.floor_w = fwid;
            self.floor_init = true;
        }

        if self.quick || active_n || active_w {
            if self.run_len == 0 {
                self.run_ns = self.nsamp.len();
                self.run_ws = self.wsamp.len();
                self.nseg.push(self.nsamp.len());
                self.wseg.push(self.wsamp.len());
            }
            self.run_len += 1;
            for (a, v) in self.run_n.iter_mut().zip(&self.tick_n) {
                *a += v;
            }
            for (a, v) in self.run_w.iter_mut().zip(&self.tick_w) {
                *a += v;
            }
            // The first tick of a run may start before the transmission: its
            // samples are not kept (streaming mode).
            let keep = self.quick || self.run_len > 1;
            if keep && self.nsamp.len() + TICK_N <= self.ncap {
                self.nsamp.extend_from_slice(&self.hist[FFT_LEN - TICK_N..]);
                self.last_app.0 += 1;
            } else {
                self.last_app.0 = 0;
            }
            if keep && self.wsamp.len() + TICK_W <= self.wcap {
                self.wsamp.extend_from_slice(&self.wide_in[..TICK_W]);
                self.last_app.1 += 1;
            } else {
                self.last_app.1 = 0;
            }
        } else if self.run_len > 0 {
            self.end_run();
        }

        let valid_run = if self.run_len >= MIN_RUN_TICKS || self.quick { self.run_len } else { 0 };
        let have = self.acc_ticks + valid_run;
        if have >= self.need_ticks {
            self.end_run();
            let n = self.acc_ticks as f64;
            let mut npsd: Vec<f64> = self.acc_n.iter().map(|v| v / n).collect();
            let mut wpsd: Vec<f64> = self.acc_w.iter().map(|v| v / n).collect();
            // Streaming: analyse what is new. The learnt background's excess
            // over the noise (steady humps, combs, lines) is taken out; the
            // noise floor itself stays, so floor and SNR estimates are intact.
            if !self.quick {
                for (p, &b) in npsd.iter_mut().zip(self.bg_n.iter()) {
                    *p = (*p - (b - self.floor_n).max(0.0)).max(0.1 * self.floor_n);
                }
                for (p, &b) in wpsd.iter_mut().zip(self.bg_w.iter()) {
                    *p = (*p - (b - self.floor_w).max(0.0)).max(0.1 * self.floor_w);
                }
            }
            let v = analyze(&npsd, &wpsd, (&self.nsamp, &self.nseg), (&self.wsamp, &self.wseg), nr, wr, self.channel_half, self.am_in_band());
            // Nothing recognisable (no signal, a bare line, or an Unknown
            // with no real guess behind it) is not the transmission being
            // waited for.
            let nothing = matches!(v.kind, SignalKind::NoSignal | SignalKind::Carrier)
                || (v.kind == SignalKind::Unknown && v.confidence < UNKNOWN_BELOW);
            if nothing && !self.quick {
                self.last_rejected = Some(finish(v, self.hint, self.plausible));
                // Not a transmission: nothing there, or only an unmodulated
                // line (an internal spur or an idle carrier; a genuine
                // continuous carrier is classified on request with `quick`).
                // What made the ticks active is steady structure: it becomes
                // part of the learnt background. Forget the rest, keep waiting.
                smooth_into(&npsd, NARROW_SMOOTH, &mut self.bg_tmp);
                for (b, &v) in self.bg_n.iter_mut().zip(self.bg_tmp.iter()) {
                    *b = b.max(v);
                }
                smooth_into(&wpsd, WIDE_SMOOTH, &mut self.bg_tmp);
                for (b, &v) in self.bg_w.iter_mut().zip(self.bg_tmp.iter()) {
                    *b = b.max(v);
                }
                self.clear_accumulation();
            } else {
                let mut c = finish(v, self.hint, self.plausible);
                // A channel width given by the caller bounds the suggestion.
                if self.search_hz < NARROW_SEARCH_HZ {
                    let w = (2.0 * (self.search_hz - 500.0)) as f32;
                    c.bandwidth_hz = c.bandwidth_hz.map(|b| b.min(w.max(b.min(w))));
                }
                self.state = ClassifierState::Done(c);
                return;
            }
        }
        self.state = if have > 0 {
            let active_s = (have * TICK_N) as f64 / nr;
            ClassifierState::Collecting {
                progress: (have as f32 / self.need_ticks as f32).min(1.0),
                active_s: active_s as f32,
                noise_dbfs_per_hz: self.noise_dbfs_per_hz(),
            }
        } else {
            ClassifierState::Waiting { noise_dbfs_per_hz: self.noise_dbfs_per_hz() }
        };
    }
}

fn bh(i: usize, n: usize) -> f64 {
    let t = 2.0 * PI * i as f64 / n as f64;
    0.35875 - 0.48829 * t.cos() + 0.14128 * (2.0 * t).cos() - 0.01168 * (3.0 * t).cos()
}

/// Windowed power spectrum of `x` (FFT_LEN samples), fftshifted, times
/// `scale`, written to or added into `out`.
#[allow(clippy::too_many_arguments)]
fn psd_into(
    fft: &dyn Fft<f32>,
    win: &[f32],
    buf: &mut [Complex32],
    scratch: &mut [Complex32],
    x: &[Complex32],
    scale: f64,
    out: &mut [f64],
    add: bool,
) {
    for ((b, &v), &w) in buf.iter_mut().zip(x).zip(win) {
        *b = v * w;
    }
    fft.process_with_scratch(buf, scratch);
    let n = buf.len();
    for (i, o) in out.iter_mut().enumerate() {
        let p = buf[(i + n / 2) % n].norm_sqr() as f64 * scale;
        if add {
            *o += p;
        } else {
            *o = p;
        }
    }
}

fn smooth_into(src: &[f64], k: usize, dst: &mut [f64]) {
    let n = src.len();
    let h = k / 2;
    let mut sum: f64 = src[..=h.min(n - 1)].iter().sum();
    let mut cnt = h.min(n - 1) + 1;
    for i in 0..n {
        dst[i] = sum / cnt as f64;
        let add = i + h + 1;
        if add < n {
            sum += src[add];
            cnt += 1;
        }
        if i >= h {
            sum -= src[i - h];
            cnt -= 1;
        }
    }
}

/// Unbiased noise level per bin: mean of the usable bins that are not more
/// than 3 dB above the percentile estimate `pct` after light smoothing (so
/// signal bins are excluded but the noise distribution is not truncated).
fn noise_mean(psd: &[f64], rate: f64, pct: f64, sm: &mut [f64]) -> f64 {
    smooth_into(psd, 7, sm);
    let (a, b) = (freq_bin(-USABLE * rate, rate), freq_bin(USABLE * rate, rate));
    let cut = pct * 2.0;
    let (mut sum, mut n) = (0.0, 0usize);
    for k in a..=b {
        if sm[k] <= cut {
            sum += psd[k];
            n += 1;
        }
    }
    if n < 16 {
        pct
    } else {
        sum / n as f64
    }
}

fn percentile_range(v: &[f64], rate: f64, half_hz: f64, p: f64, sel: &mut Vec<f64>) -> f64 {
    let (a, b) = (freq_bin(-half_hz, rate), freq_bin(half_hz, rate));
    sel.clear();
    sel.extend_from_slice(&v[a..=b]);
    let k = ((sel.len() - 1) as f64 * p) as usize;
    let (_, m, _) = sel.select_nth_unstable_by(k, |x, y| x.total_cmp(y));
    m.max(1e-30)
}

// ---------------------------------------------------------------------------
// Analysis
// ---------------------------------------------------------------------------

struct Verdict {
    kind: SignalKind,
    confidence: f32,
    runner_up: Option<SignalKind>,
    bandwidth: Option<f32>,
    centre: Option<f64>,
    snr_db: f64,
    occ_bw: f64,
    features: Features,
    noise: Option<f64>,
    width: Option<WidthEstimate>,
}

fn no_signal(confidence: f64, features: Features) -> Verdict {
    Verdict {
        kind: SignalKind::NoSignal,
        confidence: confidence as f32,
        runner_up: None,
        bandwidth: None,
        centre: None,
        snr_db: features.snr_db as f64,
        occ_bw: 0.0,
        features,
        noise: None,
        width: None,
    }
}

fn kind_bit(k: SignalKind) -> u32 {
    1 << (k as u32)
}

fn finish(mut v: Verdict, hint: Option<Mode>, plausible: u32) -> Classification {
    // Implausible in this band: needs strong evidence.
    let real = !matches!(v.kind, SignalKind::Carrier | SignalKind::NoSignal | SignalKind::Unknown);
    if real && plausible & kind_bit(v.kind) == 0 && v.confidence < 0.9 {
        v.runner_up = Some(v.kind);
        v.kind = SignalKind::Unknown;
        v.bandwidth = None;
    }
    let ambiguous = matches!(v.kind, SignalKind::Carrier | SignalKind::NoSignal | SignalKind::Unknown)
        || (v.confidence < LOW_CONFIDENCE && !v.kind.is_digital());
    let (mode, by_hint) = match (ambiguous, hint) {
        (true, Some(h)) => (Some(h), true),
        _ => (v.kind.mode(), false),
    };
    let bandwidth = if by_hint {
        if v.kind.mode() == mode { v.bandwidth } else { mode.map(|m| m.default_bandwidth()) }
    } else {
        v.bandwidth
    };
    Classification {
        kind: v.kind,
        confidence: v.confidence,
        runner_up: v.runner_up,
        mode,
        decided_by_hint: by_hint,
        bandwidth_hz: bandwidth,
        centre_offset_hz: v.centre,
        snr_db: v.snr_db as f32,
        occupied_bw_hz: v.occ_bw as f32,
        features: v.features,
        noise_dbfs_per_hz: v.noise.filter(|&d| d > 0.0).map(|d| (10.0 * d.log10()) as f32),
        peak_deviation_hz: v.width.and_then(|w| w.peak_deviation_hz),
        audio_top_hz: v.width.and_then(|w| w.audio_top_hz),
        width_evidence_s: v.width.map_or(0.0, |w| w.modulated_s),
        width_provisional: v.width.is_none_or(|w| w.provisional),
    }
}

type Segments<'a> = (&'a [Complex32], &'a [usize]);

#[allow(clippy::too_many_arguments)]
fn analyze(
    npsd: &[f64],
    wpsd: &[f64],
    (narrow, nseg): Segments,
    (wide, wseg): Segments,
    nr: f64,
    wr: f64,
    channel_half: Option<f64>,
    am_in_band: bool,
) -> Verdict {
    let mut sel = Vec::new();
    let nbin = nr / FFT_LEN as f64;
    let wbin = wr / FFT_LEN as f64;
    let mut sm = vec![0.0; FFT_LEN];
    let wfloor = noise_mean(wpsd, wr, percentile_range(wpsd, wr, USABLE * wr, FLOOR_PERCENTILE, &mut sel), &mut sm);
    // The narrow band (+-25 kHz) can be entirely occupied (adjacent 25 kHz
    // carriers): then its own "floor" is the neighbours. The wide band sees
    // eight times more spectrum; use whichever noise density is lower.
    let nfloor_own = noise_mean(npsd, nr, percentile_range(npsd, nr, USABLE * nr, FLOOR_PERCENTILE, &mut sel), &mut sm);
    let nfloor = nfloor_own.min(wfloor / wbin * nbin);
    let noise = Some(nfloor / nbin);
    // Wide pass: broadcast FM?
    if let Some(reg) = find_region(wpsd, wr, wfloor, WIDE_THRESHOLD_DB, 9, 8, (-WIDE_SEARCH_HZ, WIDE_SEARCH_HZ)) {
        let seg = pick_segment(&split_valleys(wpsd, reg, 33, VALLEY_DB), wr);
        let occ = occupied(wpsd, wr, wfloor, seg);
        if occ.hi - occ.lo > WFM_MIN_OCC_HZ && occ.snr_db > MIN_SNR_DB && wide.len() > FFT_LEN {
            let mut v = wfm_verdict(&occ, wide, wseg, wr, wfloor);
            v.noise = noise;
            return neighbour(low_confidence_is_unknown(v), channel_half);
        }
    }

    // Narrow pass.
    let bin = nbin;
    let search = channel_half.map_or(NARROW_SEARCH_HZ, |c| (c + 500.0).min(NARROW_SEARCH_HZ));
    let near = channel_half.unwrap_or(NEIGHBOUR_MIN_HZ);
    let Some(reg0) = find_region_by(npsd, nr, nfloor, NARROW_THRESHOLD_DB, 7, (400.0 / bin) as usize, (-search, search), Some(near)) else {
        let mut v = no_signal(0.9, Features { snr_db: f32::NEG_INFINITY, ..Features::default() });
        v.noise = noise;
        return v;
    };
    // A comb of equally spaced lines (FM or AM by a steady tone) is one
    // emission even though the gaps between its lines are empty; otherwise
    // split the region at deep valleys and keep the part at the VFO.
    let comb = find_comb(npsd, nr, nfloor);
    let reg = match comb {
        Some((a, b)) if a <= reg0.1 && b >= reg0.0 => (reg0.0.min(a), reg0.1.max(b)),
        _ => pick_segment(&split_valleys(npsd, reg0, ((1_000.0 / bin) as usize).max(7), VALLEY_DB), nr),
    };
    let occ = occupied(npsd, nr, nfloor, reg);
    let occ_bw = occ.hi - occ.lo;
    let (k0, k1) = (freq_bin(occ.lo, nr), freq_bin(occ.hi, nr));
    let kp = (k0..=k1).max_by(|&a, &b| npsd[a].total_cmp(&npsd[b])).unwrap_or(k0);
    // Evidence of modulation sidebands: excess power in the detected region
    // away from the strongest line, relative to the noise there.
    let (rs, re) = reg;
    let (mut side_ex, mut side_n) = (0.0f64, 0usize);
    for (k, &v) in npsd.iter().enumerate().take(re + 1).skip(rs) {
        if k.abs_diff(kp) > 6 {
            side_ex += v - nfloor;
            side_n += 1;
        }
    }
    let sideband_snr_db = if side_n > 0 { 10.0 * (side_ex.max(1e-30) / (nfloor * side_n as f64)).log10() } else { -30.0 };
    let (reg_lo, reg_hi) = (bin_freq(rs, nr) - bin / 2.0, bin_freq(re, nr) + bin / 2.0);
    // Sideband symmetry around the strongest line (AM: ~0 dB; SSB: large).
    let below: f64 = (rs..kp.saturating_sub(6).max(rs)).map(|k| (npsd[k] - nfloor).max(0.0)).sum();
    let above: f64 = ((kp + 7).min(re + 1)..=re).map(|k| (npsd[k] - nfloor).max(0.0)).sum();
    let symmetry_db = 10.0 * ((below + 1e-30) / (above + 1e-30)).log10();
    let line: f64 = (kp.saturating_sub(4)..=(kp + 4).min(npsd.len() - 1)).map(|k| (npsd[k] - nfloor).max(0.0)).sum();
    let carrier_fraction = (line / occ.excess).min(1.0);
    let fpeak = bin_freq(kp, nr) + parabolic(npsd, kp) * bin;
    let carrier_position = if occ_bw > 0.0 { (fpeak - occ.lo) / occ_bw } else { 0.5 };
    let third = occ_bw / 3.0;
    let band = |a: f64, b: f64| -> f64 { (freq_bin(a, nr)..=freq_bin(b, nr)).map(|k| (npsd[k] - nfloor).max(0.0)).sum::<f64>() };
    let tilt_db = 10.0 * ((band(occ.lo, occ.lo + third) + 1e-30) / (band(occ.hi - third, occ.hi) + 1e-30)).log10();

    // The envelope is measured through a filter around the signal. It must
    // not cut into the signal: filtering an FM signal to part of its band
    // turns it into AM (FM-to-AM conversion). When the 99 % band is little
    // more than a line (a strong residual carrier, a weak signal whose
    // sidebands are under the noise: board, NFM at 173.761 MHz at 5 dB
    // channel S/N read m = 0.08-0.19 through a 1.2 kHz filter) the filter
    // spans a whole narrow channel around the carrier instead.
    let carrier_led = carrier_fraction > CARRIER_FRACTION_AM || occ_bw < ENV_MIN_HALF_HZ;
    let (centre_band, half) = if carrier_led {
        (fpeak, (occ_bw / 2.0 * 1.3 + 300.0).max(ENV_MIN_HALF_HZ).min(0.45 * nr))
    } else {
        ((occ.lo + occ.hi) / 2.0, (occ_bw / 2.0 * 1.3 + 300.0).min(0.45 * nr))
    };
    // Never wider than the channel: a neighbour's energy stays out.
    let half = channel_half.map_or(half, |c| half.min(c));
    let (p, skip) = band_power(narrow, nr, centre_band, half);
    let noise_in = nfloor / bin * 2.0 * half;
    let m = envelope_index(&p, nseg, skip, noise_in);
    // The noise estimate is good to about +-0.2 dB; at low S/N the corrected
    // index depends strongly on it. Its range over that uncertainty decides
    // how sure "constant" or "modulated" is.
    let m_lo = envelope_index(&p, nseg, skip, noise_in * NOISE_UNCERTAINTY);
    let m_hi = envelope_index(&p, nseg, skip, noise_in / NOISE_UNCERTAINTY);
    let sym = symbol_line(&p[skip.min(p.len())..], nr);
    let ampm = am_pm_balance(narrow, nseg, nr, centre_band, half, noise_in).unwrap_or_default();
    let db = |v: f64| 10.0 * v.max(1e-30).log10();
    // Voice-band envelope and phase modulation over their noise, and the
    // envelope against the phase.
    let am_excess_db = db(ampm.am_voice - ampm.am_noise) - db(ampm.am_noise);
    // Voice-band envelope over its noise as a plain ratio (0 dB: nothing).
    // Meaningful only with the signal over the noise in the filter (below,
    // the envelope of noise itself departs from white).
    let am_ratio_db = if db(ampm.snr) >= WEAK_ENVELOPE_MIN_SNR_DB { db(ampm.am_voice) - db(ampm.am_noise) } else { 0.0 };
    let pm_excess_db = db(ampm.pm_voice - ampm.pm_noise) - db(ampm.pm_noise);
    let am_pm_db = db(ampm.am_voice) - db(ampm.pm_voice);

    let features = Features {
        wide: false,
        occupied_bw_hz: occ_bw as f32,
        occupied_lo_hz: occ.lo as f32,
        occupied_hi_hz: occ.hi as f32,
        centroid_hz: occ.centroid as f32,
        flatness_db: occ.flatness_db as f32,
        envelope_mod_index: m as f32,
        carrier_fraction: carrier_fraction as f32,
        carrier_offset_hz: fpeak as f32,
        carrier_position: carrier_position as f32,
        tilt_db: tilt_db as f32,
        symbol_rate_hz: sym.map(|s| s.0 as f32),
        symbol_line_db: sym.map(|s| s.1 as f32).unwrap_or(0.0),
        snr_db: occ.snr_db as f32,
        symmetry_db: symmetry_db as f32,
        envelope_mod_index_lo: m_lo as f32,
        envelope_mod_index_hi: m_hi as f32,
        am_pm_db: am_pm_db as f32,
        am_band_db: am_excess_db as f32,
        pm_band_db: pm_excess_db as f32,
        ampm_noise_db: ampm.tone_db as f32,
        filter_snr_db: db(ampm.snr) as f32,
    };
    if occ.snr_db < MIN_SNR_DB {
        let mut v = no_signal(conf(MIN_SNR_DB - occ.snr_db, 0.0, 1.0), features);
        v.noise = noise;
        return v;
    }
    let snr_c = snr_conf(occ.snr_db);
    let mut v = Verdict {
        kind: SignalKind::NoSignal,
        confidence: 0.0,
        runner_up: None,
        bandwidth: None,
        centre: None,
        snr_db: occ.snr_db,
        occ_bw,
        features,
        noise,
        width: None,
    };
    // Constant envelope, judged at the top of the index's range; modulated,
    // at the bottom: within the noise uncertainty neither is sure.
    let c_const = conf(M_THRESHOLD - m_hi, 0.0, 0.015);
    let c_mod = conf(m_lo - M_THRESHOLD, 0.0, 0.015);
    // Modulation measured directly, in the voice band, through the channel
    // filter (see `am_pm_balance`):
    // * amplitude modulation: the envelope above its noise, and not far
    //   below the phase modulation (a transmitter's incidental phase
    //   modulation is of the same order; FM's envelope stays at its noise).
    //   Envelope variation outside the voice band (fading, a beat, bursts)
    //   counts for nothing.
    // * frequency modulation: a sub-audible tone (a line in the phase
    //   spectrum), or voice-band phase modulation with a flat envelope. The
    //   phase is trusted only with a clean S/N in the filter (below it,
    //   noise clicks make phase wander of their own).
    let fsnr_db = db(ampm.snr);
    let c_am = conf(am_excess_db, AM_EXCESS_DB, 0.7)
        // A very strong envelope modulation is AM even with a strong
        // incidental phase modulation (board: aircraft at 51 dB S/N read
        // envelope +23 dB, phase +33 dB; a ground station's first second
        // after key-up, envelope +29.5 dB, phase +43 dB while its
        // frequency settles); FM's converted envelope stays within ~7 dB of
        // its noise.
        .min(conf(am_pm_db, AM_PM_MIN_DB - 0.5 * (am_excess_db - 8.0).max(0.0), 1.0))
        .min(conf(fsnr_db, AM_MIN_FILTER_SNR_DB, 1.0));
    let c_tone = conf(ampm.tone_db, TONE_LINE_DB, 1.5)
        .min(conf(ampm.tone_over_noise_db, TONE_OVER_NOISE_DB, 1.5))
        .min(conf(fsnr_db, FM_MIN_FILTER_SNR_DB - 4.0, 1.0));
    let c_fm_voice = conf(pm_excess_db, FM_PM_EXCESS_DB, 1.5)
        .min(conf(-am_pm_db, FM_PM_OVER_AM_DB, 1.5))
        .min(conf(-am_excess_db, -FM_MAX_AM_EXCESS_DB, 1.0))
        .min(conf(fsnr_db, FM_MIN_FILTER_SNR_DB, 1.0));
    let c_fm = c_tone.max(c_fm_voice);
    // Single sideband speech moves the envelope and the phase about alike
    // (no carrier to hold the phase): envelope modulation, the phase within
    // what FM's converted envelope never reaches, a clean S/N.
    let c_ssb = conf(am_excess_db, AM_EXCESS_DB, 0.7)
        .min(conf(am_pm_db, SSB_PM_MIN_DB, 1.0))
        .min(conf(fsnr_db, SSB_MIN_FILTER_SNR_DB, 1.0));
    // Where the band says AM (the plausible set holds it), a carrier whose
    // envelope is modulated over its noise (the envelope index, as before
    // round 9) is AM evidence too, with the confidence it had then: weak AM
    // voice there carries too little envelope modulation in the voice band
    // to clear the strict test, and the hint would name it anyway. Strict
    // FM evidence (a sub-audible tone, voice-band phase with a flat
    // envelope) still wins. Elsewhere only the strict test counts.
    let c_am_band = if am_in_band { c_mod.min(conf(carrier_fraction - CARRIER_FRACTION_AM, 0.0, 0.05)) } else { 0.0 };
    let strict_am = c_am >= 0.5;
    let am_evidence = strict_am || (c_am_band >= 0.5 && c_fm < 0.5);
    let c_am = if strict_am { c_am } else { c_am.max(c_am_band) };
    let fm_evidence = !am_evidence && c_fm >= 0.5;
    let digital = sym.filter(|&(rate, db)| {
        db >= LINE_DB
            && m >= M_THRESHOLD
            && carrier_fraction < CARRIER_FRACTION_AM
            && occ_bw >= 0.85 * rate
            && occ_bw <= 1.8 * rate
    });

    if comb.is_none()
        && carrier_fraction > CARRIER_DOMINANT
        && ((occ_bw < CARRIER_MAX_OCC_HZ || sideband_snr_db < 3.0) && side_ex < 0.02 * occ.excess
            // A line with nothing measurable on it (its sidebands, if any,
            // carry neither envelope nor phase modulation above the noise).
            || occ_bw < SSB_MIN_OCC_HZ)
        && !am_evidence
        && !fm_evidence
        && am_ratio_db < WEAK_ENVELOPE_DB
    {
        // A carrier with nothing measurable on it: AM and FM look alike
        // (an envelope that varies outside the voice band is fading, not
        // modulation).
        v.kind = SignalKind::Carrier;
        v.confidence = (1.0 - c_am.max(c_fm)).min(snr_c) as f32;
        v.centre = Some(fpeak);
        // A line of a stereo broadcast station (carrier in a quiet passage,
        // or one of its pilot sidebands): lines on a 19 kHz grid around it.
        if let Some(carrier) = pilot_comb(wpsd, wr, wfloor, fpeak) {
            v.kind = SignalKind::Wfm;
            v.confidence = 0.8;
            v.runner_up = Some(SignalKind::Carrier);
            v.centre = Some(carrier);
            v.bandwidth = Some(180_000.0);
            v.features.wide = true;
        }
    } else if let Some((rate, db)) = digital {
        let tetra = (rate - TETRA_SYMBOL_RATE).abs() <= TETRA_RATE_TOLERANCE;
        v.kind = if tetra { SignalKind::Tetra } else { SignalKind::Digital };
        let c = conf(db - LINE_DB, 0.0, 1.5).min(c_mod).min(snr_c);
        v.confidence = c as f32;
        v.centre = Some(occ.centroid);
        v.bandwidth = Some((occ_bw * 1.05) as f32);
    } else if fm_evidence {
        v.kind = SignalKind::Nfm;
        let c = c_fm.min(snr_c);
        v.confidence = c as f32;
        v.runner_up = if c < 0.8 { Some(SignalKind::Unknown) } else { None };
        v.centre = Some(if carrier_fraction > CARRIER_DOMINANT { fpeak } else { occ.centroid });
        v.bandwidth = Some(snap(occ_bw * 1.4, &[6_250.0, 8_330.0, 10_000.0, 12_500.0, 16_000.0, 20_000.0, 25_000.0, 30_000.0]) as f32);
    } else if m < M_THRESHOLD && !(carrier_fraction > CARRIER_DOMINANT && occ_bw < SSB_MIN_OCC_HZ) {
        // Constant envelope over a band wider than a line (a lone line's
        // envelope says nothing about FM).
        v.kind = SignalKind::Nfm;
        let c = c_const.min(snr_c);
        v.confidence = c as f32;
        v.runner_up = if c < 0.8 { Some(SignalKind::Am) } else { None };
        v.centre = Some(occ.centroid);
        v.bandwidth = Some(snap(occ_bw * 1.4, &[6_250.0, 8_330.0, 10_000.0, 12_500.0, 16_000.0, 20_000.0, 25_000.0, 30_000.0]) as f32);
    } else if am_evidence
        && carrier_fraction > CARRIER_FRACTION_AM
        // A dominant carrier makes the 99 % band little more than the line,
        // so where the line sits in it says nothing (board: AM at 126.3 MHz
        // read position 0.93 with sidebands 3 % of the power); the balance of
        // the power below and above the carrier does.
        // Sidebands seen beside the carrier, or an envelope clearly
        // modulated: a lone line whose envelope varies a little through the
        // narrow-channel filter may be a much wider FM signal (a broadcast
        // carrier in a quiet passage reads m ~0.09 there).
        && (sideband_snr_db >= 3.0 || m_lo >= 2.0 * M_THRESHOLD)
        && (((carrier_position - 0.5).abs() < 0.2 || carrier_fraction > CARRIER_DOMINANT) && symmetry_db.abs() < 6.0
            // A carrier holding >= 90 % of the power with an envelope clearly
            // modulated (even at the low end of its range) is AM, whichever
            // sideband stands out of the noise: SSB has no carrier, and FM
            // has no envelope modulation once measured over its whole band.
            // (twice the threshold: a broadcast carrier in a quiet passage,
            // seen through the narrow-channel filter, reads ~0.09).
            || (carrier_fraction > CARRIER_ALONE && m_lo >= 2.0 * M_THRESHOLD))
    {
        v.kind = SignalKind::Am;
        let c = c_am
            .min(conf(carrier_fraction - CARRIER_FRACTION_AM, 0.0, 0.05))
            .min(snr_c);
        v.confidence = c as f32;
        v.runner_up = if c < 0.8 {
            Some(if m - M_THRESHOLD < 0.03 { SignalKind::Nfm } else { SignalKind::Usb })
        } else {
            None
        };
        v.centre = Some(fpeak);
        // The carrier dominates the 99% band: size the channel on the sidebands.
        let span = 2.0 * (reg_hi - fpeak).max(fpeak - reg_lo).max(occ.hi - fpeak).max(fpeak - occ.lo) * 1.1;
        v.occ_bw = (reg_hi - reg_lo).max(occ_bw);
        v.features.occupied_bw_hz = v.occ_bw as f32;
        v.bandwidth = Some((span / 1000.0).ceil().clamp(4.0, 20.0) as f32 * 1000.0);
    } else if carrier_fraction > CARRIER_FRACTION_AM && occ_bw < SSB_MIN_OCC_HZ {
        // Modulated, with a strong line, but neither a symmetric AM nor a
        // suppressed-carrier SSB: a weak FM signal whose sidebands are under
        // the noise beside its residual carrier, an AM with one sideband
        // lost in noise. Not enough to tell: Unknown, best guess as runner-up.
        v.kind = SignalKind::Unknown;
        // (A weak envelope modulation in the voice band, too weak to tell
        // AM from FM's converted envelope at this S/N: AM is the guess,
        // the hint decides.)
        v.runner_up = Some(if am_evidence || am_ratio_db >= WEAK_ENVELOPE_DB { SignalKind::Am } else { SignalKind::Nfm });
        v.confidence = snr_c.min(0.5) as f32;
        v.centre = Some(fpeak);
    } else if occ_bw > SSB_MAX_OCC_HZ {
        v.kind = SignalKind::Unknown;
        v.confidence = snr_c as f32;
        v.centre = Some(occ.centroid);
        v.bandwidth = Some(occ_bw as f32);
    } else if ssb_flank(npsd, nr, nfloor, reg_lo, reg_hi) {
        // One-sided energy whose slope continues outside the SSB width: the
        // flank of a wide or strong neighbour, not a sideband.
        v.kind = SignalKind::Unknown;
        v.runner_up = Some(if tilt_db >= 0.0 { SignalKind::Usb } else { SignalKind::Lsb });
        v.confidence = snr_c.min(0.5) as f32;
        v.centre = Some(occ.centroid);
    } else if c_ssb < 0.5 || fm_evidence {
        // Without envelope modulation in the voice band it is not SSB.
        v.kind = SignalKind::Unknown;
        v.runner_up = Some(if tilt_db >= 0.0 { SignalKind::Usb } else { SignalKind::Lsb });
        v.confidence = snr_c.min(0.5) as f32;
        v.centre = Some(occ.centroid);
    } else {
        let side = (centre_band / (occ_bw / 2.0).max(100.0)).clamp(-1.0, 1.0);
        let score = (tilt_db / 4.0).clamp(-1.5, 1.5) + 0.5 * side;
        let usb = score >= 0.0;
        v.kind = if usb { SignalKind::Usb } else { SignalKind::Lsb };
        // Not AM: no carrier, or the strongest line is off-centre, or the
        // spectrum is one-sided (pitch harmonics make lines in SSB speech).
        let not_am = conf(CARRIER_FRACTION_AM - carrier_fraction, 0.0, 0.05)
            .max(conf((carrier_position - 0.5).abs() - 0.2, 0.0, 0.05))
            .max(conf(symmetry_db.abs() - 6.0, 0.0, 1.5));
        let c = c_mod.min(c_ssb).min(not_am).min(conf(score.abs(), 0.4, 0.15)).min(snr_c);
        v.confidence = c as f32;
        v.runner_up = if c < 0.8 { Some(if usb { SignalKind::Lsb } else { SignalKind::Usb }) } else { None };
        let (carrier, far) = if usb { (occ.lo - SSB_LOW_EDGE_HZ, occ.hi) } else { (occ.hi + SSB_LOW_EDGE_HZ, occ.lo) };
        v.centre = Some(carrier);
        v.bandwidth = Some((((far - carrier).abs() / 100.0).ceil() * 100.0 + 100.0).clamp(1_800.0, 4_000.0) as f32);
    }

    // The narrow band only shows part of the signal (it runs into the band
    // edge), or a constant-envelope signal is wider than any NFM channel: it
    // is probably (the flank of) a broadcast station. Decide from the wide
    // spectrum, or say Unknown.
    // Judged on the 99 % occupied band: the threshold region of a strong
    // carrier can reach the edge through low-level skirts (board: 125.625 MHz).
    let cut_off = occ.lo <= -USABLE * nr + EDGE_MARGIN_HZ || occ.hi >= USABLE * nr - EDGE_MARGIN_HZ;
    let too_wide_fm = v.kind == SignalKind::Nfm && occ_bw > NFM_MAX_OCC_HZ;
    if cut_off || too_wide_fm {
        if let Some(reg) = find_region(wpsd, wr, wfloor, 3.0, 33, 16, (reg_lo, reg_hi)) {
            let seg = split_valleys(wpsd, reg, 33, VALLEY_DB)
                .into_iter()
                .filter(|&(a, b)| bin_freq(b, wr) >= reg_lo && bin_freq(a, wr) <= reg_hi)
                .max_by(|x, y| excess(wpsd, wfloor, *x).total_cmp(&excess(wpsd, wfloor, *y)))
                .unwrap_or(reg);
            let wocc = occupied(wpsd, wr, wfloor, seg);
            if wocc.hi - wocc.lo > WFM_MIN_OCC_HZ && wide.len() > FFT_LEN {
                let mut w = wfm_verdict(&wocc, wide, wseg, wr, wfloor);
                // Seen from its flank (or weak): never a confident verdict.
                w.confidence = w.confidence.min(0.6);
                w.runner_up = Some(SignalKind::Unknown);
                w.noise = noise;
                return neighbour(low_confidence_is_unknown(w), channel_half);
            }
        }
        v.runner_up = v.kind.mode().map(|_| v.kind);
        v.kind = SignalKind::Unknown;
        v.confidence = v.confidence.min(0.5);
        v.bandwidth = None;
    }
    // Only the emission at the VFO is classified: one whose centre is
    // further than half the channel (without a channel width: outside its
    // own occupied band, with a margin for a VFO set a little off) is a
    // neighbour. The verdict is "nothing here", the neighbour's kind as the
    // runner-up and its position in the features; never a centre that would
    // move the VFO onto it.
    // (AM: the band of its sidebands, not the 99 % band of its carrier.)
    let accept = channel_half.unwrap_or((occ_bw.max(v.occ_bw) / 2.0 + NEIGHBOUR_MARGIN_HZ).max(NEIGHBOUR_MIN_HZ));
    if v.centre.is_some_and(|c| c.abs() > accept) {
        return neighbour(v, Some(accept));
    }
    // The listening width, measured on the modulation itself (see
    // `width`): the averaged occupied band understates FM (quiet passages).
    let wk = match v.kind {
        SignalKind::Nfm => Some(WidthKind::Fm),
        SignalKind::Am => Some(WidthKind::Am),
        SignalKind::Usb => Some(WidthKind::Usb),
        SignalKind::Lsb => Some(WidthKind::Lsb),
        _ => None,
    };
    if let (Some(k), Some(c)) = (wk, v.centre) {
        let mut t = WidthTracker::new(nr, k, if k == WidthKind::Fm { fpeak.max(occ.lo).min(occ.hi) } else { c });
        if let Some(h) = channel_half {
            t.set_channel_width(2.0 * h);
        }
        let starts: Vec<usize> = if nseg.is_empty() { vec![0] } else { nseg.to_vec() };
        for (i, &s0) in starts.iter().enumerate() {
            let end = starts.get(i + 1).copied().unwrap_or(narrow.len()).min(narrow.len());
            if s0 < end {
                t.gap();
                t.push(&narrow[s0..end]);
            }
        }
        let e = t.estimate();
        if let Some(w) = e.required_hz {
            v.bandwidth = Some(w);
        }
        v.width = Some(e);
    }
    low_confidence_is_unknown(v)
}

/// Stereo broadcast FM signature in the wide spectrum: line-like peaks
/// (>= 10 dB over the floor, >= 6 dB over their +-3.6 kHz surroundings) at
/// `f + k*19 kHz` for at least two k != 0 within the usable band. Returns the
/// offset of the strongest member (the carrier).
fn pilot_comb(wpsd: &[f64], wr: f64, wfloor: f64, f: f64) -> Option<f64> {
    const PILOT: f64 = 19_000.0;
    let bin = wr / FFT_LEN as f64;
    let half = (3_600.0 / bin) as usize;
    let line_at = |g: f64| -> Option<(f64, f64)> {
        if g.abs() > USABLE * wr - 4_000.0 {
            return None;
        }
        let k = freq_bin(g, wr);
        let (a, b) = (k.saturating_sub(2), (k + 2).min(FFT_LEN - 1));
        let kp = (a..=b).max_by(|&x, &y| wpsd[x].total_cmp(&wpsd[y]))?;
        let lo = kp.saturating_sub(half);
        let hi = (kp + half).min(FFT_LEN - 1);
        let around = wpsd[lo..=hi].iter().sum::<f64>() / (hi - lo + 1) as f64;
        (wpsd[kp] > 10.0 * wfloor && wpsd[kp] > 4.0 * around).then(|| (bin_freq(kp, wr), wpsd[kp]))
    };
    let mut members = Vec::new();
    for k in -10i32..=10 {
        if let Some(m) = line_at(f + k as f64 * PILOT) {
            members.push((k, m));
        }
    }
    if members.iter().filter(|(k, _)| *k != 0).count() < 2 {
        return None;
    }
    members.iter().max_by(|a, b| a.1 .1.total_cmp(&b.1 .1)).map(|(_, (g, _))| *g)
}

/// SSB is 2-3 kHz of speech-shaped spectrum with nothing strong beside it.
/// True when, 1-6 kHz outside either edge of the candidate region, the
/// 1 kHz-smoothed spectrum is still more than 6 dB above the noise (the slope
/// continues), or the region touches another emission there.
fn ssb_flank(psd: &[f64], rate: f64, floor: f64, lo: f64, hi: f64) -> bool {
    let bin = rate / FFT_LEN as f64;
    let mut sm = vec![0.0; psd.len()];
    smooth_into(psd, ((1_000.0 / bin) as usize).max(7), &mut sm);
    let outside = |f: f64| sm[freq_bin(f, rate)] > floor * 4.0;
    (1..=6).any(|k| {
        let d = 1_000.0 * k as f64;
        (lo - d > -USABLE * rate && outside(lo - d)) || (hi + d < USABLE * rate && outside(hi + d))
    })
}

fn excess(psd: &[f64], floor: f64, (s, e): (usize, usize)) -> f64 {
    psd[s..=e].iter().map(|&v| (v - floor).max(0.0)).sum()
}

/// A verdict whose centre is further than `accept` Hz from the VFO is
/// about another station: "nothing here", with that station's kind as the
/// runner-up and its position as the centroid, and no centre.
fn neighbour(v: Verdict, accept: Option<f64>) -> Verdict {
    match (v.centre, accept) {
        (Some(c), Some(a)) if c.abs() > a => {
            let mut n = no_signal(0.9, v.features);
            n.features.centroid_hz = c as f32;
            n.runner_up = Some(v.kind);
            n.snr_db = v.snr_db;
            n.occ_bw = v.occ_bw;
            n.noise = v.noise;
            n
        }
        _ => v,
    }
}

/// Analog verdicts with near-zero confidence are not guesses worth acting on.
fn low_confidence_is_unknown(mut v: Verdict) -> Verdict {
    if v.kind.mode().is_some() && v.confidence < UNKNOWN_BELOW {
        v.runner_up = Some(v.kind);
        v.kind = SignalKind::Unknown;
        v.bandwidth = None;
    }
    v
}

fn wfm_verdict(occ: &Occupied, wide: &[Complex32], wseg: &[usize], wr: f64, wfloor: f64) -> Verdict {
    let half = ((occ.hi - occ.lo) / 2.0 * 1.15 + 5_000.0).min(0.45 * wr);
    let (p, skip) = band_power(wide, wr, occ.centroid, half);
    let m = envelope_index(&p, wseg, skip, wfloor / (wr / FFT_LEN as f64) * 2.0 * half);
    let features = Features {
        wide: true,
        occupied_bw_hz: (occ.hi - occ.lo) as f32,
        occupied_lo_hz: occ.lo as f32,
        occupied_hi_hz: occ.hi as f32,
        centroid_hz: occ.centroid as f32,
        flatness_db: occ.flatness_db as f32,
        envelope_mod_index: m as f32,
        carrier_fraction: 0.0,
        carrier_offset_hz: occ.centroid as f32,
        carrier_position: 0.5,
        tilt_db: 0.0,
        symbol_rate_hz: None,
        symbol_line_db: 0.0,
        snr_db: occ.snr_db as f32,
        symmetry_db: 0.0,
        envelope_mod_index_lo: m as f32,
        envelope_mod_index_hi: m as f32,
        am_pm_db: 0.0,
        am_band_db: 0.0,
        pm_band_db: 0.0,
        ampm_noise_db: 0.0,
        filter_snr_db: 0.0,
    };
    let c = ((occ.hi - occ.lo - WFM_MIN_OCC_HZ) / 30_000.0)
        .clamp(0.0, 1.0)
        .min(conf(2.0 * M_THRESHOLD - m, 0.0, 0.03))
        .min(snr_conf(occ.snr_db));
    Verdict {
        kind: SignalKind::Wfm,
        confidence: c as f32,
        runner_up: if c < 0.8 { Some(SignalKind::Nfm) } else { None },
        bandwidth: Some(((occ.hi - occ.lo) * 1.1).clamp(150_000.0, 200_000.0) as f32),
        centre: Some(occ.centroid),
        snr_db: occ.snr_db,
        occ_bw: occ.hi - occ.lo,
        features,
        noise: None,
        width: None,
    }
}

/// Splits region `(s, e)` at valleys at least `depth_db` below both adjacent
/// significant peaks of the `smooth`-bin smoothed spectrum. Peaks are kept by
/// prominence (each against the higher ground on both sides).
fn split_valleys(psd: &[f64], (s, e): (usize, usize), smooth: usize, depth_db: f64) -> Vec<(usize, usize)> {
    let mut sm = vec![0.0; psd.len()];
    smooth_into(psd, smooth, &mut sm);
    let r = &sm[s..=e];
    let n = r.len();
    if n < 3 {
        return vec![(s, e)];
    }
    let depth = 10f64.powf(depth_db / 10.0);
    let peaks: Vec<usize> = (0..n)
        .filter(|&i| (i == 0 || r[i] >= r[i - 1]) && (i + 1 == n || r[i] > r[i + 1]))
        .collect();
    // Prominence: the lowest point between the peak and higher ground on
    // each side (or the region edge); the larger of the two sides counts.
    let mut keep: Vec<usize> = Vec::new();
    for &pk in &peaks {
        let h = r[pk];
        let mut lo_l = h;
        let mut higher_l = false;
        for i in (0..pk).rev() {
            if r[i] > h {
                higher_l = true;
                break;
            }
            lo_l = lo_l.min(r[i]);
        }
        let mut lo_r = h;
        let mut higher_r = false;
        for &v in &r[pk + 1..] {
            if v > h {
                higher_r = true;
                break;
            }
            lo_r = lo_r.min(v);
        }
        let base = match (higher_l, higher_r) {
            (true, true) => lo_l.max(lo_r),
            (true, false) => lo_l,
            (false, true) => lo_r,
            (false, false) => 0.0, // the highest peak
        };
        if base <= 0.0 || h >= base * depth {
            keep.push(pk);
        }
    }
    let mut out = Vec::with_capacity(keep.len());
    let mut start = 0usize;
    for w in keep.windows(2) {
        let (a, b) = (w[0], w[1]);
        let cut = (a..=b).min_by(|&x, &y| r[x].total_cmp(&r[y])).unwrap_or(a);
        out.push((s + start, s + cut));
        start = cut + 1;
    }
    out.push((s + start.min(n - 1), e));
    out
}

/// The segment containing the VFO (band centre), else the nearest one.
fn pick_segment(segs: &[(usize, usize)], rate: f64) -> (usize, usize) {
    let c = freq_bin(0.0, rate);
    *segs
        .iter()
        .min_by_key(|&&(a, b)| if a <= c && c <= b { 0 } else { a.abs_diff(c).min(b.abs_diff(c)) })
        .expect("at least one segment")
}

/// A comb of at least 3 narrow lines on a common spacing (FM or AM by a
/// steady tone) within the search band: returns its bin span, padded by half
/// a spacing on each side.
fn find_comb(psd: &[f64], rate: f64, floor: f64) -> Option<(usize, usize)> {
    let (a, b) = (freq_bin(-NARROW_SEARCH_HZ - 6_000.0, rate), freq_bin(NARROW_SEARCH_HZ + 6_000.0, rate));
    let mut lines: Vec<(usize, f64)> = (a.max(8)..=b.min(psd.len() - 9))
        .filter(|&k| {
            let v = psd[k];
            v > floor * 10.0
                && v >= psd[k - 1]
                && v > psd[k + 1]
                && v > 6.0 * psd[k - 8].max(psd[k + 8])
        })
        .map(|k| (k, psd[k]))
        .collect();
    if lines.len() < 3 {
        return None;
    }
    lines.sort_by(|x, y| y.1.total_cmp(&x.1));
    lines.truncate(24);
    lines.sort_by_key(|l| l.0);
    let ks: Vec<usize> = lines.iter().map(|l| l.0).collect();
    let d = ks.windows(2).map(|w| w[1] - w[0]).min()?;
    if d < 4 {
        return None;
    }
    let consistent = ks.windows(2).all(|w| {
        let g = (w[1] - w[0]) as f64 / d as f64;
        let m = g.round();
        (1.0..=4.0).contains(&m) && (g - m).abs() * d as f64 <= 2.0
    });
    consistent.then(|| (ks[0].saturating_sub(d / 2), (ks[ks.len() - 1] + d / 2).min(psd.len() - 1)))
}

/// Logistic confidence: 0.5 at `x = x0`, ~0.95 at `x0 + 3*width`.
fn conf(x: f64, x0: f64, width: f64) -> f64 {
    1.0 / (1.0 + (-(x - x0) / width).exp())
}

fn snr_conf(snr_db: f64) -> f64 {
    conf(snr_db, 6.0, 1.5)
}

fn snap(x: f64, steps: &[f64]) -> f64 {
    steps.iter().copied().find(|&s| s >= x).unwrap_or(*steps.last().unwrap())
}

fn bin_freq(k: usize, rate: f64) -> f64 {
    (k as f64 - (FFT_LEN / 2) as f64) * rate / FFT_LEN as f64
}

fn freq_bin(f: f64, rate: f64) -> usize {
    ((f / rate * FFT_LEN as f64).round() + (FFT_LEN / 2) as f64).clamp(0.0, (FFT_LEN - 1) as f64) as usize
}

fn parabolic(psd: &[f64], k: usize) -> f64 {
    if k == 0 || k + 1 >= psd.len() {
        return 0.0;
    }
    let db = |v: f64| 10.0 * v.max(1e-30).log10();
    let (a, b, c) = (db(psd[k - 1]), db(psd[k]), db(psd[k + 1]));
    let d = a - 2.0 * b + c;
    if d.abs() < 1e-12 {
        0.0
    } else {
        (0.5 * (a - c) / d).clamp(-0.5, 0.5)
    }
}

/// Smoothed bins above `floor * thr`, merged across gaps of `gap` bins; the
/// run with the most excess power overlapping +-`search` Hz of the VFO.
fn find_region(psd: &[f64], rate: f64, floor: f64, thr_db: f64, smooth: usize, gap: usize, search: (f64, f64)) -> Option<(usize, usize)> {
    find_region_by(psd, rate, floor, thr_db, smooth, gap, search, None)
}

/// As [`find_region`]; with `at_vfo = Some(near)`, among the runs that
/// contain the VFO or are centred within `near` Hz of it the one with the
/// most excess power, else the one nearest to it: only the emission at the
/// VFO is analysed, not the strongest one in view (nor a weak line beside
/// the station).
#[allow(clippy::too_many_arguments)]
fn find_region_by(psd: &[f64], rate: f64, floor: f64, thr_db: f64, smooth: usize, gap: usize, search: (f64, f64), at_vfo: Option<f64>) -> Option<(usize, usize)> {
    let n = psd.len();
    let mut sm = vec![0.0; n];
    smooth_into(psd, smooth, &mut sm);
    let thr = floor * 10f64.powf(thr_db / 10.0);
    let (ua, ub) = (freq_bin(-USABLE * rate, rate), freq_bin(USABLE * rate, rate));
    let mut runs: Vec<(usize, usize)> = Vec::new();
    let mut cur: Option<(usize, usize)> = None;
    for (i, &v) in sm.iter().enumerate().take(ub + 1).skip(ua) {
        if v > thr {
            cur = match cur {
                Some((s, e)) if i - e <= gap + 1 => Some((s, i)),
                Some(r) => {
                    runs.push(r);
                    Some((i, i))
                }
                None => Some((i, i)),
            };
        }
    }
    runs.extend(cur);
    let (sa, sb) = (freq_bin(search.0, rate), freq_bin(search.1, rate));
    if let Some(near) = at_vfo {
        let c = freq_bin(0.0, rate);
        let ex = |&(s, e): &(usize, usize)| psd[s..=e].iter().map(|&v| (v - floor).max(0.0)).sum::<f64>();
        let cands: Vec<(usize, usize)> = runs.into_iter().filter(|&(s, e)| e >= sa && s <= sb).collect();
        let at = cands
            .iter()
            .filter(|&&(s, e)| (s <= c && c <= e) || (bin_freq(s, rate) + bin_freq(e, rate)).abs() / 2.0 <= near)
            .max_by(|a, b| ex(a).total_cmp(&ex(b)))
            .copied();
        return at.or_else(|| cands.into_iter().min_by_key(|&(s, e)| s.abs_diff(c).min(e.abs_diff(c))));
    }
    runs.into_iter()
        .filter(|&(s, e)| e >= sa && s <= sb)
        .map(|(s, e)| (s, e, psd[s..=e].iter().map(|&v| (v - floor).max(0.0)).sum::<f64>()))
        .max_by(|a, b| a.2.total_cmp(&b.2))
        .map(|(s, e, _)| (s, e))
}

struct Occupied {
    lo: f64,
    hi: f64,
    centroid: f64,
    excess: f64,
    snr_db: f64,
    flatness_db: f64,
}

fn occupied(psd: &[f64], rate: f64, floor: f64, (s, e): (usize, usize)) -> Occupied {
    let ex: Vec<f64> = psd[s..=e].iter().map(|&v| (v - floor).max(0.0)).collect();
    let total: f64 = ex.iter().sum::<f64>().max(1e-30);
    let mut acc = 0.0;
    let (mut lo, mut hi) = (0, ex.len() - 1);
    let mut lo_set = false;
    for (i, &v) in ex.iter().enumerate() {
        acc += v;
        if !lo_set && acc >= 0.005 * total {
            lo = i;
            lo_set = true;
        }
        if acc >= 0.995 * total {
            hi = i;
            break;
        }
    }
    let bin = rate / FFT_LEN as f64;
    let centroid = ex.iter().enumerate().map(|(i, &v)| v * bin_freq(s + i, rate)).sum::<f64>() / total;
    let band = &psd[s + lo..=s + hi];
    let in_band: f64 = ex[lo..=hi].iter().sum();
    let nb = band.len() as f64;
    let arith = band.iter().sum::<f64>() / nb;
    let geo = (band.iter().map(|&v| v.max(1e-30).ln()).sum::<f64>() / nb).exp();
    Occupied {
        lo: bin_freq(s + lo, rate) - bin / 2.0,
        hi: bin_freq(s + hi, rate) + bin / 2.0,
        centroid,
        excess: total,
        snr_db: 10.0 * (in_band / (floor * nb)).log10(),
        flatness_db: 10.0 * (geo / arith).log10(),
    }
}

/// |y|^2 of `x` after a band filter `centre +- half` (Hz), transient dropped.
fn band_power(x: &[Complex32], rate: f64, centre: f64, half: f64) -> (Vec<f32>, usize) {
    let tw = (0.25 * half).max(150.0);
    let ntaps = kaiser_taps(50.0, tw / rate);
    let h = lowpass(half / rate, ntaps, 50.0);
    let mut st = FirStage::new(1, 4096);
    st.set_shifted_taps(&h, 2.0 * PI * centre / rate);
    let mut out = Vec::with_capacity(2 * x.len() + 64);
    st.process_complex(x, &mut out);
    let p = out.as_chunks::<2>().0.iter().map(|p| p[0] * p[0] + p[1] * p[1]).collect();
    (p, ntaps)
}

fn bessel_i0(x: f64) -> f64 {
    let (mut sum, mut term) = (1.0, 1.0);
    let q = x * x / 4.0;
    for k in 1..200 {
        term *= q / (k as f64 * k as f64);
        sum += term;
        if term < sum * 1e-16 {
            break;
        }
    }
    sum
}

fn bessel_i1(x: f64) -> f64 {
    let mut term = x / 2.0;
    let mut sum = term;
    let q = x * x / 4.0;
    for k in 1..200 {
        term *= q / (k as f64 * (k as f64 + 1.0));
        sum += term;
        if term < sum * 1e-16 {
            break;
        }
    }
    sum
}

/// Squared coefficient of variation of the envelope of a constant-amplitude
/// signal in complex Gaussian noise, as a function of the SNR (Rician).
fn rician_cv2(snr: f64) -> f64 {
    let k = snr.max(0.0);
    if k > 200.0 {
        return 1.0 / (2.0 * k) - 3.0 / (8.0 * k * k);
    }
    let l = (-k / 2.0).exp() * ((1.0 + k) * bessel_i0(k / 2.0) + k * bessel_i1(k / 2.0));
    let mean2 = PI / 4.0 * l * l;
    (1.0 + k) / mean2 - 1.0
}

/// Envelope modulation index from |y|^2, computed per segment (each
/// transmission normalized by its own mean, `skip` samples dropped after each
/// segment start for the filter transient), corrected for `noise` (power in
/// the filter) and averaged weighted by length.
fn envelope_index(p: &[f32], starts: &[usize], skip: usize, noise: f64) -> f64 {
    let mut acc = 0.0f64;
    let mut total = 0usize;
    let one = [0usize];
    let starts = if starts.is_empty() { &one[..] } else { starts };
    for (i, &s0) in starts.iter().enumerate() {
        let end = starts.get(i + 1).copied().unwrap_or(p.len()).min(p.len());
        let a = (s0 + skip).min(end);
        let seg = &p[a..end];
        if seg.len() < 256 {
            continue;
        }
        let n = seg.len() as f64;
        let (mut sr, mut sp) = (0.0f64, 0.0f64);
        for &v in seg {
            sp += v as f64;
            sr += (v as f64).sqrt();
        }
        let (mean_r, mean_p) = (sr / n, sp / n);
        if mean_r <= 0.0 {
            continue;
        }
        let cv2 = mean_p / (mean_r * mean_r) - 1.0;
        let sig = (mean_p - noise).max(mean_p * 1e-3);
        acc += (cv2 - rician_cv2(sig / noise.max(1e-30))) * n;
        total += seg.len();
    }
    if total == 0 {
        return 0.0;
    }
    (2.0 * (acc / total as f64).max(0.0)).sqrt()
}

/// Lowest modulation frequency looked at: below it is fading, drift and
/// carrier wander.
const AUDIO_LO_HZ: f64 = 60.0;

/// Amplitude and phase modulation of the signal at `centre` through a filter
/// of `half` Hz around it, in the audio band: (power of the relative
/// envelope, power of the phase in rad^2), summed over 60-3000 Hz of their
/// Welch spectra (4096-point Hann blocks, half overlap, each block's phase
/// detrended). Additive white noise contributes the same to both (its
/// in-phase and quadrature parts are alike): AM raises the first, FM and
/// PM the second, a bare carrier, a beat or noise neither more than the
/// other.
/// Amplitude and phase modulation of a signal in the voice band, from its
/// [`am_pm_spectra`] (see `analyze`).
#[derive(Clone, Copy, Debug, Default)]
struct AmPm {
    /// Power of the relative envelope and of the phase (rad^2), 300-3000 Hz.
    am_voice: f64,
    pm_voice: f64,
    /// What noise alone puts into either over that band: measured just
    /// above the voice band (3.8-4.2 kHz, beyond voice audio up to 3.4-3.5 kHz) when the filter passes it,
    /// otherwise predicted from the S/N in the filter.
    am_noise: f64,
    pm_noise: f64,
    /// Strongest line of the phase spectrum 60-270 Hz (a sub-audible tone):
    /// its height over the median of 60-300 Hz and over the phase noise
    /// per bin, dB.
    tone_db: f64,
    tone_over_noise_db: f64,
    /// S/N in the filter (power ratio).
    snr: f64,
}

const VOICE_LO_HZ: f64 = 300.0;
const VOICE_HI_HZ: f64 = 3_000.0;
const REF_LO_HZ: f64 = 3_800.0;
const REF_HI_HZ: f64 = 4_200.0;
/// Without a channel width, the signal at the VFO is the one whose centre
/// is within its own half occupied band plus this margin of the VFO, or
/// within the minimum: a VFO set up to 5 kHz off is recentred, a neighbour
/// on any raster from 6.25 kHz up (8.33 kHz airband, 12.5 kHz PMR) is not
/// taken for the station.
const NEIGHBOUR_MARGIN_HZ: f64 = 2_000.0;
const NEIGHBOUR_MIN_HZ: f64 = 5_000.0;
/// Highest sub-audible (CTCSS) tone, 254.1 Hz, with margin.
const TONE_HI_HZ: f64 = 270.0;
/// Amplitude modulation: voice-band envelope at least this far over its
/// noise (dB; NFM on the board reads -13..+1 dB, weak ones up to 7 dB but
/// then -12 dB or less against the phase), at least this far against the
/// phase modulation (dB; board: aircraft AM -3.5..-4.8, ground AM +17.6,
/// NFM speech -12..-30), with this S/N in the filter (dB).
const AM_EXCESS_DB: f64 = 3.0;
const AM_PM_MIN_DB: f64 = -8.0;
const AM_MIN_FILTER_SNR_DB: f64 = 3.0;
/// A carrier whose voice-band envelope stands this far over its noise (as
/// a ratio, dB) has something on it, even when too little to tell AM from
/// FM: `Unknown` (AM the guess, the hint deciding), not a bare `Carrier`.
/// A bare carrier in white noise reads 0.05-0.5 dB (synthetic, 1 s); either
/// outcome is benign: `Unknown` lets the hint decide at once, `Carrier`
/// keeps the streaming classifier waiting for modulation.
const WEAK_ENVELOPE_DB: f64 = 0.7;
const WEAK_ENVELOPE_MIN_SNR_DB: f64 = 3.0;
/// Single sideband: the envelope as for AM, against the phase no lower
/// than this (synthetic SSB speech -10..-12), with this S/N in the filter
/// (dB; NFM whose envelope reads over its noise on the board, -12..-13
/// against the phase, had less than 9 dB there or was too wide for SSB).
const SSB_PM_MIN_DB: f64 = -14.0;
const SSB_MIN_FILTER_SNR_DB: f64 = 10.0;
/// A sub-audible tone: a phase line this far over the median of 60-300 Hz
/// (board: NFM tones 35-41 dB, AM carriers' wander 7-13 dB) and over the
/// phase noise per bin (dB).
const TONE_LINE_DB: f64 = 20.0;
const TONE_OVER_NOISE_DB: f64 = 15.0;
/// FM by voice: voice-band phase modulation this far over its noise, this
/// far over the envelope modulation, the envelope at most this far over its
/// noise (dB; board NFM with a clean S/N: -0.9 at most; an AM aircraft in
/// the second after key-up, frequency still settling: +1.6), with this S/N
/// in the filter (dB; below it noise clicks make the phase wander).
const FM_PM_EXCESS_DB: f64 = 15.0;
const FM_PM_OVER_AM_DB: f64 = 12.0;
const FM_MAX_AM_EXCESS_DB: f64 = 0.0;
const FM_MIN_FILTER_SNR_DB: f64 = 7.0;

fn am_pm_balance(x: &[Complex32], starts: &[usize], rate: f64, centre: f64, half: f64, noise: f64) -> Option<AmPm> {
    let one = [0usize];
    let starts = if starts.is_empty() { &one[..] } else { starts };
    let mut acc: Option<AmPmSpectra> = None;
    for (i, &s0) in starts.iter().enumerate() {
        let end = starts.get(i + 1).copied().unwrap_or(x.len()).min(x.len());
        if let Some(sp) = am_pm_spectra(&x[s0..end], rate, centre, half) {
            match acc.as_mut() {
                Some(a) => a.add(&sp),
                None => acc = Some(sp),
            }
        }
    }
    let a = acc?;
    let sum = |v: &[f64], lo: f64, hi: f64| {
        let (ka, kb) = a.band(lo, hi);
        v[ka..=kb].iter().sum::<f64>()
    };
    let snr = (a.power - noise).max(0.0) / noise.max(1e-30);
    let voice_bw = VOICE_HI_HZ - VOICE_LO_HZ;
    // The filter's passband ends about half a transition band before
    // `half` (see `am_pm_spectra`).
    let passband = half - 0.5 * (0.25 * half).max(150.0);
    let (am_noise, pm_noise) = if passband >= REF_HI_HZ + 100.0 {
        let scale = voice_bw / (REF_HI_HZ - REF_LO_HZ);
        (sum(&a.am, REF_LO_HZ, REF_HI_HZ) * scale, sum(&a.pm, REF_LO_HZ, REF_HI_HZ) * scale)
    } else {
        let n = voice_bw / (2.0 * half) / snr.max(1e-6);
        (n, n)
    };
    // Sub-audible tone: a line in the phase spectrum (FM by a steady tone),
    // against the smooth wander of a carrier.
    let (ta, tb) = a.band(AUDIO_LO_HZ, TONE_HI_HZ);
    let (_, mb) = a.band(AUDIO_LO_HZ, VOICE_LO_HZ);
    let kp = (ta..=tb).max_by(|&x, &y| a.pm[x].total_cmp(&a.pm[y])).unwrap_or(ta);
    let mut around: Vec<f64> = (ta..=mb).filter(|&k| k.abs_diff(kp) > 2).map(|k| a.pm[k]).collect();
    let mid = around.len() / 2;
    let med = if around.is_empty() { 0.0 } else { *around.select_nth_unstable_by(mid, |x, y| x.total_cmp(y)).1 };
    let line = a.pm[kp.saturating_sub(1)..=(kp + 1).min(a.pm.len() - 1)].iter().sum::<f64>();
    let (va, vb) = a.band(VOICE_LO_HZ, VOICE_HI_HZ);
    let noise_bin = pm_noise / (vb - va + 1) as f64;
    let tone_db = 10.0 * (line / 3.0 / med.max(1e-30)).log10();
    let tone_over_noise_db = 10.0 * (line / noise_bin.max(1e-30)).log10();
    Some(AmPm {
        am_voice: sum(&a.am, VOICE_LO_HZ, VOICE_HI_HZ),
        pm_voice: sum(&a.pm, VOICE_LO_HZ, VOICE_HI_HZ),
        am_noise,
        pm_noise,
        tone_db,
        tone_over_noise_db,
        snr,
    })
}

/// Welch spectra (one-sided power per bin) of the relative envelope and of
/// the phase (rad^2) of a signal, and its mean power. See [`am_pm_spectra`].
#[doc(hidden)]
#[derive(Clone, Debug)]
pub struct AmPmSpectra {
    pub bin_hz: f64,
    pub am: Vec<f64>,
    pub pm: Vec<f64>,
    pub power: f64,
    pub blocks: usize,
}

impl AmPmSpectra {
    fn add(&mut self, o: &AmPmSpectra) {
        let (n, m) = (self.blocks as f64, o.blocks as f64);
        for (a, b) in self.am.iter_mut().zip(&o.am) {
            *a = (*a * n + b * m) / (n + m);
        }
        for (a, b) in self.pm.iter_mut().zip(&o.pm) {
            *a = (*a * n + b * m) / (n + m);
        }
        self.power = (self.power * n + o.power * m) / (n + m);
        self.blocks += o.blocks;
    }

    /// Bin range covering `lo..hi` Hz.
    pub fn band(&self, lo: f64, hi: f64) -> (usize, usize) {
        ((lo / self.bin_hz).ceil() as usize, ((hi / self.bin_hz) as usize).min(self.am.len() - 1))
    }
}

/// Amplitude and phase fluctuation spectra of the signal at `centre` (Hz)
/// through a filter of +-`half` Hz around it: relative envelope |y|/mean-1
/// and phase (instantaneous frequency, its mean removed, integrated), each
/// in 4096-point Hann blocks with half overlap, each block's mean and slope
/// removed (drift, residual offset). `None` if shorter than one block after
/// the filter transient.
#[doc(hidden)]
pub fn am_pm_spectra(x: &[Complex32], rate: f64, centre: f64, half: f64) -> Option<AmPmSpectra> {
    const L: usize = 4096;
    let tw = (0.25 * half).max(150.0);
    let ntaps = kaiser_taps(50.0, tw / rate);
    if x.len() <= ntaps + L {
        return None;
    }
    let h = lowpass(half / rate, ntaps, 50.0);
    let mut st = FirStage::new(1, 4096);
    st.set_shifted_taps(&h, 2.0 * PI * centre / rate);
    let mut out = Vec::with_capacity(2 * x.len() + 64);
    st.process_complex(x, &mut out);
    let y: Vec<Complex32> = out.as_chunks::<2>().0.iter().skip(ntaps).map(|p| Complex32::new(p[0], p[1])).collect();
    if y.len() < L {
        return None;
    }
    let mag: Vec<f64> = y.iter().map(|v| v.norm() as f64).collect();
    let power = mag.iter().map(|m| m * m).sum::<f64>() / mag.len() as f64;
    let mean_mag = mag.iter().sum::<f64>() / mag.len() as f64;
    if mean_mag <= 0.0 {
        return None;
    }
    let dphi: Vec<f64> = y.windows(2).map(|w| (w[1] * w[0].conj()).arg() as f64).collect();
    let mean_d = dphi.iter().sum::<f64>() / dphi.len() as f64;
    let mut ph = Vec::with_capacity(y.len());
    let mut acc = 0.0;
    ph.push(0.0);
    for d in &dphi {
        acc += d - mean_d;
        ph.push(acc);
    }
    let fft = FftPlanner::<f32>::new().plan_fft_forward(L);
    let win: Vec<f64> = (0..L).map(|i| 0.5 - 0.5 * (2.0 * PI * i as f64 / L as f64).cos()).collect();
    let w2: f64 = win.iter().map(|w| w * w).sum();
    let mut am = vec![0.0f64; L / 2];
    let mut pm = vec![0.0f64; L / 2];
    let mut buf = vec![Complex32::new(0.0, 0.0); L];
    let n = L as f64;
    let xm = (n - 1.0) / 2.0;
    let sxx: f64 = (0..L).map(|k| (k as f64 - xm).powi(2)).sum();
    let mut blocks = 0usize;
    let mut s = 0;
    while s + L <= y.len() {
        for (src, dst, scale) in [(&mag[s..s + L], &mut am, 1.0 / mean_mag), (&ph[s..s + L], &mut pm, 1.0)] {
            let ym = src.iter().sum::<f64>() / n;
            let sxy: f64 = src.iter().enumerate().map(|(k, &v)| (k as f64 - xm) * (v - ym)).sum();
            let slope = sxy / sxx;
            for (k, (b, &w)) in buf.iter_mut().zip(&win).enumerate() {
                *b = Complex32::new(((src[k] - ym - slope * (k as f64 - xm)) * scale * w) as f32, 0.0);
            }
            fft.process(&mut buf);
            for (d, v) in dst.iter_mut().zip(&buf[..L / 2]) {
                *d += v.norm_sqr() as f64;
            }
        }
        blocks += 1;
        s += L / 2;
    }
    // One-sided power per bin (Parseval: sum |X|^2 = L * sum |x w|^2).
    let norm = 2.0 / (blocks as f64 * w2 * n);
    am.iter_mut().for_each(|v| *v *= norm);
    pm.iter_mut().for_each(|v| *v *= norm);
    Some(AmPmSpectra { bin_hz: rate / n, am, pm, power, blocks })
}

/// Strongest line in the spectrum of `p` (= |x|^2) between 6 and 30 kHz:
/// (frequency, height above the median of the surrounding +-1 kHz in dB).
fn symbol_line(p: &[f32], rate: f64) -> Option<(f64, f64)> {
    let n = FFT_LEN;
    if p.len() < n {
        return None;
    }
    let mean = p.iter().map(|&v| v as f64).sum::<f64>() / p.len() as f64;
    let win: Vec<f64> = (0..n).map(|i| 0.5 - 0.5 * (2.0 * PI * i as f64 / n as f64).cos()).collect();
    let fft = FftPlanner::new().plan_fft_forward(n);
    let mut acc = vec![0.0f64; n / 2];
    let mut buf = vec![Complex32::new(0.0, 0.0); n];
    let mut s = 0;
    while s + n <= p.len() {
        for ((b, &v), &w) in buf.iter_mut().zip(&p[s..s + n]).zip(&win) {
            *b = Complex32::new(((v as f64 - mean) * w) as f32, 0.0);
        }
        fft.process(&mut buf);
        for (a, b) in acc.iter_mut().zip(&buf) {
            *a += b.norm_sqr() as f64;
        }
        s += n / 2;
    }
    let bin = rate / n as f64;
    let ka = (LINE_MIN_HZ / bin) as usize;
    let kb = ((LINE_MAX_HZ.min(0.45 * rate)) / bin) as usize;
    let nb = (1_000.0 / bin) as usize;
    if kb <= ka || kb + nb >= acc.len() {
        return None;
    }
    let mut best: Option<(f64, f64)> = None;
    let mut around = Vec::with_capacity(2 * nb);
    for k in ka..=kb {
        // Local maximum only.
        if acc[k] < acc[k - 1] || acc[k] < acc[k + 1] {
            continue;
        }
        around.clear();
        around.extend(acc[k - nb..k - 3].iter().chain(&acc[k + 4..=k + nb]).copied());
        let mid = around.len() / 2;
        let (_, med, _) = around.select_nth_unstable_by(mid, |a, b| a.total_cmp(b));
        let db = 10.0 * (acc[k] / med.max(1e-30)).log10();
        if best.is_none_or(|b| db > b.1) {
            let f = (k as f64 + parabolic_real(&acc, k)) * bin;
            best = Some((f, db));
        }
    }
    best
}

fn parabolic_real(v: &[f64], k: usize) -> f64 {
    let (a, b, c) = (v[k - 1].max(1e-30).ln(), v[k].max(1e-30).ln(), v[k + 1].max(1e-30).ln());
    let d = a - 2.0 * b + c;
    if d.abs() < 1e-12 {
        0.0
    } else {
        (0.5 * (a - c) / d).clamp(-0.5, 0.5)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A bare carrier in white noise: envelope and phase in the voice band
    /// at their noise (excess ~0 dB) at any S/N in the filter.
    #[test]
    fn bare_carrier_shows_no_modulation() {
        let rate = 62_500.0;
        let mut seed = 12345u64;
        let mut gauss = || {
            let mut u = || {
                seed ^= seed << 13;
                seed ^= seed >> 7;
                seed ^= seed << 17;
                ((seed >> 11) as f64 + 0.5) / (1u64 << 53) as f64
            };
            let (a, b) = (u(), u());
            (-2.0 * a.ln()).sqrt() * (2.0 * PI * b).cos()
        };
        for snr_db in [0.0, 3.0, 6.0, 10.0, 20.0] {
            let half = 5_000.0;
            // Noise density so that the S/N in +-half is snr_db.
            let noise_in = 10f64.powf(-snr_db / 10.0);
            let sigma = (noise_in * rate / (2.0 * half) / 2.0).sqrt();
            let n = 62_500;
            let x: Vec<Complex32> = (0..n)
                .map(|k| {
                    let ph = 2.0 * PI * 700.0 * k as f64 / rate;
                    Complex32::new((ph.cos() + sigma * gauss()) as f32, (ph.sin() + sigma * gauss()) as f32)
                })
                .collect();
            let a = am_pm_balance(&x, &[], rate, 700.0, half, noise_in).unwrap();
            let db = |v: f64| 10.0 * v.max(1e-30).log10();
            println!(
                "S/N {snr_db:4.1} dB: filter S/N {:5.1}, envelope {:+.2} dB, phase {:+.2} dB over noise, am/pm {:+.1}",
                db(a.snr),
                db(a.am_voice) - db(a.am_noise),
                db(a.pm_voice) - db(a.pm_noise),
                db(a.am_voice) - db(a.pm_voice)
            );
            assert!((db(a.am_voice) - db(a.am_noise)).abs() < 1.0);
        }
    }

    #[test]
    fn rician_cv2_limits() {
        assert!((rician_cv2(0.0) - (4.0 / PI - 1.0)).abs() < 1e-9);
        let a = rician_cv2(199.999);
        let b = rician_cv2(200.001);
        assert!((a - b).abs() / a < 1e-3, "{a} {b}");
    }

    #[test]
    fn smoothing_matches_naive() {
        let v: Vec<f64> = (0..50).map(|i| ((i * 37) % 11) as f64).collect();
        let mut out = vec![0.0; 50];
        smooth_into(&v, 7, &mut out);
        for (i, &o) in out.iter().enumerate() {
            let a = i.saturating_sub(3);
            let b = (i + 3).min(49);
            let m = v[a..=b].iter().sum::<f64>() / (b - a + 1) as f64;
            assert!((m - o).abs() < 1e-9);
        }
    }
}
