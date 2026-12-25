//! The receive engine: a DSP thread that owns the IQ source, the receiver
//! chain, the spectrum analyzer and the audio output. The UI talks to it only
//! through a command channel and a few shared, lock-free (or swap-only)
//! values.

pub mod adsb;
mod ampproc;
mod auto;
pub mod dab;
pub mod digital;
pub mod dsc;
pub mod gsm;
pub mod meteor;
pub mod hfdigi;
pub mod items;
mod dsp;
pub mod probe;
pub mod scan;
mod snapwork;
mod tlmscan;
pub mod sonde;
pub mod sstv;
pub mod fax;
pub mod hfdl;
pub mod lora;
pub mod p25;
pub mod lorarows;
pub mod vor;
#[cfg(feature = "tetra-voice")]
pub mod tetra_play;
#[cfg(feature = "tetra-voice")]
pub mod tetra_sdec;
#[cfg(feature = "tetra-voice")]
pub mod tetra_voice;
pub mod tones;
#[cfg(any(feature = "vocoder", feature = "tetra-voice"))]
pub mod voicelevel;
pub mod watch;

/// Time after a retune or gain change during which incoming samples may
/// still belong to the old setting, seconds. Measured on the board with
/// `--settle-test` (20 MS/s, 64 KiB transfers): no stale block after
/// `set_frequency` (< 1.6 ms, below the block resolution) when the consumer
/// keeps up. The margin covers a full host queue (16 x 64 KiB = 26 ms at
/// 20 MS/s) in case the DSP thread was behind.
pub const SETTLE_S: f64 = 0.030;

/// Diagnostics on stderr (`ETERE_VERBOSE=1`): the lines of the decision log
/// (`crate::applog`) are also printed there.
pub fn verbose() -> bool {
    static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    FORCE_VERBOSE.load(std::sync::atomic::Ordering::Relaxed)
        || *V.get_or_init(|| std::env::var("ETERE_VERBOSE").is_ok_and(|v| !v.is_empty() && v != "0"))
}

/// Set by test modes that always want the diagnostics.
pub static FORCE_VERBOSE: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Scan defaults (see ScanRequest): chosen for accuracy, measured on the board.
pub const SCAN_RATE: u32 = 20_000_000;
pub const SCAN_FFT: usize = 32_768;
pub const SCAN_FRAMES: u32 = 16;

use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};
use std::sync::mpsc::{self, Sender};
use std::sync::{Arc, Mutex, MutexGuard};
use std::thread::JoinHandle;

use etere_dsp::Mode;

use crate::audio::{AudioShared, AudioSink};
use crate::source::{SourceKind, SourceParams};

/// f32 stored in an `AtomicU32`.
#[derive(Default)]
pub struct AtomicF32(AtomicU32);

impl AtomicF32 {
    pub fn set(&self, v: f32) {
        self.0.store(v.to_bits(), Ordering::Relaxed);
    }
    pub fn get(&self) -> f32 {
        f32::from_bits(self.0.load(Ordering::Relaxed))
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RunState {
    Starting,
    Running,
    Stopped,
    Failed,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Failure {
    NotFound,
    Busy(String),
    Lost(String),
    Other(String),
}

impl Failure {
    /// Message for the UI.
    pub fn message(&self) -> String {
        match self {
            Failure::NotFound => "No HackRF found. Connect the board to the USB port and press «Retry», \
                                  or use the simulation."
                .into(),
            Failure::Busy(e) => format!(
                "The HackRF was found but cannot be opened: probably it is in use by another \
                 program, or the driver is not WinUSB.\n\nDetail: {e}"
            ),
            Failure::Lost(e) => format!("Reception interrupted: {e}."),
            Failure::Other(e) => format!("Cannot start reception: {e}."),
        }
    }
}

#[derive(Clone, Debug)]
pub struct Status {
    pub state: RunState,
    /// Device description ("HackRF One · firmware ...", "Simulazione").
    pub description: String,
    pub failure: Option<Failure>,
    /// Non-fatal problem (no audio device, a control request failed).
    pub warning: Option<String>,
}

/// Latest spectrum frame (latest-wins: the DSP thread swaps a new buffer in,
/// the UI swaps it out; nothing is copied or allocated).
#[derive(Default)]
pub struct SpectrumSlot {
    pub bins: Vec<f32>,
    pub seq: u64,
    pub center_hz: u64,
    pub rate: u32,
}

#[derive(Default)]
pub struct Stats {
    /// Complex samples received since start.
    pub samples: AtomicU64,
    /// Audio samples produced at 48 kHz since start.
    pub audio_out: AtomicU64,
    /// Audio samples discarded because the ring was full.
    pub audio_dropped: AtomicU64,
    /// Nanoseconds the DSP thread spent working.
    pub busy_ns: AtomicU64,
    pub dropped_blocks: AtomicU64,
    /// Automatic recoveries after the board stopped sending samples.
    pub recoveries: AtomicU64,
    /// Firmware overrun counter; `u64::MAX` = not available.
    pub device_overruns: AtomicU64,
    /// Windowed values, updated a few times per second.
    pub dsp_load_pct: AtomicF32,
    pub rate_measured: AtomicF32,
    pub level_dbfs: AtomicF32,
    pub audio_fill_ms: AtomicF32,
    pub trim: AtomicF32,
    pub squelch_open: AtomicBool,
    /// Auto is trying gains or the amplifier (audio muted, levels not the
    /// listening ones), including the blocks still in flight afterwards.
    pub auto_quiet: AtomicBool,
    /// Channel signal-to-noise (smoothed), dB; NaN when not measurable.
    pub snr_db: AtomicF32,
    /// Threshold of the automatic level squelch now, dBFS; NaN when it is
    /// not the one running (NFM, manual, squelch off) or not yet measured.
    pub squelch_auto_dbfs: AtomicF32,
    /// The satellite follower follows a signal (`follow_hz`: its shift
    /// from the dial now, Hz).
    pub follow_on: AtomicBool,
    pub follow_hz: AtomicF32,
    /// File playback: position of the latest block in the recording, s
    /// (NaN with other sources).
    pub file_pos_s: AtomicF32,
    /// ADC meter over the last statistics window (~250 ms).
    pub adc_peak_dbfs: AtomicF32,
    pub adc_rms_dbfs: AtomicF32,
    pub adc_clip_fraction: AtomicF32,
    /// Incremented every time the ADC window above is published.
    pub adc_seq: AtomicU64,
    /// (total samples, arrival time of the block that completed them): lets
    /// the self-test measure the sample rate without block-size quantization.
    pub last_block: Mutex<(u64, Option<std::time::Instant>)>,
}

pub struct Shared {
    status: Mutex<Status>,
    pub stats: Stats,
    pub spectrum: Mutex<SpectrumSlot>,
    pub audio: Arc<AudioShared>,
    pub auto: Mutex<AutoReport>,
    pub scan: Mutex<ScanReport>,
    /// Running listening-width figure (while width tracking is on).
    pub width: Mutex<Option<etere_dsp::WidthEstimate>>,
    /// RDS state (WFM only; `None` in other modes), updated with the
    /// statistics window.
    pub rds: Mutex<Option<etere_dsp::rds::RdsState>>,
    /// Channel activity (see `crate::activity`), updated every 100 ms.
    pub activity: Mutex<crate::activity::Activity>,
    /// Test runs with `--truth`: squelch accounting against the overs.
    pub truth: Mutex<Option<Truth>>,
    /// Digital decoding of the tuned channel (DMR, TETRA).
    pub digital: Arc<digital::DigitalShared>,
    /// ADS-B on 1090 MHz (see `adsb`).
    pub adsb: Arc<adsb::AdsbShared>,
    /// GSM cell information on a GSM carrier (see `gsm`).
    pub gsm: Arc<gsm::GsmShared>,
    /// Meteor-M weather pictures at 137 MHz (see `meteor`).
    pub meteor: Arc<meteor::MeteorShared>,
    /// DAB+ digital radio on a band III block (see `dab`).
    pub dab: Arc<dab::DabShared>,
    /// Test runs (`--listen-test`): every squelch transition (s from the
    /// start of the recording, or of the stream; open), when `Some`.
    pub squelch_log: Mutex<Option<Vec<(f64, bool)>>>,
    /// Test runs (`--listen-test`): decoded voice played from / until this
    /// audio sample of the DSP output (the `ETERE_RECORD_WAV` timeline),
    /// when `Some`.
    pub voice_log: Mutex<Option<Vec<(u64, bool)>>>,
    /// Sorveglianza (channel watch).
    pub watch: Mutex<watch::WatchReport>,
}

/// Squelch accounting against the ground truth of a recording (`--truth`):
/// seconds per phase of the test (see `TRUTH_PHASES`) and per category
/// (`TruthCat`), counted per block by the DSP thread at the position of the
/// block in the recording.
#[derive(Clone, Debug, Default)]
pub struct Truth {
    /// (start, end) of each over, seconds from the start of the recording.
    pub overs: Vec<(f64, f64)>,
    /// Phase set by the window: 0 before Auto, 1 Auto's first 2 s, 2 Auto
    /// afterwards, 3 Auto finished.
    pub phase: usize,
    pub secs: [[f64; TRUTH_CATS]; TRUTH_PHASES],
}

pub const TRUTH_PHASES: usize = 4;
pub const TRUTH_CATS: usize = 9;
/// Categories of `Truth::secs`.
pub mod truth_cat {
    /// Inside an over (its first `OVER_EDGE_S` excluded): all, audible
    /// (squelch open, not muted), squelch closed, muted by Auto's visits.
    pub const OVER: usize = 0;
    pub const OVER_AUDIBLE: usize = 1;
    pub const OVER_CLOSED: usize = 2;
    pub const OVER_MUTED: usize = 3;
    /// Outside the overs (`AFTER_EDGE_S` after each excluded): all, squelch
    /// open and not muted.
    pub const NOISE: usize = 4;
    pub const NOISE_OPEN: usize = 5;
    /// The same after the last over (the final silence).
    pub const SILENCE: usize = 6;
    pub const SILENCE_OPEN: usize = 7;
    /// Muted outside the overs.
    pub const NOISE_MUTED: usize = 8;
    pub const OVER_EDGE_S: f64 = 0.15;
    pub const AFTER_EDGE_S: f64 = 0.3;
}

impl Truth {
    /// Parses "start end" lines (seconds).
    pub fn parse(text: &str) -> Vec<(f64, f64)> {
        text.lines()
            .filter_map(|l| {
                let mut it = l.split_whitespace();
                Some((it.next()?.parse().ok()?, it.next()?.parse().ok()?))
            })
            .collect()
    }

    /// Accounts `dt` seconds at file time `t` with the squelch `open` and
    /// the audio `muted`.
    pub fn account(&mut self, t: f64, dt: f64, open: bool, muted: bool) {
        use truth_cat::*;
        let ph = self.phase.min(TRUTH_PHASES - 1);
        let a = &mut self.secs[ph];
        let last = self.overs.iter().map(|o| o.1).fold(0.0, f64::max);
        if let Some(&(s, _)) = self.overs.iter().find(|&&(s, e)| t >= s && t < e) {
            if t < s + OVER_EDGE_S {
                return;
            }
            a[OVER] += dt;
            if muted {
                a[OVER_MUTED] += dt;
            } else if open {
                a[OVER_AUDIBLE] += dt;
            } else {
                a[OVER_CLOSED] += dt;
            }
            return;
        }
        if self.overs.iter().any(|&(_, e)| t >= e && t < e + AFTER_EDGE_S) {
            return;
        }
        if muted {
            a[NOISE_MUTED] += dt;
            return;
        }
        a[NOISE] += dt;
        if open {
            a[NOISE_OPEN] += dt;
        }
        if t >= last + AFTER_EDGE_S {
            a[SILENCE] += dt;
            if open {
                a[SILENCE_OPEN] += dt;
            }
        }
    }
}

/// Whole minutes a station's clock is ahead of this computer's local time (or
/// a recording's: `unix` is the moment it was received). Where the computer's
/// zone is not known, universal times are compared.
pub fn clock_ahead(c: &etere_dsp::rds::tables::StationClock, unix: f64) -> i32 {
    let zone = crate::recorder::local_offset_at(unix).unwrap_or(c.offset_half_h as i64 * 1800);
    c.minutes_ahead_of(unix + zone as f64)
}

impl Shared {
    pub fn lock_auto(&self) -> MutexGuard<'_, AutoReport> {
        self.auto.lock().unwrap_or_else(|p| p.into_inner())
    }

    pub fn activity(&self) -> crate::activity::Activity {
        *self.activity.lock().unwrap_or_else(|p| p.into_inner())
    }

    pub fn width_estimate(&self) -> Option<etere_dsp::WidthEstimate> {
        *self.width.lock().unwrap_or_else(|p| p.into_inner())
    }

    pub fn rds(&self) -> Option<etere_dsp::rds::RdsState> {
        self.rds.lock().unwrap_or_else(|p| p.into_inner()).clone()
    }

    pub fn lock_scan(&self) -> MutexGuard<'_, ScanReport> {
        self.scan.lock().unwrap_or_else(|p| p.into_inner())
    }

    pub fn status(&self) -> Status {
        self.lock_status().clone()
    }

    fn lock_status(&self) -> MutexGuard<'_, Status> {
        self.status.lock().unwrap_or_else(|p| p.into_inner())
    }

    pub fn state(&self) -> RunState {
        self.lock_status().state
    }

    pub fn lock_spectrum(&self) -> MutexGuard<'_, SpectrumSlot> {
        self.spectrum.lock().unwrap_or_else(|p| p.into_inner())
    }
}

#[derive(Clone, Copy, Debug)]
pub struct EngineParams {
    pub kind: SourceKind,
    pub source: SourceParams,
    /// VFO offset from the centre, Hz.
    pub offset: f64,
    pub mode: Mode,
    pub bandwidth: f32,
    pub squelch: Option<f32>,
    pub fft_size: usize,
    pub fps: u32,
    pub volume: f32,
    /// Digital decoding of the channel from the first block.
    pub digital: digital::DigitalSetting,
    /// Commands applied before the first block (the automatic squelch,
    /// the noise reduction, the FM audio options, a hint): sent after the
    /// start they would miss the first blocks, whose audio (hiss at full
    /// level with the squelch still open) would be played.
    pub first: [Option<Command>; FIRST_COMMANDS],
}

/// Room for [`EngineParams::first`].
pub const FIRST_COMMANDS: usize = 6;

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Command {
    Center(u64),
    Offset(f64),
    Rate(u32),
    /// Baseband filter, Hz; 0 = automatic.
    BasebandFilter(u32),
    Mode(Mode, f32),
    Bandwidth(f32),
    Squelch(Option<f32>),
    /// Automatic squelch (true: the noise squelch in NFM, a level squelch
    /// whose threshold follows the noise beside the channel in the other
    /// modes) or manual (the level squelch at the threshold of `Squelch`).
    SquelchAuto(bool),
    /// Squelch hysteresis, dB (3 by default).
    SquelchHysteresis(f32),
    Lna(u8),
    Vga(u8),
    Amp(bool),
    FftSize(usize),
    Fps(u32),
    /// Starts Auto (gains, then classification) on the current VFO.
    AutoStart(AutoRequest),
    AutoCancel,
    /// Auto's gain search, once the window applied the classification.
    AutoSearch,
    /// Test hook: the source reports a stall after these seconds, which
    /// exercises the automatic recovery (--force-stall).
    ForceStall(f64),
    /// Test mode `--amp-compare`: Auto's gains, then wait for a transmission
    /// on the VFO, run the amplifier procedure (safety check included), then
    /// listen in interleaved rounds to Auto's amplifier-off and -on gains and
    /// the defaults LNA 16 / VGA 20 off and on (amplifier settings only after
    /// a passed safety check), and end with the amplifier off.
    AmpCompare(AutoRequest),
    /// Test mode `--gain-grid`: as `AmpCompare`, but listens to the whole
    /// grid amplifier x LNA x VGA (a reference setting revisited between the
    /// points), in blocks each preceded by the amplifier procedure.
    GainGrid(AutoRequest),
    /// The same with a given reference setting (Auto's choice).
    GainGridFrom(AutoRequest, etere_dsp::Gains, bool),
    /// Measures the listening width the signal needs (`None` stops it); set
    /// again by the engine after every retune.
    WidthTracking(Option<etere_dsp::WidthKind>),
    ScanStart(ScanRequest),
    ScanStop,
    /// Speech noise reduction on the audio: `None` off, or the method
    /// (click-free).
    Denoise(Option<etere_dsp::DenoiseMethod>),
    /// NFM voice de-emphasis and FM click canceller.
    FmAudio(bool, bool),
    /// Digital decoding of the tuned channel ("Digitale").
    Digital(digital::DigitalSetting),
    /// DMR hint for the channel tuned now (sent after the tuning commands):
    /// the user chose a DMR row of the scan (see `digital::HintGate`).
    DmrHint,
    /// TETRA hint for the channel tuned now (sent after the tuning
    /// commands): the user chose a TETRA row of the scan; the analogue
    /// audio is paused (feature `tetra-voice`).
    #[cfg(feature = "tetra-voice")]
    TetraHint,
    /// Sorveglianza (channel watch).
    Watch(watch::WatchCmd),
    Stop,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AutoRequest {
    /// Identifies the run in the reports.
    pub id: u32,
    /// Band-plan mode for the classifier.
    pub hint: Option<Mode>,
    /// Run the gain phase (false: classification only).
    pub gains: bool,
    /// The user allowed Auto to try the RF amplifier (option, off by default).
    pub try_amp: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AutoPhase {
    Idle,
    Gains,
    Waiting,
    Collecting,
    Done,
    Cancelled,
    Failed,
}

/// One AutoGain step, for the log.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GainStepLog {
    pub gains: etere_dsp::Gains,
    pub m: etere_dsp::Measurement,
    pub next: etere_dsp::Step,
}

/// Channel reading of one comparison segment.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ListenRf {
    pub seq: u32,
    pub gains: etere_dsp::Gains,
    pub amp: bool,
    pub channel_dbfs: f32,
    pub noise_dbfs: f32,
    pub snr_db: f32,
    pub noise_lsb: f32,
    pub clip_fraction: f32,
    /// Converter peak (AC), dBFS.
    pub peak_dbfs: f32,
}

/// Comparison test modes (see `Command::AmpCompare`, `Command::GainGrid`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CompareKind {
    None,
    Candidates,
    Grid,
}

/// Progress of Auto, published by the DSP thread.
#[derive(Clone, Debug)]
pub struct AutoReport {
    pub id: u32,
    pub phase: AutoPhase,
    pub steps: Vec<GainStepLog>,
    pub outcome: Option<etere_dsp::Outcome>,
    /// Classifier noise density while waiting, dBFS/Hz.
    pub noise_dbfs_per_hz: Option<f32>,
    pub progress: f32,
    pub result: Option<etere_dsp::Classification>,
    /// VFO offset the classifier was started at (centre corrections refer to it).
    pub offset_hz: f64,
    pub message: Option<String>,
    /// Outcome of the amplifier trial (only with the option on).
    pub amp_text: Option<String>,
    /// The result came from the quick classification of a steady signal.
    pub quick: bool,
    /// Comparison mode: the settings compared (gains, amplifier), which one
    /// is being listened to (index), a counter bumped at every new listening
    /// segment, and the comparison is over.
    pub listen_candidates: Vec<(etere_dsp::Gains, bool)>,
    pub listen_state: Option<usize>,
    pub listen_seq: u32,
    /// The channel measured once per listening segment (after settling).
    pub listen_rf: Vec<ListenRf>,
    pub compare_done: bool,
    /// Amplifier state at the end of the run, when Auto changed it.
    pub amp_on: Option<bool>,
    /// Auto's setting search: progress (points with their measurements,
    /// points in all, waiting for a transmission), the result (two short
    /// lines, and the figures for the hover), and how much the channel
    /// noise moved from the user's setting to the chosen one (dB; the
    /// squelch threshold follows it).
    pub search_progress: Option<(usize, usize, bool)>,
    pub search_text: Option<(String, String)>,
    pub noise_shift_db: Option<f32>,
    /// Channel S/N of the station at the chosen setting (search), dB: the
    /// squelch margin at the result is half of it, 3-6 dB.
    pub station_snr_db: Option<f32>,
    /// Bumped on every change.
    pub seq: u64,
}

impl Default for AutoReport {
    fn default() -> Self {
        AutoReport {
            id: 0,
            phase: AutoPhase::Idle,
            steps: Vec::new(),
            outcome: None,
            noise_dbfs_per_hz: None,
            progress: 0.0,
            result: None,
            offset_hz: 0.0,
            message: None,
            amp_text: None,
            quick: false,
            listen_candidates: Vec::new(),
            listen_state: None,
            listen_seq: 0,
            listen_rf: Vec::new(),
            compare_done: false,
            amp_on: None,
            search_progress: None,
            search_text: None,
            noise_shift_db: None,
            station_snr_db: None,
            seq: 0,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ScanRequest {
    pub id: u32,
    pub start_hz: f64,
    pub stop_hz: f64,
    pub threshold_db: f32,
    /// Stop after this many passes (None: until stopped).
    pub max_passes: Option<u32>,
    pub rate: u32,
    pub fft: usize,
    pub frames: u32,
    /// The user allowed the scan to try the RF amplifier per tuning.
    pub try_amp: bool,
}

/// Screenshot runs only (`--scan-rate` / `--scan-fft` with `--screenshot`):
/// the window's scan at another rate and FFT, e.g. on a 2 MS/s recording.
/// 0: the normal values.
pub static TEST_SCAN_RATE: AtomicU32 = AtomicU32::new(0);
pub static TEST_SCAN_FFT: AtomicU32 = AtomicU32::new(0);

impl ScanRequest {
    pub fn new(id: u32, start_hz: f64, stop_hz: f64, threshold_db: f32) -> ScanRequest {
        let rate = match TEST_SCAN_RATE.load(Ordering::Relaxed) {
            0 => SCAN_RATE,
            r => r,
        };
        let fft = match TEST_SCAN_FFT.load(Ordering::Relaxed) {
            0 => SCAN_FFT,
            n => n as usize,
        };
        ScanRequest { id, start_hz, stop_hz, threshold_db, max_passes: None, rate, fft, frames: SCAN_FRAMES, try_amp: false }
    }
}

/// Gains (and amplifier) chosen for one tuning of the scan.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TuneGains {
    pub centre_hz: f64,
    pub gains: etere_dsp::Gains,
    pub amp: bool,
    pub noise_lsb: f32,
    pub reason: etere_dsp::Reason,
}

/// One re-observation of a candidate internal line.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CheckLog {
    pub pass: u32,
    pub entry_id: u32,
    pub freq_hz: f64,
    pub real: bool,
    pub over_floor_db: f32,
    pub rate: u32,
    pub centre_hz: f64,
    /// After an absence: present in the scan's own tuning, and its level
    /// over the floor there.
    pub scan_look: Option<(bool, f32)>,
    pub outcome: crate::scancheck::CheckStep,
}

/// One identification snapshot result, for the log.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SnapLog {
    pub pass: u32,
    pub entry_id: u32,
    pub freq_hz: f64,
    /// Hardware centre of the snapshot.
    pub centre_hz: f64,
    pub outcome: etere_dsp::snapshot::Outcome,
    /// The entry's verdict after this result.
    pub settled: Option<etere_dsp::ident::Settled>,
}

/// Scan state, shared with the UI (which renders the composite from it).
#[derive(Default)]
pub struct ScanReport {
    pub id: u32,
    pub running: bool,
    pub scanner: Option<etere_dsp::Scanner>,
    /// Tuning in progress within the pass, and the number of tunings.
    pub tune_index: usize,
    pub tunes: usize,
    /// Identification snapshots: taken, skipped because the worker was
    /// busy, skipped for lack of time budget; results per emission.
    pub snapshots: u32,
    pub snapshots_busy: u32,
    pub snapshots_budget: u32,
    /// Content snapshots taken by re-observations from a look that found
    /// the row present; skipped because the worker was busy; abandoned
    /// because blocks were lost.
    pub look_snapshots: u32,
    pub look_snapshots_busy: u32,
    pub look_snapshots_lost: u32,
    /// Dwells on strong intermittent rows: made, found present, stream
    /// seconds spent in them.
    pub dwells: u32,
    pub dwells_found: u32,
    pub dwell_seconds: f64,
    /// Absence proofs attempted (scan tuning, other, scan tuning again) and
    /// the time between the two scan-tuning looks of each, seconds.
    pub sandwiches: u32,
    pub sandwich_gaps: Vec<f32>,
    /// The latest results (bounded: older ones are dropped in blocks,
    /// `snaps_dropped` counts them).
    pub snaps: Vec<SnapLog>,
    pub snaps_dropped: usize,
    /// Worker time on snapshots, and DSP-thread time spent collecting them,
    /// seconds; time the sweep spent waiting for snapshot samples, seconds.
    pub worker_seconds: f64,
    pub snapshot_dsp_seconds: f64,
    /// Listening of the 433 / 868 MHz bands (see `scan::LISTEN_BANDS`):
    /// listenings, stream seconds listened, processing seconds of the DSP
    /// thread, valid frames, frames found to be receiver copies.
    pub listens: u32,
    pub listen_stream_s: f64,
    pub listen_proc_s: f64,
    pub listen_frames: u32,
    pub listen_copies: u32,
    /// Telemetry listenings (see `tlmscan`) and their stream seconds.
    pub tlm_listens: u32,
    pub tlm_listen_s: f64,
    pub snapshot_stream_seconds: f64,
    /// Time spent in `Scanner::add_chunk_at` and `end_pass`, seconds.
    pub scanner_seconds: f64,
    /// Duration of each completed pass (sweep, snapshots, checks), seconds.
    pub pass_seconds: Vec<f64>,
    /// Duration of the sweep part of each pass (with its snapshots, without
    /// the checks), seconds.
    pub sweep_seconds: Vec<f64>,
    /// Settle time used after each retune, seconds.
    pub settle_s: f64,
    pub frames_per_tune: u32,
    pub fft_size: usize,
    pub rate: u32,
    /// What the scan is doing now (Italian, short).
    pub activity: String,
    pub tune_gains: Vec<Option<TuneGains>>,
    pub checks: Vec<CheckLog>,
    /// Lines with confirmed absences but no verdict yet (frequency, count).
    pub pending_absences: Vec<(f64, u32)>,
    /// Chunks taken with an under-dithered converter / with clipping.
    pub under_dithered_chunks: u32,
    pub clipped_chunks: u32,
    pub chunks: u32,
    /// Amplifier trial outcomes per tuning (centre, text).
    pub amp_texts: Vec<(f64, String)>,
    pub error: Option<String>,
    pub seq: u64,
}

pub type RepaintFn = Arc<dyn Fn() + Send + Sync>;

pub struct Engine {
    tx: Sender<Command>,
    pub shared: Arc<Shared>,
    thread: Option<JoinHandle<()>>,
}

impl Engine {
    pub fn start(params: EngineParams, sink: AudioSink, repaint: Option<RepaintFn>) -> Engine {
        let shared = Arc::new(Shared {
            status: Mutex::new(Status {
                state: RunState::Starting,
                description: String::new(),
                failure: None,
                warning: None,
            }),
            stats: Stats { device_overruns: AtomicU64::new(u64::MAX), ..Stats::default() },
            spectrum: Mutex::new(SpectrumSlot::default()),
            audio: Arc::new(AudioShared::new(params.volume)),
            auto: Mutex::new(AutoReport::default()),
            scan: Mutex::new(ScanReport::default()),
            width: Mutex::new(None),
            rds: Mutex::new(None),
            activity: Mutex::new(crate::activity::Activity::default()),
            truth: Mutex::new(None),
            digital: Arc::new(digital::DigitalShared::with_memory(digital::session_memory())),
            adsb: Arc::new(adsb::AdsbShared::new()),
            gsm: Arc::new(gsm::GsmShared::new()),
            meteor: Arc::new(meteor::MeteorShared::new()),
            dab: Arc::new(dab::DabShared::new()),
            squelch_log: Mutex::new(None),
            voice_log: Mutex::new(None),
            watch: Mutex::new(watch::WatchReport::default()),
        });
        let (tx, rx) = mpsc::channel();
        // Queued before the thread starts: its loop takes them before the
        // first block.
        for c in params.first.iter().flatten() {
            let _ = tx.send(*c);
        }
        let sh = shared.clone();
        let thread = std::thread::Builder::new()
            .name("etere-dsp".into())
            .spawn(move || dsp::run(params, rx, sh, sink, repaint))
            .expect("cannot spawn DSP thread");
        Engine { tx, shared, thread: Some(thread) }
    }

    pub fn send(&self, c: Command) {
        let _ = self.tx.send(c);
    }

    pub fn set_volume(&self, v: f32) {
        self.shared.audio.set_volume(v);
    }

    /// Asks the thread to stop; does not wait.
    pub fn request_stop(&self) {
        self.send(Command::Stop);
    }

    pub fn is_finished(&self) -> bool {
        self.thread.as_ref().is_none_or(|t| t.is_finished())
    }

    /// Stops and waits for the thread.
    pub fn join(mut self) {
        self.request_stop();
        if let Some(t) = self.thread.take() {
            let _ = t.join();
        }
    }
}
