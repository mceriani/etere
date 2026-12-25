//! Range scan, DSP-thread side. Listening is suspended while it runs.
//!
//! Per tuning, on the first visit (and again whenever a chunk clipped or
//! read under-dithered): AutoGain seeded from the neighbouring tuning, then,
//! only if the user enabled the option, the RF amplifier trial; then the
//! sweep proper: discard `SETTLE_S`, average `frames` FFT frames, hand the
//! spectrum to the scanner with the gains used; then, if the chunk showed
//! emissions not yet identified and the time budget allows, a short raw IQ
//! snapshot at the same tuning, handed to a worker thread that identifies
//! them (the sweep never waits for it). At the end of each pass:
//! a listening of the rows in which a snapshot heard the telemetry modem
//! (see `tlmscan`; most passes have none), then re-observations of the
//! candidate rows (different sample rate, hardware centre and baseband
//! filter) within a time budget, strongest first; rows left over go first in
//! the next pass.

use std::io::Write;
use std::sync::OnceLock;
use std::time::Instant;

use etere_dsp::scandump::{self, DumpHeader, Record};

use etere_dsp::scan::{IntermittentCheckCriteria, InternalCheck, InternalCheckCriteria};
use etere_dsp::snapshot::{Target, SNAPSHOT_S};
use etere_dsp::{AutoGain, Detection, Gains, Measurement, ScanConfig, Scanner, Step, Window};

use super::probe::Probe;
use super::snapwork::{Job, SnapWorker};
use super::tlmscan::{self, Heard, TlmListen};
use super::{CheckLog, ScanRequest, Shared, SnapLog, TuneGains, SETTLE_S};
use super::ampproc::{AmpProcedure, Next};
use crate::ampdecide::LevelSample;
use crate::source::Source;
use crate::{bandplan, scancheck};

/// Test modes only (`--scan-dump`): every chunk fed to the scanner, pass
/// ends and line checks are written here for offline replay.
pub static SCAN_DUMP: OnceLock<std::path::PathBuf> = OnceLock::new();

/// See [`dominated`].
const NEIGHBOUR_GAP_HZ: f64 = 12_500.0;
const DOMINATED_DB: f32 = 20.0;
/// Emissions identified per snapshot at most.
const MAX_SNAP_TARGETS: usize = 12;
/// Widest emission a snapshot analyses (its extraction keeps +-200 kHz).
const SNAP_MAX_WIDTH_HZ: f64 = 200_000.0;
/// Margin between a target and the edge of the sampled band, Hz.
const SNAP_EDGE_HZ: f64 = 250_000.0;
/// In wide digital allocations (TV, DAB, telephony) only narrow emissions
/// clearly above their surroundings are looked at.
const WIDE_ALLOC_MAX_WIDTH_HZ: f64 = 250_000.0;
const WIDE_ALLOC_MIN_SNR_DB: f32 = 15.0;
/// Snapshot results kept for the log before the oldest half is dropped.
const MAX_SNAP_LOG: usize = 2048;
/// Time spent on re-observations per pass at most (seconds; a check is not
/// started after it): every candidate row gets checked over the passes,
/// the scan keeps sweeping. Board: a check takes about 90 ms when the row
/// is present, about 200 ms when absent (with the look in the scan tuning).
const CHECK_BUDGET_S: f64 = 10.0;
/// A proposed line this close to one already re-observed is the same line.
const CHECKED_SAME_HZ: f64 = 3_000.0;
/// Strength over the floor (dB) of an intermittent line worth a check.
const INTERMITTENT_MIN_SNR_DB: f32 = 20.0;
/// FFT frames per gain-search measurement.
const GAIN_FRAMES: u32 = 8;

/// A band of small devices listened to after each pass whose range meets
/// it: decoded for 2 s on average (drawn per pass in `LISTEN_MIN_S..LISTEN_MAX_S`)
/// at `rate`, the hardware centre alternating between `centres` from one
/// pass to the next (a receiver copy moves with the centre, a device does
/// not: see `etere_dsp::Device::confirmed`). The centres are 150 kHz or more
/// apart and 60 kHz or more from 433.92, 868.30, 868.95 and 869.525 MHz
/// (the busiest channels: the DC spike stays off them); at 169 MHz (meters,
/// Wireless M-Bus mode N) 80 kHz or more from the band.
pub struct ListenBand {
    pub lo_hz: f64,
    pub hi_hz: f64,
    pub rate: u32,
    pub centres: [f64; 2],
}

pub static LISTEN_BANDS: [ListenBand; 4] = [
    // 2 MS/s (filter 1.75 MHz): each centre misses at most 70 kHz of one
    // band edge, the other centre covers it.
    ListenBand { lo_hz: 433.05e6, hi_hz: 434.79e6, rate: 2_000_000, centres: [433.845e6, 433.995e6] },
    // 868-870 MHz: two 2 MS/s tunings, both in every pass (one 8 MS/s
    // tuning cost 17.8 % of a core in the detector alone, over the 10 %
    // allowed; a 2 MS/s one 3.5 %). Each holds +-0.875 MHz: the lower one
    // 867.5-869.3 / 867.7-869.4 MHz, the upper 868.4-870.2 / 868.6-870.3 MHz.
    ListenBand { lo_hz: 868.0e6, hi_hz: 870.0e6, rate: 2_000_000, centres: [868.40e6, 868.55e6] },
    ListenBand { lo_hz: 868.0e6, hi_hz: 870.0e6, rate: 2_000_000, centres: [869.30e6, 869.45e6] },
    // 169.400-169.475 MHz (meters, Wireless M-Bus mode N): the band 80-155
    // kHz above the lower centre, 85-160 kHz below the upper one.
    ListenBand { lo_hz: 169.400e6, hi_hz: 169.475e6, rate: 2_000_000, centres: [169.32e6, 169.56e6] },
];
/// Listening time per pass, s: drawn uniformly in this range (mean 2 s).
const LISTEN_MIN_S: f64 = 1.5;
const LISTEN_MAX_S: f64 = 2.5;
/// Frames of one protocol at the same instant (s) with the same content on
/// two frequencies: one is the receiver's copy of the other.
const COPY_SAME_TIME_S: f64 = 0.005;

/// Test runs on recordings (`--ism-two-centres`): the recording has one
/// centre; the passes count as alternately from the first and the second
/// listening centre (emulation of the alternation).
pub static ISM_TWO_CENTRES: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// The listening in progress.
struct Listen {
    band: usize,
    /// Index of the listening centre (0, 1) and the hardware centre.
    centre_idx: u8,
    centre_hz: f64,
    rate: u32,
    rx: Box<etere_dsp::ism::IsmReceiver>,
    /// The known LoRa channels of the band.
    lora: super::lora::LoraListen,
    /// First sample listened (after the settling), samples to listen.
    from: u64,
    want: u64,
    got: u64,
    reports: Vec<etere_dsp::ism::BurstReport>,
    proc_s: f64,
}
/// Survey of the strongest band (FM broadcast) for the amplifier safety
/// check: hardware centres and the gains used (low, so nothing clips).
const SURVEY_CENTRES: [f64; 2] = [93_500_000.0, 103_000_000.0];

#[derive(Clone, Copy, Default)]
struct TuneState {
    gains: Option<Gains>,
    amp: bool,
    amp_decided: bool,
    redo: bool,
}

enum Phase {
    /// AutoGain for tuning `tune` (`amp` = with the amplifier on).
    Gain { tune: usize, ag: AutoGain, amp: bool },
    /// The amplifier procedure on `tune` (`at`: centre the hardware is on).
    Amp { tune: usize, proc: Box<AmpProcedure>, at: f64 },
    /// Averaging the chunk of `tune`.
    Sweep { tune: usize },
    /// Listening of a small devices' band (see [`LISTEN_BANDS`]).
    Listen(Box<Listen>),
    /// Telemetry listening at the end of the sweep; then the re-observations
    /// of `checks`.
    Tlm { listen: Box<TlmListen>, checks: Vec<u32> },
    /// Re-observation of candidate rows at the alternate rate. Queue: entry
    /// ids, the next one last.
    Checks { queue: Vec<u32>, current: Option<CheckCurrent> },
    /// Raw IQ for an identification snapshot at tuning `tune` (hardware
    /// centre `centre`); `next` = expected start of the next block.
    Snap { tune: usize, centre: f64, buf: Vec<i8>, targets: Vec<Target>, next: u64, t0: Instant },
    /// Content snapshot of a row a re-observation just found present: the
    /// samples of that look and what follows them in the other tuning (hardware
    /// centre `centre`), up to `SNAPSHOT_S`; `next` = expected start of the
    /// next block. Then the next check.
    LookSnap { queue: Vec<u32>, buf: Vec<i8>, target: Target, centre: f64, next: u64 },
    Finished,
}

/// Where a re-observation is.
#[derive(Clone, Copy, Debug)]
enum Stage {
    /// The look in the other tuning. `dwell`: the row may get this pass's
    /// dwell, once the scan tuning has missed it too (it is off now: a
    /// copy, present in the scan tuning whenever its station is on, never
    /// costs one). `repeat`: this is the dwell, looks repeated (with a gap,
    /// `scancheck::DWELL_GAP_LOOKS`) until one finds the row present or
    /// `scancheck::DWELL_MAX_S` of stream have passed since `from` (the
    /// first look's first sample).
    Other { dwell: bool, repeat: bool, from: Option<u64> },
    /// Empty there: the look in the scan tuning `tune`.
    Scan1 { tune: usize },
    /// Present in the scan tuning (that look ended at stream time `at`,
    /// see `ScanRun::stream_s`): the other tuning again ...
    Other2 { tune: usize, at: f64 },
    /// ... and the scan tuning again (`scancheck::absence_proven`).
    Scan2 { tune: usize, at: f64 },
}

/// A line being re-observed.
#[derive(Clone, Copy, Debug)]
struct CheckCurrent {
    id: u32,
    /// Peak frequency (identifies the line across passes).
    f: f64,
    /// Centre and width of the window the row is measured over.
    wc: f64,
    width: f64,
    /// The level the scan logged for the row (peak over the floor, dB).
    scan_snr: f32,
    /// Hardware centre and sample rate of the other tuning.
    centre: f64,
    rate: u32,
    stage: Stage,
    /// Level over the floor in the other tuning, dB.
    over_other: f32,
    /// The row's content is not recognised yet: a look that finds it
    /// present is followed by a content snapshot.
    snap: bool,
    /// A row already verified real whose content is still unrecognised:
    /// the look (dwell included) only serves the content snapshot and
    /// changes no verdict.
    content_only: bool,
}

pub(super) struct ScanRun {
    pub id: u32,
    req: ScanRequest,
    phase: Phase,
    /// Chunk averaging (scan FFT, `frames`), gain measurements (scan FFT,
    /// `GAIN_FRAMES`) and re-observations (alternate rate).
    chunk: Probe,
    gainp: Probe,
    checkp: Probe,
    pass_start: Instant,
    tunes: Vec<f64>,
    state: Vec<TuneState>,
    user_gains: Gains,
    /// Session survey for the amplifier safety check (owned by the DSP thread).
    pub survey: Option<Vec<LevelSample>>,
    /// Current hardware state.
    cur_gains: Gains,
    cur_amp: bool,
    rate: u32,
    /// Lines already re-observed (frequency, verdict): each is measured once;
    /// an entry proposed again (e.g. after a merge) gets the same verdict.
    checked: Vec<(f64, InternalCheck)>,
    /// Lines with confirmed absences but no verdict yet: frequency (the
    /// latest measured), count, pass of the latest. See
    /// `scancheck::ABSENCES_FOR_INTERNAL`.
    pending_absent: Vec<(f64, u32, u32)>,
    /// Inconclusive checks per line (absent in both tunings: the
    /// transmission ended); a line is no longer proposed after
    /// `scancheck::MAX_INCONCLUSIVE`.
    inconclusive: Vec<(f64, u32)>,
    /// The look at a line in the scan's own tuning after an absence.
    scanp: Probe,
    /// Baseband filter currently set (`0` = automatic).
    filter: u32,
    /// Start of this pass's re-observations (see [`CHECK_BUDGET_S`]).
    checks_started: Instant,
    /// Candidate rows the budget left over: first in the next pass.
    carry: Vec<u32>,
    /// Scan dump (test modes), see [`SCAN_DUMP`].
    dump: Option<std::io::BufWriter<std::fs::File>>,
    /// The source has only fixed (recorded) tunings: no line checks, which
    /// need other rates and centres.
    fixed: bool,
    /// Identification snapshots: the worker, the time credit (seconds of
    /// stream: each tuning's sweep time is added, a snapshot spends its
    /// length, so snapshots take at most as long as the sweep) and the
    /// sample index at which the current tuning started.
    worker: SnapWorker,
    credit_s: f64,
    tune_started: u64,
    /// The end was logged.
    ended: bool,
    /// Raw IQ of the current look in the other tuning (for a content
    /// snapshot, see [`Phase::LookSnap`]) and the expected start of its next
    /// block. Lent by the snapshot worker.
    look_buf: Option<Vec<i8>>,
    look_next: u64,
    /// Dwells (see [`Stage::Other`]): back-off per line (frequency, failed
    /// dwells, passes with a sighting still to wait); rows eligible in this
    /// pass's checks; a dwell made in this pass (one per pass).
    dwell_wait: Vec<(f64, u32, u32)>,
    /// Look snapshots: line, tries, passes still to wait (the same
    /// back-off), and whether this pass's one look snapshot was taken.
    snap_wait: Vec<(f64, u32, u32)>,
    snap_used: bool,
    /// Stream seconds spent on dwells and on look snapshots (budgets, see
    /// `scancheck::within_budget`).
    dwell_spent_s: f64,
    snap_spent_s: f64,
    dwell_ids: Vec<u32>,
    dwell_used: Option<u32>,
    /// Frequency correction in use when the scan started: every frequency
    /// of the scan (tunings, rows) is in its frame, whatever the user sets
    /// meanwhile (see [`Self::set_freq`]).
    scan_ppm: f32,
    ppm_noted: bool,
    /// Stream time, seconds: every block received and every block
    /// discarded after a command, at the rate it was taken (the time axis
    /// of the signals, also across rate changes).
    stream_s: f64,
    /// Bands of [`LISTEN_BANDS`] the range meets, and the next to listen to
    /// at the end of this pass.
    listen: Vec<usize>,
    listen_next: usize,
    /// Telemetry listenings: hinted lines, stream seconds spent, stream time
    /// at the start of this pass.
    tlm_lines: tlmscan::Lines,
    tlm_spent_s: f64,
    pass_start_s: f64,
    /// Hardware centre last asked for (scan frame).
    centre_hz: f64,
}

/// Decision-log summary: passes, entries by group, identifications.
fn scan_summary(s: &super::ScanReport) -> String {
    use crate::scanfmt::{group, Group};
    let Some(sc) = s.scanner.as_ref() else { return "no data".into() };
    let e = sc.log().entries();
    let count = |g: Group| e.iter().filter(|x| group(x) == g).count();
    format!(
        "{} passes, entries: {} confirmed, {} not confirmed (of which {} to be verified, {} present with content not recognised), {} noise floor, {} receiver artefacts; {} identified, {} snapshots",
        sc.passes_completed(),
        count(Group::Confirmed),
        count(Group::Unconfirmed),
        e.iter().filter(|x| crate::scanfmt::awaiting_check(x)).count(),
        e.iter().filter(|x| crate::scanfmt::present_unrecognised(x)).count(),
        count(Group::Noise),
        count(Group::Artefact),
        e.iter().filter(|x| x.tally.settled().is_some()).count(),
        s.snapshots
    )
}

/// Blocks skipped between FFT frames so the analysis costs at most about
/// one 16384-point FFT per 64 KiB block at 20 MS/s.
fn probe_stride(rate: u32, fft: usize) -> u32 {
    let work = rate as f64 / 20e6 * fft as f64 / 16_384.0;
    work.ceil().max(1.0) as u32
}

/// Emissions of a chunk worth a snapshot: detected in it, not artefacts or
/// noise structure, not yet settled on a type (carriers and "unknown" stay
/// eligible, after the unsettled ones), narrow enough and away from the band
/// edges; in wide digital allocations only narrow, strong ones. Unsettled
/// first, then strongest first.
/// A detection next to a much stronger one (within [`NEIGHBOUR_GAP_HZ`]
/// of its edge, [`DOMINATED_DB`] or more above it): its snapshot would
/// mostly see the neighbour's skirt, a verdict not about this row.
fn dominated(d: &Detection, dets: &[Detection]) -> bool {
    dets.iter().any(|n| {
        let gap = (n.centre_hz - d.centre_hz).abs() - (n.width_hz + d.width_hz) / 2.0;
        n.centre_hz != d.centre_hz && gap < NEIGHBOUR_GAP_HZ && n.snr_db - d.snr_db >= DOMINATED_DB
    })
}

fn snapshot_targets(sc: &Scanner, dets: &[Detection], centre: f64, rate: f64) -> Vec<Target> {
    let mut c: Vec<(bool, f32, Target)> = Vec::new();
    for d in dets {
        if d.pedestal || d.image_suspect || d.width_hz > SNAP_MAX_WIDTH_HZ {
            continue;
        }
        let f = d.centre_hz;
        if (f - centre).abs() + SNAP_EDGE_HZ > rate / 2.0 {
            continue;
        }
        if bandplan::wide_digital(f).is_some() && (d.width_hz > WIDE_ALLOC_MAX_WIDTH_HZ || d.snr_db < WIDE_ALLOC_MIN_SNR_DB) {
            continue;
        }
        if dominated(d, dets) {
            continue;
        }
        let Some(e) = sc.log().entry_at(f) else { continue };
        if e.pedestal || e.artefact().is_some() || e.device.is_some() || e.tally.final_type() || c.iter().any(|x| x.2.id == e.id) {
            continue;
        }
        let target = Target {
            id: e.id,
            freq_hz: f,
            width_hz: d.width_hz,
            hint: bandplan::mode_hint(f),
            channel_hz: bandplan::channel_width_hz(f),
            plausible: bandplan::plausible_kinds(f).to_vec(),
        };
        c.push((e.tally.settled().is_none(), d.snr_db, target));
    }
    c.sort_by(|a, b| b.0.cmp(&a.0).then(b.1.total_cmp(&a.1)));
    c.truncate(MAX_SNAP_TARGETS);
    c.into_iter().map(|x| x.2).collect()
}

/// The tuning centred on `centre` covers `f`: inside its usable span, outside
/// its DC gap.
fn covers(cfg: &ScanConfig, centre: f64, f: f64) -> bool {
    let d = (f - centre).abs();
    d <= cfg.usable_hz() / 2.0 && d >= cfg.dc_hz()
}

fn settle(rate: u32) -> u64 {
    (SETTLE_S * rate as f64) as u64
}

impl ScanRun {
    #[allow(clippy::too_many_arguments)]
    pub fn start(
        req: ScanRequest,
        source: &mut Source,
        total: u64,
        shared: &Shared,
        user_gains: Gains,
        user_amp: bool,
        survey: Option<Vec<LevelSample>>,
    ) -> Result<ScanRun, String> {
        // A frame must fit in one 64 KiB transfer (the probe does not join blocks).
        let mut req = req;
        req.fft = req.fft.clamp(1024, crate::source::SCAN_BLOCK / 2);
        source.set_sample_rate(req.rate)?;
        source.set_baseband_filter(0)?;
        source.set_small_blocks(true)?;
        let mut cfg = ScanConfig::new(req.start_hz, req.stop_hz, req.rate as f64);
        cfg.threshold_db = req.threshold_db;
        cfg.frames_averaged = req.frames;
        cfg.window = Window::BlackmanHarris;
        cfg.bin_hz = (req.rate as f64 / req.fft as f64).max(500.0);
        // Widest emission plausible in the range (band plan): groups the
        // sidebands of one emission, and lets the log tell noise structure.
        cfg.max_emission_hz = bandplan::max_emission_in(req.start_hz, req.stop_hz);
        // Channel raster (band plan): splits blocks of adjacent channels that
        // no valley separates; its phase is estimated from the data.
        cfg.channel_raster_hz = bandplan::raster_in(req.start_hz, req.stop_hz);
        let dump = SCAN_DUMP.get().and_then(|p| std::fs::File::create(p).ok()).map(|f| {
            let mut w = std::io::BufWriter::with_capacity(1 << 20, f);
            let mut b = Vec::new();
            scandump::encode_header(&DumpHeader::from_config(&cfg, req.fft as u32), &mut b);
            let _ = w.write_all(&b);
            w
        });
        let mut scanner = Scanner::new(cfg);
        // Live sources: a row is shown confirmed only once re-observed real
        // (see `scanfmt::group`); recordings keep the log's own rule.
        scanner.log_mut().set_verify_required(!source.fixed_tunings());
        // Recordings: if the planned centres were not recorded, the scan
        // visits the recorded centres that overlap the range instead (a
        // retune to an unrecorded centre would replay another centre's data
        // under the wrong frequency).
        if source.fixed_tunings() {
            if let Some(cat) = crate::source::file::catalog() {
                let rec = cat.centres_at(req.rate);
                let recorded = |c: f64| rec.iter().any(|&r| (r - c).abs() <= 1_000.0);
                if !scanner.tunes().iter().all(|t| recorded(t.centre_hz)) {
                    let half = scanner.config().usable_hz() / 2.0;
                    let mut c: Vec<f64> = rec.iter().copied().filter(|&r| r + half > req.start_hz && r - half < req.stop_hz).collect();
                    c.sort_by(f64::total_cmp);
                    c.dedup();
                    if !c.is_empty() {
                        crate::applog!(
                            "scansione su registrazioni: centri pianificati non registrati, uso i centri registrati {}",
                            c.iter().map(|x| format!("{:.3}", x / 1e6)).collect::<Vec<_>>().join(", ")
                        );
                        scanner.set_tunes(c.iter().enumerate().map(|(i, &centre_hz)| etere_dsp::scan::Tune { centre_hz, sweep: (i % 2) as u8 }).collect());
                    }
                }
            }
        }
        let tunes: Vec<f64> = scanner.tunes().iter().map(|t| t.centre_hz).collect();
        let n = tunes.len();
        {
            let mut s = shared.lock_scan();
            *s = super::ScanReport {
                id: req.id,
                running: true,
                scanner: Some(scanner),
                tune_index: 0,
                tunes: n,
                settle_s: SETTLE_S,
                frames_per_tune: req.frames,
                fft_size: req.fft,
                rate: req.rate,
                tune_gains: vec![None; n],
                activity: "gain adjustment".into(),
                seq: s.seq.wrapping_add(1),
                ..Default::default()
            };
        }
        let mut run = ScanRun {
            id: req.id,
            req,
            phase: Phase::Finished,
            // One block in two at 20 MS/s: a 32768-point FFT per 1.6 ms block
            // left the DSP thread too little margin (blocks dropped).
            chunk: Probe::with_stride(req.fft, req.frames, probe_stride(req.rate, req.fft)),
            gainp: Probe::with_stride(req.fft, GAIN_FRAMES, probe_stride(req.rate, req.fft)),
            checkp: Probe::new(req.fft, req.frames),
            pass_start: Instant::now(),
            tunes,
            state: vec![TuneState::default(); n],
            user_gains,
            survey,
            cur_gains: user_gains,
            cur_amp: user_amp,
            rate: req.rate,
            checked: Vec::new(),
            pending_absent: Vec::new(),
            inconclusive: Vec::new(),
            scanp: Probe::with_stride(req.fft, req.frames, probe_stride(req.rate, req.fft)),
            filter: 0,
            checks_started: Instant::now(),
            carry: Vec::new(),
            dump,
            fixed: source.fixed_tunings(),
            ended: false,
            look_buf: None,
            look_next: 0,
            dwell_wait: Vec::new(),
            snap_wait: Vec::new(),
            snap_used: false,
            dwell_spent_s: 0.0,
            snap_spent_s: 0.0,
            dwell_ids: Vec::new(),
            dwell_used: None,
            stream_s: 0.0,
            // Recordings have one tuning: each band is listened to once.
            listen: LISTEN_BANDS
                .iter()
                .enumerate()
                .filter(|(i, b)| b.lo_hz < req.stop_hz && b.hi_hz > req.start_hz && !(source.fixed_tunings() && LISTEN_BANDS[..*i].iter().any(|o| o.lo_hz == b.lo_hz)))
                .map(|(i, _)| i)
                .collect(),
            listen_next: 0,
            tlm_lines: tlmscan::Lines::default(),
            tlm_spent_s: 0.0,
            pass_start_s: 0.0,
            centre_hz: f64::NAN,
            scan_ppm: crate::freqcorr::ppm(),
            ppm_noted: false,
            worker: SnapWorker::new(),
            credit_s: 0.0,
            tune_started: total,
        };
        crate::applog!(
            "scansione avviata: {:.3}-{:.3} MHz, soglia {} dB sul rumore, {} sintonie a {} MS/s, prova dell'amplificatore {}",
            req.start_hz / 1e6,
            req.stop_hz / 1e6,
            req.threshold_db,
            n,
            req.rate as f64 / 1e6,
            if req.try_amp { "consentita" } else { "no" }
        );
        if run.fixed {
            crate::applog!("scansione su registrazioni: verifiche delle righe saltate (servono sintonie non registrate)");
        }
        // The scan starts with the amplifier off unless the user had it on:
        // then it stays as the user chose (the option only ever adds trials).
        run.enter_tune(0, total, source, shared)?;
        Ok(run)
    }

    pub fn finished(&self) -> bool {
        matches!(self.phase, Phase::Finished)
    }

    pub fn stop(&mut self, shared: &Shared, error: Option<String>) {
        self.phase = Phase::Finished;
        let mut s = shared.lock_scan();
        if let Some(e) = &error {
            crate::applog!("scansione interrotta da un errore: {e}");
        }
        if !self.ended {
            self.ended = true;
            crate::applog!("scansione fermata: {}", scan_summary(&s));
        }
        if s.id == self.id {
            s.running = false;
            s.activity.clear();
            if error.is_some() {
                s.error = error;
            }
            s.seq = s.seq.wrapping_add(1);
        }
    }

    fn set_hw(&mut self, source: &mut Source, g: Gains, amp: bool) -> Result<(), String> {
        if g.lna != self.cur_gains.lna {
            source.set_lna(g.lna)?;
        }
        if g.vga != self.cur_gains.vga {
            source.set_vga(g.vga)?;
        }
        if amp != self.cur_amp {
            source.set_amp(amp)?;
        }
        self.cur_gains = g;
        self.cur_amp = amp;
        Ok(())
    }

    fn activity(shared: &Shared, text: &str) {
        let mut s = shared.lock_scan();
        s.activity.clear();
        s.activity.push_str(text);
        s.seq = s.seq.wrapping_add(1);
    }

    /// Seed for a tuning's gain search: the nearest tuning already set
    /// (None for the first: AutoGain then starts from the minimum, LNA first).
    fn seed(&self, tune: usize) -> Option<Gains> {
        let c = self.tunes[tune];
        self.state
            .iter()
            .zip(&self.tunes)
            .filter_map(|(s, &f)| s.gains.map(|g| (g, (f - c).abs())))
            .min_by(|a, b| a.1.total_cmp(&b.1))
            .map(|x| x.0)
    }

    /// Moves to tuning `tune`: gain search if needed, else the sweep.
    fn enter_tune(&mut self, tune: usize, now: u64, source: &mut Source, shared: &Shared) -> Result<(), String> {
        self.set_freq(source, self.tunes[tune].round())?;
        self.drain_source(source);
        self.tune_started = now;
        {
            let mut s = shared.lock_scan();
            s.tune_index = tune;
            s.seq = s.seq.wrapping_add(1);
        }
        let st = self.state[tune];
        match st.gains {
            Some(g) if !st.redo => {
                self.set_hw(source, g, st.amp)?;
                self.chunk.arm(now + settle(self.rate));
                self.phase = Phase::Sweep { tune };
            }
            _ => {
                let amp = st.amp_decided && st.amp;
                let ag = match self.seed(tune) {
                    Some(g) => AutoGain::starting_at(g),
                    None => AutoGain::new(),
                };
                self.set_hw(source, ag.first(), amp)?;
                self.gainp.arm(now + settle(self.rate));
                self.phase = Phase::Gain { tune, ag, amp };
                Self::activity(shared, "gain adjustment");
            }
        }
        Ok(())
    }

    /// Processes one block (`start` = index of its first sample). Returns
    /// true when the UI should repaint.
    pub fn block(&mut self, iq: &[i8], start: u64, source: &mut Source, shared: &Shared) -> bool {
        match self.step(iq, start, source, shared) {
            Ok(repaint) => repaint,
            Err(e) => {
                self.stop(shared, Some(e));
                true
            }
        }
    }

    fn step(&mut self, iq: &[i8], start: u64, source: &mut Source, shared: &Shared) -> Result<bool, String> {
        self.stream_s += (iq.len() / 2) as f64 / self.rate as f64;
        let now = start + (iq.len() / 2) as u64;
        let got = self.collect_snapshots(shared);
        let phase = std::mem::replace(&mut self.phase, Phase::Finished);
        match phase {
            Phase::Finished => Ok(false),
            Phase::Gain { tune, mut ag, amp } => {
                let Some(r) = self.gainp.feed(iq, start) else {
                    self.phase = Phase::Gain { tune, ag, amp };
                    return Ok(false);
                };
                match ag.feed(Measurement::new(&r.reading, r.noise_lsb)) {
                    Step::Try(g) => {
                        self.set_hw(source, g, amp)?;
                        self.gainp.arm(now + settle(self.rate));
                        self.phase = Phase::Gain { tune, ag, amp };
                        Ok(false)
                    }
                    Step::Done(o) => {
                        self.set_hw(source, o.gains, amp)?;
                        self.state[tune].gains = Some(o.gains);
                        self.state[tune].redo = false;
                        {
                            let mut s = shared.lock_scan();
                            if let Some(slot) = s.tune_gains.get_mut(tune) {
                                *slot = Some(TuneGains { centre_hz: self.tunes[tune], gains: o.gains, amp, noise_lsb: o.noise_lsb, reason: o.reason });
                            }
                            s.seq = s.seq.wrapping_add(1);
                        }
                        if self.req.try_amp && !self.state[tune].amp_decided && !amp {
                            let home = self.tunes[tune].round();
                            let (proc, next) = AmpProcedure::start(home, o.gains, self.survey.clone(), &SURVEY_CENTRES, None, "scan");
                            Self::activity(shared, "amplifier trial");
                            self.amp_step(tune, Box::new(proc), home, next, now, source, shared)?;
                        } else {
                            self.chunk.arm(now + settle(self.rate));
                            self.phase = Phase::Sweep { tune };
                            Self::activity(shared, "scan");
                        }
                        Ok(true)
                    }
                }
            }
            Phase::Amp { tune, mut proc, at } => {
                let Some(r) = self.gainp.feed(iq, start) else {
                    self.phase = Phase::Amp { tune, proc, at };
                    return Ok(false);
                };
                let next = proc.feed(&r, self.gainp.spectrum_db());
                self.amp_step(tune, proc, at, next, now, source, shared)
            }
            Phase::Sweep { tune } => {
                let Some(r) = self.chunk.feed(iq, start) else {
                    self.phase = Phase::Sweep { tune };
                    return Ok(false);
                };
                let centre = self.tunes[tune];
                let gains = self.cur_gains;
                let clipped = r.reading.clip_fraction > 0.0;
                if self.dump.is_some() {
                    let spectrum = self.chunk.spectrum_db().to_vec();
                    self.dump(Record::Chunk { centre_hz: centre, gains: Some(gains), amp: self.cur_amp, spectrum });
                }
                let under;
                let mut targets;
                {
                    let mut s = shared.lock_scan();
                    let Some(sc) = s.scanner.as_mut() else { return Ok(true) };
                    let t0 = Instant::now();
                    let dets = sc.add_chunk_at(centre, self.chunk.spectrum_db(), Some(gains)).to_vec();
                    targets = snapshot_targets(sc, &dets, centre, self.rate as f64);
                    // A telemetry row just came on: the listening at the end
                    // of this sweep starts now, not after a snapshot (its
                    // message may be over by then).
                    if tune + 1 == self.tunes.len() && !self.tlm_wanted(sc, sc.passes_completed()).is_empty() {
                        targets.clear();
                    }
                    let dt = t0.elapsed().as_secs_f64();
                    under = sc.last_chunk().is_some_and(|c| c.under_dithered);
                    s.scanner_seconds += dt;
                    s.chunks += 1;
                    if under {
                        s.under_dithered_chunks += 1;
                    }
                    if clipped {
                        s.clipped_chunks += 1;
                    }
                    s.tune_index = tune + 1;
                    s.seq = s.seq.wrapping_add(1);
                }
                // Redo this tuning's gains on the next pass if it went wrong.
                if clipped || under {
                    self.state[tune].redo = true;
                }
                // A snapshot of what this chunk showed, if the budget allows
                // and the worker is free.
                self.credit_s = (self.credit_s + now.saturating_sub(self.tune_started) as f64 / self.rate as f64).min(2.0 * SNAPSHOT_S);
                if !targets.is_empty() {
                    if self.credit_s < SNAPSHOT_S {
                        shared.lock_scan().snapshots_budget += 1;
                    } else if let Some(buf) = self.worker.take_buffer() {
                        self.credit_s -= SNAPSHOT_S;
                        self.phase = Phase::Snap { tune, centre, buf, targets, next: now, t0: Instant::now() };
                        return Ok(true);
                    } else {
                        shared.lock_scan().snapshots_busy += 1;
                    }
                }
                self.after_tune(tune, now, source, shared)?;
                Ok(true)
            }
            Phase::Listen(mut l) => {
                let n = (iq.len() / 2) as u64;
                if start + n <= l.from {
                    self.phase = Phase::Listen(l);
                    return Ok(got);
                }
                let skip = l.from.saturating_sub(start) as usize;
                let take = ((n - skip as u64).min(l.want - l.got)) as usize;
                let t = Instant::now();
                l.rx.process_iq(&iq[2 * skip..2 * (skip + take)], &mut l.reports);
                l.lora.feed(&iq[2 * skip..2 * (skip + take)]);
                l.got += take as u64;
                if l.got < l.want {
                    l.proc_s += t.elapsed().as_secs_f64();
                    self.phase = Phase::Listen(l);
                    return Ok(got);
                }
                l.rx.flush(&mut l.reports);
                l.proc_s += t.elapsed().as_secs_f64();
                self.end_listen(*l, shared);
                self.next_pass(now, source, shared)?;
                Ok(true)
            }
            Phase::Tlm { mut listen, checks } => {
                if !listen.feed(iq, start) {
                    self.phase = Phase::Tlm { listen, checks };
                    return Ok(got);
                }
                self.end_tlm(&listen, shared);
                self.begin_checks(checks, now, source, shared)?;
                Ok(true)
            }
            Phase::Snap { tune, centre, mut buf, targets, next, t0 } => {
                let t = Instant::now();
                if start != next {
                    // Blocks were lost: the snapshot must be contiguous.
                    buf.clear();
                }
                let need = 2 * (SNAPSHOT_S * self.rate as f64) as usize;
                if buf.capacity() < need {
                    buf.reserve_exact(need - buf.len());
                }
                let take = (need - buf.len()).min(iq.len());
                buf.extend_from_slice(&iq[..take]);
                let full = buf.len() >= need;
                if full {
                    let (pass, live) = {
                        let s = shared.lock_scan();
                        let live = s.scanner.as_ref().map(|sc| sc.log().entries().iter().map(|e| e.id).collect()).unwrap_or_default();
                        (s.pass_seconds.len() as u32, live)
                    };
                    self.worker.submit(Job { buf, rate: self.rate, centre_hz: centre, targets, pass, live, proven: false });
                } else {
                    self.phase = Phase::Snap { tune, centre, buf, targets, next: now, t0 };
                }
                {
                    let mut s = shared.lock_scan();
                    s.snapshot_dsp_seconds += t.elapsed().as_secs_f64();
                    if full {
                        s.snapshots += 1;
                        s.snapshot_stream_seconds += t0.elapsed().as_secs_f64();
                    }
                }
                if !full {
                    return Ok(got);
                }
                self.after_tune(tune, now, source, shared)?;
                Ok(true)
            }
            Phase::LookSnap { queue, mut buf, target, centre, next } => {
                let need = 2 * (SNAPSHOT_S * self.rate as f64) as usize;
                if start != next || buf.is_empty() {
                    // Blocks were lost: the snapshot would not be the look's.
                    self.worker.give_back(buf);
                    shared.lock_scan().look_snapshots_lost += 1;
                    self.phase = Phase::Checks { queue, current: None };
                    return Ok(false);
                }
                let take = need.saturating_sub(buf.len()).min(iq.len());
                buf.extend_from_slice(&iq[..take]);
                if buf.len() < need {
                    self.phase = Phase::LookSnap { queue, buf, target, centre, next: now };
                    return Ok(false);
                }
                let (pass, live) = {
                    let s = shared.lock_scan();
                    let live = s.scanner.as_ref().map(|sc| sc.log().entries().iter().map(|e| e.id).collect()).unwrap_or_default();
                    (s.pass_seconds.len() as u32, live)
                };
                self.worker.submit(Job { buf, rate: self.rate, centre_hz: centre, targets: vec![target], pass, live, proven: true });
                shared.lock_scan().look_snapshots += 1;
                self.phase = Phase::Checks { queue, current: None };
                Ok(true)
            }
            Phase::Checks { mut queue, current } => {
                if let Some(cur) = current {
                    match cur.stage {
                        // The look(s) in the other tuning.
                        Stage::Other { dwell, repeat, from } => {
                            let taking = self.checkp.takes(start);
                            if taking {
                                self.keep_look(iq, start);
                            }
                            let from = if taking { from.or(Some(start)) } else { from };
                            let cur = CheckCurrent { stage: Stage::Other { dwell, repeat, from }, ..cur };
                            let Some(r) = self.checkp.feed(iq, start) else {
                                self.phase = Phase::Checks { queue, current: Some(cur) };
                                return Ok(false);
                            };
                            let floor = Self::look_floor(self.checkp.spectrum_db(), self.rate, self.filter, cur.wc - cur.centre, cur.width, r.floor_dbfs);
                            let m = scancheck::measure_row(self.checkp.spectrum_db(), self.rate as f64, cur.wc - cur.centre, cur.width, floor);
                            let cur = CheckCurrent { over_other: m.level_db, ..cur };
                            let look = scancheck::look_verdict(m, cur.scan_snr);
                            let present = look == scancheck::OtherLook::Present;
                            // One dwell per pass: the first eligible row
                            // missed by its first look here and by the scan
                            // tuning's look after it (recognition looks: by
                            // its first look here).
                            let mine = self.dwell_used.is_none_or(|id| id == cur.id);
                            if repeat && mine && !present && from.is_some_and(|f| (now.saturating_sub(f) as f64) < scancheck::DWELL_MAX_S * self.rate as f64) {
                                // Not yet: the next look after a gap (see
                                // `scancheck::DWELL_SPAN_S`), same tuning.
                                self.dwell_used = Some(cur.id);
                                let look = (self.req.fft * self.req.frames as usize) as u64;
                                self.checkp.arm(now + scancheck::dwell_gap(self.rate as f64, look));
                                if let Some(b) = self.look_buf.as_mut() {
                                    b.clear();
                                }
                                self.phase = Phase::Checks { queue, current: Some(cur) };
                                return Ok(false);
                            }
                            if self.dwell_used == Some(cur.id) {
                                self.dwell_done(cur.f, present, !cur.content_only, now, from, shared);
                            }
                            if repeat && !cur.content_only && look != scancheck::OtherLook::Present {
                                // The dwell (after the scan tuning missed it
                                // too) never found it: one inconclusive.
                                self.release_look_buf();
                                self.check_result(cur, look, Some((false, f32::NAN)), shared);
                                self.phase = Phase::Checks { queue, current: None };
                                return Ok(false);
                            }
                            if cur.content_only {
                                // Recognition look: the snapshot if present,
                                // nothing else either way.
                                if present {
                                    match self.look_snap(queue, &cur, now, shared) {
                                        Ok(p) => {
                                            self.phase = p;
                                            return Ok(true);
                                        }
                                        Err(q) => queue = q,
                                    }
                                }
                                self.release_look_buf();
                                self.phase = Phase::Checks { queue, current: None };
                                return Ok(false);
                            }
                            match look {
                                scancheck::OtherLook::Present => {
                                    self.check_result(cur, look, None, shared);
                                    match self.look_snap(queue, &cur, now, shared) {
                                        Ok(p) => {
                                            self.phase = p;
                                            return Ok(true);
                                        }
                                        Err(q) => queue = q,
                                    }
                                }
                                scancheck::OtherLook::Empty => {
                                    self.release_look_buf();
                                    // Absent there: does the scan's own tuning
                                    // still see it? Back to the scan rate, a
                                    // tuning that covers the line, its gains.
                                    if let Some(tune) = self.covering_tune(cur.f, shared) {
                                        self.retune_scan(tune, now, source)?;
                                        self.phase = Phase::Checks { queue, current: Some(CheckCurrent { stage: Stage::Scan1 { tune }, ..cur }) };
                                        return Ok(true);
                                    }
                                    // No tuning covers it (cannot happen for a
                                    // logged line): treat as inconclusive.
                                    self.check_result(cur, look, Some((false, f32::NAN)), shared);
                                }
                                scancheck::OtherLook::Marginal => {
                                    self.release_look_buf();
                                    self.check_result(cur, look, None, shared);
                                }
                            }
                        }
                        // The look in the scan tuning after an empty one.
                        Stage::Scan1 { tune } => {
                            let Some((present, level)) = self.scan_look(iq, start, &cur, tune) else {
                                self.phase = Phase::Checks { queue, current: Some(cur) };
                                return Ok(false);
                            };
                            if present {
                                // On now: the other tuning again, then here
                                // again, to prove it was on while that looked.
                                self.retune_other(&cur, now, source)?;
                                self.phase = Phase::Checks { queue, current: Some(CheckCurrent { stage: Stage::Other2 { tune, at: self.stream_s }, ..cur }) };
                                return Ok(true);
                            }
                            if self.dwell_used.is_none()
                                && self.dwell_ids.first() == Some(&cur.id)
                                && scancheck::within_budget(self.dwell_spent_s, scancheck::DWELL_MAX_S, scancheck::DWELL_FREE_S, scancheck::DWELL_SHARE, self.stream_s)
                            {
                                // Off in both tunings: this pass's dwell, in
                                // the other tuning.
                                self.dwell_used = Some(cur.id);
                                if cur.snap && self.look_buf.is_none() {
                                    self.look_buf = self.worker.take_buffer();
                                }
                                self.retune_other(&cur, now, source)?;
                                self.phase = Phase::Checks { queue, current: Some(CheckCurrent { stage: Stage::Other { dwell: true, repeat: true, from: None }, ..cur }) };
                                return Ok(true);
                            }
                            self.check_result(cur, scancheck::OtherLook::Empty, Some((false, level)), shared);
                        }
                        Stage::Other2 { tune, at } => {
                            let Some(r) = self.checkp.feed(iq, start) else {
                                self.phase = Phase::Checks { queue, current: Some(cur) };
                                return Ok(false);
                            };
                            let floor = Self::look_floor(self.checkp.spectrum_db(), self.rate, self.filter, cur.wc - cur.centre, cur.width, r.floor_dbfs);
                            let m = scancheck::measure_row(self.checkp.spectrum_db(), self.rate as f64, cur.wc - cur.centre, cur.width, floor);
                            let cur = CheckCurrent { over_other: m.level_db, ..cur };
                            let look = scancheck::look_verdict(m, cur.scan_snr);
                            if look == scancheck::OtherLook::Empty {
                                self.retune_scan(tune, now, source)?;
                                self.phase = Phase::Checks { queue, current: Some(CheckCurrent { stage: Stage::Scan2 { tune, at }, ..cur }) };
                                return Ok(true);
                            }
                            self.check_result(cur, look, None, shared);
                        }
                        Stage::Scan2 { tune, at } => {
                            let Some((present, level)) = self.scan_look(iq, start, &cur, tune) else {
                                self.phase = Phase::Checks { queue, current: Some(cur) };
                                return Ok(false);
                            };
                            let gap = self.stream_s - at;
                            let proven = scancheck::absence_proven(true, scancheck::OtherLook::Empty, present, gap);
                            {
                                let mut s = shared.lock_scan();
                                s.sandwiches += 1;
                                s.sandwich_gaps.push(gap as f32);
                            }
                            self.check_result(cur, scancheck::OtherLook::Empty, Some((proven, level)), shared);
                        }
                    }
                }
                self.release_look_buf();
                if !queue.is_empty() && self.checks_started.elapsed().as_secs_f64() >= CHECK_BUDGET_S {
                    // Out of time: the rest go first in the next pass.
                    crate::applog!("scansione: tempo delle verifiche esaurito, {} righe rimandate al passaggio successivo", queue.len());
                    queue.reverse();
                    self.carry = queue;
                    self.next_pass(now, source, shared)?;
                    return Ok(true);
                }
                if let Some(id) = queue.pop() {
                    // Rows checked already no longer compete for the dwell.
                    self.dwell_ids.retain(|&i| i == id || queue.contains(&i));
                    let row = shared.lock_scan().scanner.as_ref().and_then(|sc| {
                        sc.log().get(id).map(|e| (e.peak_hz, e.centre_hz, e.width_hz, e.snr_db, !crate::scanfmt::content_recognised(e), e.internal_check == InternalCheck::VerifiedReal))
                    });
                    if let Some((f, c, width, scan_snr, unrecognised, content_only)) = row {
                        let plan = scancheck::reobservation(f, width, self.req.rate);
                        // Narrow lines are measured around their peak (as
                        // before), wide rows over their extent.
                        let wc = if width / 2.0 <= scancheck::check_tolerance_hz(0.0) { f } else { c };
                        let dwell = self.dwell_ids.contains(&id);
                        // A look that finds the row present also reads its
                        // content, if not recognised yet (worker free).
                        let snap = unrecognised
                            && width <= SNAP_MAX_WIDTH_HZ
                            && !self.snap_used
                            && !self.snap_waiting(f)
                            && scancheck::within_budget(self.snap_spent_s, SNAPSHOT_S, scancheck::LOOK_SNAP_FREE_S, scancheck::LOOK_SNAP_SHARE, self.stream_s);
                        if snap {
                            self.look_buf = self.worker.take_buffer();
                            if self.look_buf.is_none() {
                                shared.lock_scan().look_snapshots_busy += 1;
                            }
                        }
                        if content_only && (!snap || self.look_buf.is_none()) {
                            // A recognition look without a snapshot to take:
                            // pointless (it comes back in a later pass).
                            self.release_look_buf();
                            self.phase = Phase::Checks { queue, current: None };
                            return Ok(false);
                        }
                        // A recognition look dwells from its first look.
                        let dwell_now = self.dwell_used.is_none()
                            && self.dwell_ids.first() == Some(&id)
                            && scancheck::within_budget(self.dwell_spent_s, scancheck::DWELL_MAX_S, scancheck::DWELL_FREE_S, scancheck::DWELL_SHARE, self.stream_s);
                        let cur = CheckCurrent { id, f, wc, width, scan_snr, centre: plan.centre, rate: plan.rate, stage: Stage::Other { dwell, repeat: content_only && dwell_now, from: None }, over_other: f32::NAN, snap, content_only };
                        self.retune_other(&cur, now, source)?;
                        self.phase = Phase::Checks { queue, current: Some(cur) };
                    } else {
                        self.phase = Phase::Checks { queue, current: None };
                    }
                    return Ok(true);
                }
                self.next_pass(now, source, shared)?;
                Ok(true)
            }
        }
    }

    /// Tunes the hardware so that its centre is `hz` in the scan's frame
    /// ([`Self::scan_ppm`]): the source applies the correction in use now,
    /// so the request is converted to that frame first
    /// (`freqcal::scan_frame_request`).
    fn set_freq(&mut self, source: &mut Source, hz: f64) -> Result<(), String> {
        let now = crate::freqcorr::ppm();
        if now != self.scan_ppm && !self.ppm_noted {
            self.ppm_noted = true;
            crate::applog!("scansione: correzione cambiata durante la scansione ({} -> {} ppm): le righe restano nella correzione d'inizio", self.scan_ppm, now);
        }
        self.centre_hz = hz;
        source.set_frequency(crate::freqcal::scan_frame_request(hz, self.scan_ppm as f64, now as f64).round() as u64)
    }

    /// Discards the queued blocks (`Source::drain`), counted in
    /// [`Self::stream_s`].
    fn drain_source(&mut self, source: &mut Source) {
        let blocks = source.drain();
        self.stream_s += (blocks * source.block_bytes() / 2) as f64 / self.rate as f64;
    }

    /// Retunes to the other tuning of `cur` (its rate, filter, centre, the
    /// gains of the nearest scan tuning) and arms the look there.
    fn retune_other(&mut self, cur: &CheckCurrent, now: u64, source: &mut Source) -> Result<(), String> {
        let plan = scancheck::reobservation(cur.f, cur.width, self.req.rate);
        self.set_rate_filter(source, plan.rate, plan.filter_hz)?;
        let g = self.gains_for(cur.f);
        self.set_hw(source, g.0, g.1)?;
        self.set_freq(source, plan.centre)?;
        self.drain_source(source);
        self.checkp.arm(now + settle(self.rate));
        Ok(())
    }

    /// Retunes to scan tuning `tune` (scan rate, its gains) and arms the
    /// look there.
    fn retune_scan(&mut self, tune: usize, now: u64, source: &mut Source) -> Result<(), String> {
        self.go_to_scan_tuning(tune, source)?;
        self.scanp.arm_after_command(now, self.rate, source.block_bytes());
        Ok(())
    }

    fn go_to_scan_tuning(&mut self, tune: usize, source: &mut Source) -> Result<(), String> {
        self.set_rate_filter(source, self.req.rate, 0)?;
        let st = self.state[tune];
        let g = st.gains.unwrap_or(self.user_gains);
        self.set_hw(source, g, st.amp_decided && st.amp)?;
        self.set_freq(source, self.tunes[tune].round())?;
        self.drain_source(source);
        Ok(())
    }

    /// The look at `cur` in scan tuning `tune`, once complete: present (same
    /// rule as in the other tuning) and the level over the floor, dB.
    fn scan_look(&mut self, iq: &[i8], start: u64, cur: &CheckCurrent, tune: usize) -> Option<(bool, f32)> {
        let r = self.scanp.feed(iq, start)?;
        let off = cur.wc - self.tunes[tune].round();
        let floor = Self::look_floor(self.scanp.spectrum_db(), self.rate, self.filter, off, cur.width, r.floor_dbfs);
        let m = scancheck::measure_row(self.scanp.spectrum_db(), self.rate as f64, off, cur.width, floor);
        Some((scancheck::look_verdict(m, cur.scan_snr) == scancheck::OtherLook::Present, m.level_db))
    }

    /// Keeps a block of the look in the other tuning (contiguous only).
    fn keep_look(&mut self, iq: &[i8], start: u64) {
        if let Some(b) = self.look_buf.as_mut() {
            if start != self.look_next {
                b.clear();
            }
            b.extend_from_slice(iq);
            self.look_next = start + (iq.len() / 2) as u64;
        }
    }

    fn release_look_buf(&mut self) {
        if let Some(b) = self.look_buf.take() {
            self.worker.give_back(b);
        }
    }

    /// After a look found `cur` present: the content snapshot from that
    /// look's samples, if the row wants one and they are there.
    /// Gives the queue back otherwise.
    fn look_snap(&mut self, queue: Vec<u32>, cur: &CheckCurrent, now: u64, shared: &Shared) -> Result<Phase, Vec<u32>> {
        let Some(buf) = self.look_buf.take() else { return Err(queue) };
        if !cur.snap || buf.is_empty() || self.look_next != now {
            self.worker.give_back(buf);
            return Err(queue);
        }
        let mut buf = buf;
        let need = 2 * (SNAPSHOT_S * self.rate as f64) as usize;
        if buf.capacity() < need {
            buf.reserve_exact(need - buf.len());
        }
        let target = {
            let s = shared.lock_scan();
            let e = s.scanner.as_ref().and_then(|sc| sc.log().get(cur.id));
            let f = e.map_or(cur.f, |e| e.centre_hz);
            Target { id: cur.id, freq_hz: f, width_hz: cur.width, hint: bandplan::mode_hint(f), channel_hz: bandplan::channel_width_hz(f), plausible: bandplan::plausible_kinds(f).to_vec() }
        };
        self.snap_spent_s += SNAPSHOT_S;
        // This pass's look snapshot; the row then skips 1, 2, 4... passes
        // (the wait goes down at every pass's end, this one's included).
        self.snap_used = true;
        match self.snap_wait.iter_mut().find(|d| (d.0 - cur.f).abs() <= CHECKED_SAME_HZ) {
            Some(d) => {
                d.1 += 1;
                d.2 = scancheck::dwell_backoff(d.1) + 1;
            }
            None => self.snap_wait.push((cur.f, 1, scancheck::dwell_backoff(1) + 1)),
        }
        Ok(Phase::LookSnap { queue, buf, target, centre: cur.centre, next: now })
    }

    /// Line `f` waits before its next look snapshot.
    fn snap_waiting(&self, f: f64) -> bool {
        self.snap_wait.iter().any(|d| d.2 > 0 && (d.0 - f).abs() <= CHECKED_SAME_HZ)
    }

    /// Bookkeeping of a finished dwell at line `f`: a success clears the
    /// line's back-off, a failure lengthens it (`scancheck::dwell_backoff`).
    /// `backoff` false: a recognition look's dwell, whose try was counted
    /// when it was queued.
    fn dwell_done(&mut self, f: f64, found: bool, backoff: bool, now: u64, from: Option<u64>, shared: &Shared) {
        let i = self.dwell_wait.iter().position(|d| (d.0 - f).abs() <= CHECKED_SAME_HZ);
        match (found, i) {
            _ if !backoff => {}
            (true, Some(i)) => {
                self.dwell_wait.remove(i);
            }
            (true, None) => {}
            (false, Some(i)) => {
                let n = self.dwell_wait[i].1 + 1;
                self.dwell_wait[i] = (f, n, scancheck::dwell_backoff(n));
            }
            (false, None) => self.dwell_wait.push((f, 1, scancheck::dwell_backoff(1))),
        }
        let secs = from.map_or(0.0, |a| now.saturating_sub(a) as f64 / self.rate as f64);
        self.dwell_spent_s += secs;
        let mut s = shared.lock_scan();
        s.dwells += 1;
        s.dwells_found += found as u32;
        s.dwell_seconds += secs;
        drop(s);
        crate::applog!("scansione: sosta sulla riga {:.4} MHz: {} dopo {:.2} s", f / 1e6, if found { "presente" } else { "non vista" }, secs);
    }

    /// After the source recovered from a stall (same settings restored):
    /// the measurement in progress restarts from fresh samples.
    pub fn after_recovery(&mut self, now: u64, source: &mut Source, shared: &Shared) {
        let _ = (source, shared);
        let at = now + settle(self.rate);
        match &mut self.phase {
            Phase::Gain { .. } | Phase::Amp { .. } => self.gainp.arm(at),
            Phase::Sweep { .. } => self.chunk.arm(at),
            Phase::Checks { current: Some(CheckCurrent { stage: Stage::Other { .. } | Stage::Other2 { .. }, .. }), .. } => {
                self.checkp.arm(at);
                if let Some(b) = self.look_buf.as_mut() {
                    b.clear();
                }
            }
            Phase::Checks { current: Some(_), .. } => self.scanp.arm(at),
            Phase::Snap { buf, .. } | Phase::LookSnap { buf, .. } => buf.clear(),
            _ => {}
        }
    }

    fn dump(&mut self, r: Record) {
        if let Some(w) = self.dump.as_mut() {
            let mut b = Vec::new();
            scandump::encode_record(&r, &mut b);
            let _ = w.write_all(&b);
            if matches!(r, Record::EndPass) {
                let _ = w.flush();
            }
        }
    }

    /// Executes a step of the amplifier procedure (see `ampproc`): gains go
    /// down before a retune and up after it; after every command the queue
    /// is discarded and the data in flight plus a settling time skipped.
    #[allow(clippy::too_many_arguments)]
    fn amp_step(&mut self, tune: usize, mut proc: Box<AmpProcedure>, at: f64, next: Next, now: u64, source: &mut Source, shared: &Shared) -> Result<bool, String> {
        match next {
            Next::Measure { centre, gains, amp, fresh } => {
                let lower = gains.lna as u32 + gains.vga as u32 <= self.cur_gains.lna as u32 + self.cur_gains.vga as u32;
                let mut at = at;
                match centre {
                    Some(c) if c != at => {
                        if lower {
                            self.set_hw(source, gains, amp)?;
                            self.set_freq(source, c)?;
                        } else {
                            self.set_freq(source, c)?;
                            self.set_hw(source, gains, amp)?;
                        }
                        at = c;
                    }
                    _ => self.set_hw(source, gains, amp)?,
                }
                if fresh {
                    self.drain_source(source);
                    self.gainp.arm_after_command(now, self.rate, source.block_bytes());
                } else {
                    self.gainp.arm(now);
                }
                self.phase = Phase::Amp { tune, proc, at };
                Ok(false)
            }
            Next::Done { keep_on, text, on_gains: _ } => {
                if let Some(s) = proc.survey_to_cache.take() {
                    self.survey = Some(s);
                }
                let home = self.tunes[tune].round();
                if at != home {
                    self.set_freq(source, home)?;
                }
                self.drain_source(source);
                let g = self.state[tune].gains.unwrap_or(self.user_gains);
                self.state[tune].amp_decided = true;
                self.state[tune].amp = keep_on;
                Self::amp_text(shared, self.tunes[tune], text);
                if keep_on {
                    // Gains again with the amplifier on.
                    let ag = AutoGain::starting_at(g);
                    self.set_hw(source, ag.first(), true)?;
                    self.gainp.arm_after_command(now, self.rate, source.block_bytes());
                    self.phase = Phase::Gain { tune, ag, amp: true };
                } else {
                    self.set_hw(source, g, false)?;
                    self.chunk.arm_after_command(now, self.rate, source.block_bytes());
                    self.phase = Phase::Sweep { tune };
                    Self::activity(shared, "scan");
                }
                Ok(true)
            }
        }
    }
    fn amp_text(shared: &Shared, centre: f64, text: String) {
        let mut s = shared.lock_scan();
        s.amp_texts.push((centre, text));
        s.seq = s.seq.wrapping_add(1);
    }

    /// Gains and amplifier of the tuning whose centre is nearest to `f`.
    fn gains_for(&self, f: f64) -> (Gains, bool) {
        self.state
            .iter()
            .zip(&self.tunes)
            .filter_map(|(s, &c)| s.gains.map(|g| ((g, s.amp), (f - c).abs())))
            .min_by(|a, b| a.1.total_cmp(&b.1))
            .map(|x| x.0)
            .unwrap_or((self.user_gains, false))
    }

    fn end_sweep(&mut self, now: u64, source: &mut Source, shared: &Shared) -> Result<(), String> {
        let candidates = {
            let mut s = shared.lock_scan();
            s.sweep_seconds.push(self.pass_start.elapsed().as_secs_f64());
            let Some(sc) = s.scanner.as_mut() else { return Ok(()) };
            let t0 = Instant::now();
            sc.end_pass();
            let dt = t0.elapsed().as_secs_f64();
            if let Some(w) = self.dump.as_mut() {
                let mut b = Vec::new();
                scandump::encode_record(&Record::EndPass, &mut b);
                let _ = w.write_all(&b);
                let _ = w.flush();
            }
            // Lines already measured get their verdict again without a new
            // measurement.
            let proposed = sc.log().internal_check_candidates(&InternalCheckCriteria::default());
            let mut fresh = Vec::with_capacity(proposed.len());
            for id in proposed {
                let Some(f) = sc.log().get(id).map(|e| e.peak_hz) else { continue };
                match self.checked.iter().find(|(g, _)| (g - f).abs() <= CHECKED_SAME_HZ) {
                    Some(&(_, v)) => {
                        sc.log_mut().set_internal_check(id, v);
                    }
                    None if self.too_inconclusive(f) => {}
                    None => fresh.push(id),
                }
            }
            // Strong intermittent lines just seen in this pass (checked while
            // they are up), after the always-on ones.
            let pass = sc.passes_completed().saturating_sub(1);
            let mut intermittent = Vec::new();
            // 20 dB rather than the default 25: the airband's 124.80 MHz line
            // (internal on the board) logs at 22 dB in some runs and was then
            // never checked. Three confirmed absences protect real stations.
            let ic = IntermittentCheckCriteria { min_snr_db: INTERMITTENT_MIN_SNR_DB, ..IntermittentCheckCriteria::default() };
            for id in sc.log().intermittent_check_candidates(pass, &ic) {
                let Some(f) = sc.log().get(id).map(|e| e.peak_hz) else { continue };
                match self.checked.iter().find(|(g, _)| (g - f).abs() <= CHECKED_SAME_HZ) {
                    Some(&(_, v)) => {
                        sc.log_mut().set_internal_check(id, v);
                    }
                    None if self.too_inconclusive(f) => {}
                    None if !fresh.contains(&id) => intermittent.push(id),
                    None => {}
                }
            }
            // Lines with confirmed absences seen again in this pass: checked
            // again while up, whatever their strength now, so an internal
            // line reaches its verdict and a real one is found present.
            let mut again = Vec::new();
            let mut confirmed_cached: Vec<(u32, InternalCheck)> = Vec::new();
            for e in sc.log().entries() {
                if e.last_pass == pass
                    && e.internal_check == InternalCheck::NotChecked
                    && e.artefact().is_none()
                    && self.pending_absent.iter().any(|p| (p.0 - e.peak_hz).abs() <= CHECKED_SAME_HZ)
                    && !self.too_inconclusive(e.peak_hz)
                    && !fresh.contains(&e.id)
                    && !intermittent.contains(&e.id)
                {
                    again.push(e.id);
                }
            }
            // Every row the log's own rule calls confirmed (any width) that
            // has not been verified: on a live source it is shown confirmed
            // only once found real (a strong signal's alias sits at the same
            // RF in every scan tuning). Strongest first.
            let mut confirmed = Vec::new();
            // Rows whose checks never gave a verdict: no longer "awaiting".
            let mut abandoned: Vec<u32> = Vec::new();
            if !self.fixed {
                for e in sc.log().entries() {
                    if e.internal_check != InternalCheck::NotChecked || crate::scanfmt::group_by_log_rule(e) != crate::scanfmt::Group::Confirmed {
                        continue;
                    }
                    match self.checked.iter().find(|(g, _)| (g - e.peak_hz).abs() <= CHECKED_SAME_HZ) {
                        Some(&(_, v)) => confirmed_cached.push((e.id, v)),
                        None if self.too_inconclusive(e.peak_hz) => {
                            if !e.check_abandoned {
                                abandoned.push(e.id);
                            }
                        }
                        None => confirmed.push(e.id),
                    }
                }
            }
            for id in abandoned.drain(..) {
                sc.log_mut().set_check_abandoned(id, true);
            }
            // Strong narrow rows sighted in this pass that no rule above
            // proposes: a station in short bursts is seen by one tuning of a
            // pass and missed by the other, so the log's rule never confirms
            // it (DMR at 460.5375 MHz). They may get a dwell.
            let mut strong = Vec::new();
            if !self.fixed {
                for e in sc.log().entries() {
                    if e.last_pass != pass
                        || e.pedestal
                        || e.snr_db < scancheck::DWELL_MIN_SNR_DB
                        || e.width_hz > scancheck::DWELL_MAX_WIDTH_HZ
                        || e.internal_check != InternalCheck::NotChecked
                        || e.artefact().is_some()
                        || self.too_inconclusive(e.peak_hz)
                    {
                        continue;
                    }
                    match self.checked.iter().find(|(g, _)| (g - e.peak_hz).abs() <= CHECKED_SAME_HZ) {
                        Some(&(_, v)) => confirmed_cached.push((e.id, v)),
                        None => strong.push(e.id),
                    }
                }
            }
            for (id, v) in confirmed_cached.drain(..) {
                sc.log_mut().set_internal_check(id, v);
            }
            // Rows verified real whose content is still unrecognised, strong,
            // narrow and sighted in this pass: a recognition look (the
            // verifying look may have found the worker busy, or a burst
            // ended before its snapshot). They share the one look snapshot
            // per pass and its back-off (`snap_wait`), so a row whose content
            // cannot be recognised costs less and less.
            let mut recognise = Vec::new();
            if !self.fixed {
                for e in sc.log().entries() {
                    if e.last_pass != pass
                        || e.pedestal
                        || e.snr_db < scancheck::DWELL_MIN_SNR_DB
                        || e.width_hz > scancheck::DWELL_MAX_WIDTH_HZ
                        || e.internal_check != InternalCheck::VerifiedReal
                        || crate::scanfmt::content_recognised(e)
                        || self.snap_waiting(e.peak_hz)
                    {
                        continue;
                    }
                    recognise.push(e.id);
                }
            }
            // Rows left over by the last pass's budget first, then the
            // classes in order, strongest first within each; one check per
            // line and pass (absences count in different passes): entries
            // within `CHECKED_SAME_HZ` of a chosen one wait.
            let snr = |id: u32| sc.log().get(id).map_or(f32::MIN, |e| e.snr_db);
            let carry: Vec<u32> = std::mem::take(&mut self.carry)
                .into_iter()
                .filter(|&id| {
                    sc.log().get(id).is_some_and(|e| e.internal_check == InternalCheck::NotChecked && e.artefact().is_none() && !self.too_inconclusive(e.peak_hz))
                })
                .collect();
            let mut order: Vec<u32> = carry;
            for mut class in [again, fresh, intermittent, confirmed, strong, recognise] {
                class.sort_by(|&a, &b| snr(b).total_cmp(&snr(a)));
                order.extend(class);
            }
            let mut chosen: Vec<(u32, f64)> = Vec::new();
            for id in order {
                let Some(f) = sc.log().get(id).map(|e| e.peak_hz) else { continue };
                if chosen.iter().all(|&(c, g)| c != id && (g - f).abs() > CHECKED_SAME_HZ) {
                    chosen.push((id, f));
                }
            }
            // Popped from the back.
            let mut c: Vec<u32> = chosen.into_iter().map(|(id, _)| id).collect();
            c.reverse();
            // Dwells: strong narrow rows sighted in this pass, not waiting
            // after an unsuccessful dwell; then the waits of the rows
            // sighted in this pass go down by one.
            let waiting = |f: f64, w: &[(f64, u32, u32)]| w.iter().any(|d| d.2 > 0 && (d.0 - f).abs() <= CHECKED_SAME_HZ);
            self.dwell_ids = c
                .iter()
                .copied()
                .filter(|&id| {
                    sc.log().get(id).is_some_and(|e| {
                        e.last_pass == pass
                            && e.snr_db >= scancheck::DWELL_MIN_SNR_DB
                            && e.width_hz <= scancheck::DWELL_MAX_WIDTH_HZ
                            && matches!(e.internal_check, InternalCheck::NotChecked | InternalCheck::VerifiedReal)
                            && !waiting(e.peak_hz, &self.dwell_wait)
                    })
                })
                .collect();
            // Strongest first: the dwell goes to the strongest eligible row
            // whose check is still to come and that needs it.
            self.dwell_ids.sort_by(|&a, &b| snr(b).total_cmp(&snr(a)));
            self.dwell_used = None;
            for d in &mut self.dwell_wait {
                if d.2 > 0 && sc.log().entries().iter().any(|e| e.last_pass == pass && (e.peak_hz - d.0).abs() <= CHECKED_SAME_HZ) {
                    d.2 -= 1;
                }
            }
            self.snap_used = false;
            for d in &mut self.snap_wait {
                d.2 = d.2.saturating_sub(1);
            }
            s.scanner_seconds += dt;
            c
        };
        // Before the re-observations: what was just heard may still be on, and
        // the hardware is often on the right tuning already.
        match self.tlm_listening(now, source, shared)? {
            Some(listen) => {
                self.phase = Phase::Tlm { listen, checks: candidates };
                Ok(())
            }
            None => self.begin_checks(candidates, now, source, shared),
        }
    }

    /// The re-observations of this pass, or the next pass without any.
    fn begin_checks(&mut self, candidates: Vec<u32>, now: u64, source: &mut Source, shared: &Shared) -> Result<(), String> {
        // Recordings: the other tunings do not exist.
        if self.fixed || candidates.is_empty() {
            return self.next_pass(now, source, shared);
        }
        Self::activity(shared, "check of the receiver artefacts");
        self.checks_started = Instant::now();
        self.phase = Phase::Checks { queue: candidates, current: None };
        Ok(())
    }

    /// The rows sighted in `pass` that a telemetry listening may start with
    /// now (none when the budget is spent).
    fn tlm_wanted(&self, sc: &Scanner, pass: u32) -> Vec<u32> {
        if tlmscan::allowance(self.tlm_spent_s, self.stream_s).is_none() {
            return Vec::new();
        }
        let e = sc.log().entries().iter();
        e.filter(|x| tlmscan::eligible(x, pass) && self.tlm_lines.ready(x.peak_hz, CHECKED_SAME_HZ, pass, self.stream_s)).map(|x| x.id).collect()
    }

    /// This pass's telemetry listening, if a hinted row was just sighted and
    /// the budget allows: the hardware is on the scan tuning of its rows.
    fn tlm_listening(&mut self, now: u64, source: &mut Source, shared: &Shared) -> Result<Option<Box<TlmListen>>, String> {
        let chosen = {
            let s = shared.lock_scan();
            let Some(sc) = s.scanner.as_ref() else { return Ok(None) };
            let pass = sc.passes_completed().saturating_sub(1);
            let e = sc.log().entries();
            let wanted = self.tlm_wanted(sc, pass);
            for x in e.iter().filter(|x| tlmscan::eligible(x, pass)) {
                self.tlm_lines.sighted(x.peak_hz, CHECKED_SAME_HZ, pass, self.pass_start_s);
            }
            // The tuning the hardware is on, if it covers the row: no retune.
            let on = self.tunes.iter().position(|t| t.round() == self.centre_hz).filter(|_| self.rate == self.req.rate);
            tlmscan::choose(e, pass, &wanted, |f| on.filter(|&i| covers(sc.config(), self.tunes[i], f)).or_else(|| self.tune_over(f, sc.config())))
        };
        let (Some((tune, rows)), Some(secs)) = (chosen, tlmscan::allowance(self.tlm_spent_s, self.stream_s)) else { return Ok(None) };
        let centre = self.tunes[tune].round();
        let here = self.centre_hz == centre && self.rate == self.req.rate;
        let from = if here {
            now
        } else {
            self.go_to_scan_tuning(tune, source)?;
            now + super::probe::IN_FLIGHT_BLOCKS * (source.block_bytes() as u64 / 2) + (super::probe::COMMAND_SETTLE_S * self.rate as f64) as u64
        };
        Ok(Some(Box::new(TlmListen::new(rows, centre, self.rate, from, secs, here))))
    }

    /// The rows a finished telemetry listening read are named; the others
    /// that asked for it wait.
    fn end_tlm(&mut self, l: &TlmListen, shared: &Shared) {
        self.tlm_spent_s += l.seconds();
        let mut newly = Vec::new();
        let mut s = shared.lock_scan();
        s.tlm_listens += 1;
        s.tlm_listen_s += l.seconds();
        if let Some(sc) = s.scanner.as_mut() {
            for (p, heard) in l.results() {
                let line = sc.log().get(p.id).map_or(p.freq_hz, |e| e.peak_hz);
                if heard == Heard::Message {
                    let before = sc.log().get(p.id).and_then(|e| e.tally.settled());
                    sc.log_mut().note_telemetry(p.id, p.freq_hz);
                    if let Some(e) = sc.log().get(p.id) {
                        newly.extend(e.tally.settled().filter(|&st| before != Some(st)).map(|st| (p.freq_hz, st, e.tally.results())));
                    }
                } else if p.role == tlmscan::Role::Wanted {
                    self.tlm_lines.failed(line, CHECKED_SAME_HZ);
                }
            }
        }
        s.seq = s.seq.wrapping_add(1);
        drop(s);
        Self::log_settled(newly);
    }

    /// The scan tuning that covers `f` best (nearest centre, outside the DC
    /// gap and inside the usable span).
    fn covering_tune(&self, f: f64, shared: &Shared) -> Option<usize> {
        let s = shared.lock_scan();
        self.tune_over(f, s.scanner.as_ref()?.config())
    }

    fn tune_over(&self, f: f64, cfg: &ScanConfig) -> Option<usize> {
        self.tunes
            .iter()
            .enumerate()
            .filter(|&(_, &c)| covers(cfg, c, f))
            .map(|(i, &c)| (i, (f - c).abs()))
            .min_by(|a, b| a.1.total_cmp(&b.1))
            .map(|x| x.0)
    }

    /// Applies one check outcome (see `scancheck::check_step`): verdicts are
    /// cached and dumped; a first absence of an intermittent line is
    /// remembered; an inconclusive outcome leaves no trace but its count.
    fn check_result(&mut self, cur: CheckCurrent, other: scancheck::OtherLook, scan: Option<(bool, f32)>, shared: &Shared) {
        use scancheck::CheckStep;
        let mut s = shared.lock_scan();
        let pass = s.pass_seconds.len() as u32;
        // The nearest line with confirmed absences, counted once per pass.
        let pending = self
            .pending_absent
            .iter()
            .enumerate()
            .filter(|(_, p)| (p.0 - cur.f).abs() <= CHECKED_SAME_HZ)
            .min_by(|a, b| (a.1 .0 - cur.f).abs().total_cmp(&(b.1 .0 - cur.f).abs()))
            .map(|(i, _)| i);
        let absences = pending.map_or(0, |i| self.pending_absent[i].1);
        let mut step = scancheck::check_step(other, scan.map(|x| x.0), absences);
        if matches!(step, CheckStep::Absence(_) | CheckStep::Internal) && pending.is_some_and(|i| self.pending_absent[i].2 == pass) {
            // Same pass as the last absence (not proposed twice, but two log
            // entries may share the line): not a new piece of evidence.
            step = CheckStep::Absence(absences);
        }
        let verdict = match step {
            CheckStep::VerifiedReal => {
                // Real for good: its absences were a station off the air.
                self.pending_absent.retain(|p| (p.0 - cur.f).abs() > CHECKED_SAME_HZ);
                Some(InternalCheck::VerifiedReal)
            }
            CheckStep::Internal => {
                self.pending_absent.retain(|p| (p.0 - cur.f).abs() > CHECKED_SAME_HZ);
                Some(InternalCheck::Internal)
            }
            CheckStep::Absence(n) => {
                match pending {
                    Some(i) => self.pending_absent[i] = (cur.f, n, pass),
                    None => self.pending_absent.push((cur.f, n, pass)),
                }
                // It moves with the tuning: worth looking at again.
                self.inconclusive.retain(|(g, _)| (*g - cur.f).abs() > CHECKED_SAME_HZ);
                None
            }
            CheckStep::Inconclusive | CheckStep::Marginal | CheckStep::LookInScanTuning => {
                match self.inconclusive.iter_mut().find(|(g, _)| (*g - cur.f).abs() <= CHECKED_SAME_HZ) {
                    Some(x) => x.1 += 1,
                    None => self.inconclusive.push((cur.f, 1)),
                }
                None
            }
        };
        if let Some(v) = verdict {
            if let Some(sc) = s.scanner.as_mut() {
                sc.log_mut().set_internal_check(cur.id, v);
            }
            self.checked.push((cur.f, v));
        }
        crate::applog!(
            "scansione: verifica riga {:.4} MHz a {} MS/s, centro {:.3} MHz: {:?} ({:+.1} dB sul rumore{})",
            cur.f / 1e6,
            cur.rate as f64 / 1e6,
            cur.centre / 1e6,
            step,
            cur.over_other,
            scan.map(|(_, o)| format!(", sintonia di scansione {o:+.1} dB")).unwrap_or_default()
        );
        s.checks.push(CheckLog {
            pass,
            entry_id: cur.id,
            freq_hz: cur.f,
            real: other == scancheck::OtherLook::Present,
            over_floor_db: cur.over_other,
            rate: cur.rate,
            centre_hz: cur.centre,
            scan_look: scan,
            outcome: step,
        });
        s.pending_absences.clear();
        s.pending_absences.extend(self.pending_absent.iter().map(|p| (p.0, p.1)));
        s.seq = s.seq.wrapping_add(1);
        drop(s);
        if let Some(v) = verdict {
            self.dump(Record::InternalCheck { freq_hz: cur.f, real: v == InternalCheck::VerifiedReal });
        }
    }

    /// Sample rate and baseband filter (`0` = automatic), only when changed.
    fn set_rate_filter(&mut self, source: &mut Source, rate: u32, filter: u32) -> Result<(), String> {
        if rate != self.rate {
            source.set_sample_rate(rate)?;
            self.rate = rate;
            // A manual filter survives only if allowed at the new rate.
            self.filter = crate::config::sanitize_filter(self.filter, rate);
        }
        if filter != self.filter {
            source.set_baseband_filter(filter)?;
            self.filter = filter;
        }
        Ok(())
    }

    /// Noise reference of a look (see `scancheck::passband_floor`): inside
    /// the filter's passband, outside the row's window; the probe's median
    /// if that leaves nothing.
    fn look_floor(db: &[f32], rate: u32, filter: u32, off: f64, width: f64, fallback: f32) -> f32 {
        let bin = rate as f64 / db.len().max(1) as f64;
        let half = scancheck::row_half_window_hz(width, bin);
        let f = scancheck::passband_floor(db, rate as f64, scancheck::floor_half_hz(filter, rate), off - half, off + half);
        if f.is_finite() {
            f
        } else {
            fallback
        }
    }

    /// Lines whose checks were inconclusive too often are not proposed again.
    fn too_inconclusive(&self, f: f64) -> bool {
        self.inconclusive.iter().any(|(g, n)| (g - f).abs() <= CHECKED_SAME_HZ && *n >= scancheck::MAX_INCONCLUSIVE)
    }
    /// After the chunk (and snapshot) of `tune`: the next tuning, or the
    /// end of the sweep.
    fn after_tune(&mut self, tune: usize, now: u64, source: &mut Source, shared: &Shared) -> Result<(), String> {
        if tune + 1 < self.tunes.len() {
            self.enter_tune(tune + 1, now, source, shared)
        } else {
            self.end_sweep(now, source, shared)
        }
    }

    /// Applies a finished snapshot's results to the log. Returns true if
    /// there was one (the UI should repaint).
    fn collect_snapshots(&mut self, shared: &Shared) -> bool {
        let Some(d) = self.worker.poll() else { return false };
        let mut s = shared.lock_scan();
        s.worker_seconds += d.seconds;
        let mut newly: Vec<(f64, etere_dsp::ident::Settled, u32)> = Vec::new();
        let pass = s.scanner.as_ref().map_or(0, |sc| sc.passes_completed());
        for o in &d.outcomes {
            let Some(sc) = s.scanner.as_mut() else { break };
            let id_of = |sc: &Scanner| sc.log().get(o.id).map(|e| e.id).or_else(|| sc.log().entry_at(o.freq_hz).map(|e| e.id));
            let before = id_of(sc).and_then(|id| sc.log().get(id)).and_then(|e| e.tally.settled());
            sc.log_mut().add_snapshot(o.id, o.freq_hz, o.snap);
            if o.tlm_hint == etere_dsp::tlm300::Hint::Modem {
                sc.log_mut().note_tlm_hint(o.id, o.freq_hz);
                let line = id_of(sc).and_then(|id| sc.log().get(id)).map_or(o.freq_hz, |e| e.peak_hz);
                self.tlm_lines.hinted(line, CHECKED_SAME_HZ, pass, self.stream_s);
            }
            let after = id_of(sc).and_then(|id| sc.log().get(id)).map(|e| (e.tally.settled(), e.tally.results()));
            let settled = after.and_then(|a| a.0);
            if let (Some(st), Some((_, n))) = (settled, after) {
                if before != Some(st) {
                    newly.push((o.freq_hz, st, n));
                }
            }
            s.snaps.push(SnapLog { pass: d.pass, entry_id: o.id, freq_hz: o.freq_hz, centre_hz: d.centre_hz, outcome: *o, settled });
        }
        if s.snaps.len() > MAX_SNAP_LOG {
            let k = MAX_SNAP_LOG / 2;
            s.snaps.drain(..k);
            s.snaps_dropped += k;
        }
        s.seq = s.seq.wrapping_add(1);
        drop(s);
        Self::log_settled(newly);
        true
    }

    /// Decision log: rows that settled on a type (or changed it), with the
    /// snapshots taken.
    fn log_settled(newly: Vec<(f64, etere_dsp::ident::Settled, u32)>) {
        for (f, st, n) in newly {
            crate::applog!("scansione: {:.4} MHz {} ({} istantanee)", f / 1e6, crate::scanfmt::settled_text(st), n);
        }
    }

    /// Starts the listening of the next band due at the end of this pass.
    fn enter_listen(&mut self, now: u64, source: &mut Source, shared: &Shared) -> Result<(), String> {
        let band = self.listen[self.listen_next];
        self.listen_next += 1;
        let b = &LISTEN_BANDS[band];
        let pass = shared.lock_scan().scanner.as_ref().map_or(0, |sc| sc.passes_completed().saturating_sub(1));
        // Listening time drawn per pass (a fixed one would keep missing a
        // device whose period it divides).
        let mut x = now ^ ((pass as u64 + 1) << 32) ^ 0x9E37_79B9_7F4A_7C15;
        x ^= x >> 33;
        x = x.wrapping_mul(0xFF51_AFD7_ED55_8CCD);
        x ^= x >> 33;
        let secs = LISTEN_MIN_S + (LISTEN_MAX_S - LISTEN_MIN_S) * (x >> 11) as f64 / (1u64 << 53) as f64;
        let (centre_idx, centre_hz, rate) = if self.fixed {
            // Recordings: the recorded tuning as it is (one centre).
            let idx = if ISM_TWO_CENTRES.load(std::sync::atomic::Ordering::Relaxed) { (pass % 2) as u8 } else { 0 };
            (idx, *self.tunes.last().unwrap_or(&b.centres[0]), self.rate)
        } else {
            let idx = (pass % 2) as u8;
            let c = b.centres[idx as usize];
            // As the re-observations retune: rate, automatic filter, the
            // gains and the amplifier state of the nearest scan tuning (the
            // state already decided there, never the one left by the last
            // tuning of the sweep).
            self.set_rate_filter(source, b.rate, 0)?;
            let (g, amp) = self.gains_for(c);
            self.set_hw(source, g, amp)?;
            self.set_freq(source, c)?;
            self.drain_source(source);
            (idx, c, b.rate)
        };
        let mut cfg = etere_dsp::ism::IsmConfig::new(rate as f64, centre_hz);
        cfg.analyse = true;
        Self::activity(shared, "listening to small devices (169/433/868 MHz)");
        self.phase = Phase::Listen(Box::new(Listen {
            band,
            centre_idx,
            centre_hz,
            rate,
            rx: Box::new(etere_dsp::ism::IsmReceiver::new(cfg)),
            lora: super::lora::LoraListen::new(b.lo_hz, b.hi_hz, rate, centre_hz.round() as u64),
            from: now + settle(rate),
            want: (secs * rate as f64) as u64,
            got: 0,
            reports: Vec::new(),
            proc_s: 0.0,
        }));
        Ok(())
    }

    /// The frames of a finished listening go to the log's devices.
    fn end_listen(&mut self, mut l: Listen, shared: &Shared) {
        use etere_dsp::ism::proto::misc;
        use etere_dsp::ism::tuned;
        let b = &LISTEN_BANDS[l.band];
        let inside = |f: f64| f >= b.lo_hz && f <= b.hi_hz;
        let mut frames: Vec<etere_dsp::DeviceFrame> = Vec::new();
        let mut msgs: Vec<(f64, f32, &etere_dsp::ism::proto::Message)> = Vec::new();
        for r in l.reports.iter().filter(|r| r.image_of.is_none()) {
            let valid: Vec<&etere_dsp::ism::proto::Message> = r.messages.iter().filter(|m| m.protocol != misc::CARRIER && m.protocol != misc::LORA && inside(m.freq_hz)).collect();
            for m in &valid {
                let tail = tuned::is_remote(m.protocol).then(|| u8::from_str_radix(m.id.trim_start_matches('…'), 16).ok()).flatten();
                frames.push(etere_dsp::DeviceFrame { protocol: m.protocol, remote_tail: tail, freq_hz: m.freq_hz, band_hz: r.band_hz, snr_db: r.peak_db, centre: l.centre_idx, proven: false });
                msgs.push((r.band_hz, r.peak_db, m));
            }
            // Pulsed bursts (OOK / FSK) no decoder read: unrecognised
            // pulses. Carriers keep today's rules.
            let pulsed = r.analysis.as_ref().is_some_and(|a| matches!(a.class, etere_dsp::ism::analyse::ModClass::Ook | etere_dsp::ism::analyse::ModClass::Fsk));
            if pulsed && r.messages.is_empty() && r.label.is_none() && inside(r.freq_hz) {
                frames.push(etere_dsp::DeviceFrame { protocol: etere_dsp::Device::PULSES, remote_tail: None, freq_hz: r.freq_hz, band_hz: r.band_hz, snr_db: r.peak_db, centre: l.centre_idx, proven: false });
            }
        }
        frames.extend(l.lora.finish().into_iter().map(|h| etere_dsp::DeviceFrame { protocol: etere_dsp::Device::LORA, remote_tail: None, freq_hz: h.channel.hz, band_hz: h.channel.bw, snr_db: h.snr_db as f32, centre: l.centre_idx, proven: h.proven }));
        // The same frame at the same instant on two frequencies: the weaker
        // is the receiver's copy of the stronger.
        let mut copies: Vec<(f64, f64)> = Vec::new();
        for (i, a) in msgs.iter().enumerate() {
            for c in msgs.iter().skip(i + 1) {
                let (x, y) = (a.2, c.2);
                if x.protocol == y.protocol
                    && (x.time - y.time).abs() <= COPY_SAME_TIME_S
                    && (x.freq_hz - y.freq_hz).abs() > etere_dsp::scan::DEVICE_SAME_HZ
                    && x.id == y.id
                    && x.fields.iter().filter(|f| f.0 != "speed").eq(y.fields.iter().filter(|f| f.0 != "speed"))
                    && x.raw == y.raw
                {
                    let (weak, strong) = if a.1 < c.1 { (x, y) } else { (y, x) };
                    copies.push((weak.freq_hz, strong.freq_hz));
                }
            }
        }
        let n_frames = frames.iter().filter(|f| f.protocol != etere_dsp::Device::PULSES).count() as u32;
        let mut s = shared.lock_scan();
        s.listens += 1;
        s.listen_stream_s += l.got as f64 / l.rate as f64;
        s.listen_proc_s += l.proc_s;
        s.listen_frames += n_frames;
        s.listen_copies += copies.len() as u32;
        if let Some(sc) = s.scanner.as_mut() {
            let pass = sc.passes_completed().saturating_sub(1);
            sc.log_mut().note_devices(&frames, &copies, pass);
        }
        s.seq = s.seq.wrapping_add(1);
        let _ = l.centre_hz;
    }

    fn next_pass(&mut self, now: u64, source: &mut Source, shared: &Shared) -> Result<(), String> {
        // First the listening of the small devices' bands the range meets.
        if self.listen_next < self.listen.len() {
            return self.enter_listen(now, source, shared);
        }
        self.listen_next = 0;
        let done_passes = {
            let mut s = shared.lock_scan();
            s.pass_seconds.push(self.pass_start.elapsed().as_secs_f64());
            s.tune_index = 0;
            s.seq = s.seq.wrapping_add(1);
            let done = s.pass_seconds.len() as u32;
            if done.is_multiple_of(10) {
                crate::applog!("scansione in corso: {}", scan_summary(&s));
            }
            done
        };
        self.pass_start = Instant::now();
        self.pass_start_s = self.stream_s;
        if self.req.max_passes.is_some_and(|m| done_passes >= m) {
            self.stop(shared, None);
            return Ok(());
        }
        Self::activity(shared, "scan");
        self.set_rate_filter(source, self.req.rate, 0)?;
        self.enter_tune(0, now, source, shared)
    }
}
