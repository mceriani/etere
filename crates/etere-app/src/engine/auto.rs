//! Auto, DSP-thread side:
//! 1. gain search with `etere_dsp::AutoGain` (dither criterion: measured
//!    converter noise from the averaged spectrum floor, same analyzer);
//! 2. only if the user enabled the option: the amplifier procedure of
//!    `super::ampproc` (survey, level, safety check, interleaved trial),
//!    gains again if kept on;
//! 3. the streaming `Classifier`.
//!
//! Every step is published in `Shared::auto`. Antenna power is never touched;
//! the amplifier only in step 2, and is restored if Auto is cancelled.

use etere_dsp::{AutoGain, Classifier, ClassifierState, Gains, Measurement, Mode, Step};

use super::ampproc::{AmpProcedure, Channel, Next};
use super::probe::{Probe, ProbeResult};
use super::{AutoPhase, AutoRequest, CompareKind, GainStepLog, ListenRf, Shared};
use crate::ampdecide::LevelSample;
use crate::gainsearch::{self, Decision, Point, Search, Visit};
use crate::source::Source;

/// FFT for the gain and amplifier measurements (fixed for the whole run).
const PROBE_FFT: usize = 8192;
/// 32 frames (21 ms at 12.5 MS/s): steady enough channel and local-noise
/// readings for the amplifier trial, cheap for the gain search.
const PROBE_FRAMES: u32 = 32;
/// Survey of the strongest band (FM broadcast) before the first amplifier
/// trial of the session, at gains low enough not to clip.
const SURVEY_CENTRES: [f64; 3] = [91_000_000.0, 98_000_000.0, 105_000_000.0];
/// Amplifier line when the safety check refuses with the user's amplifier on.
pub const AMP_WARNING: &str = "Warning: strong signals, the amplifier should be off: ";

/// How the gain search ended.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum SearchEnd {
    Done,
    /// The safety check refused before switching the amplifier on again.
    Refused,
    /// Too little usable activity to finish (`SEARCH_MAX_ACTIVITY_S`).
    Bounded,
}

enum Phase {
    Gain { ag: AutoGain, current: Gains, amp: bool },
    /// The amplifier procedure (survey, level, safety check, trial).
    Amp(Box<AmpProcedure>),
    /// Comparison mode: waiting for a transmission on the VFO (channel S/R
    /// at least `ACTIVITY_SNR_DB` for `ACTIVITY_S`), since this sample.
    WaitActivity { since: Option<u64> },
    /// Comparison mode: listening to candidate `idx` of `list` until this
    /// sample; `left`: segments still to listen to.
    /// `total` segments in all (rounds over the list, order rotated each
    /// round); `measured`: the channel of this segment was read.
    Listen { list: Vec<(Gains, bool)>, idx: usize, left: usize, total: usize, until: u64, snr: Option<f32> },
    /// Auto's setting search: one reading of the converter noise at the
    /// user's setting (to place the VGA of the other points) ...
    Calib,
    /// ... then the search itself (state in `AutoRun::search`).
    Search,
    /// The classification is published: mode, centre and width are applied
    /// by the window; the gain search starts on `begin_search`.
    Hold,
    Classify(Box<Classify>),
    Finished,
}

impl SearchRun {
    fn infos(&self) -> Vec<gainsearch::PointInfo> {
        (0..self.s.points.len())
            .map(|i| gainsearch::PointInfo { clip_fraction: self.clip[i], peak_dbfs: self.peak[i], noise_lsb: self.lsb[i] })
            .collect()
    }
}

/// Auto's search for the best listening setting (see `crate::gainsearch`).
struct SearchRun {
    s: Search,
    /// 1: front end (amplifier x LNA, VGA placed); 2: VGA around the winner.
    stage: u8,
    stage1: Option<(Decision, Vec<Point>)>,
    visit: Option<Visit>,
    /// Waiting for a transmission (hardware on the reference).
    waiting: bool,
    /// The tracker's onset count and accumulated activity when the search
    /// last paused (`None`: the first wait): it resumes on a new over, or
    /// after `RESUME_SAME_OVER_S` more of activity (the probe misread a
    /// station that kept transmitting).
    paused_at: Option<(u32, f64)>,
    /// The tracker's accumulated activity when the search started (bound).
    active_at_start: f64,
    /// The reference S/N under which the station counts as gone.
    present_db: f32,
    wait_started: std::time::Instant,
    /// The safety check passed (amplifier points allowed).
    amp_ok: bool,
    amp_note: String,
    /// Channel noise beside the station per point of the stage, dBFS/bin.
    noise: Vec<Vec<f32>>,
    /// Channel S/N per point of the stage, dB.
    snrs: Vec<Vec<f32>>,
    noise_user: f32,
    lsb: Vec<f32>,
    /// Worst clipped fraction and converter peak seen at each point.
    clip: Vec<f32>,
    peak: Vec<f32>,
    muted_s: f64,
    visit_started: std::time::Instant,
    /// At the start of the visit: tracker active, seconds since the over
    /// started (from the tracker's onset when the search resumed).
    visit_act: (bool, f32),
    over_t0: Option<std::time::Instant>,
    pauses: u32,
    /// Pairs of the finished stage (added to the progress of the next).
    base: (usize, usize),
}

pub(super) struct AutoRun {
    id: u32,
    hint: Option<Mode>,
    try_amp: bool,
    phase: Phase,
    probe: Probe,
    gains_before: Gains,
    amp_before: bool,
    cur_gains: Gains,
    cur_amp: bool,
    /// Hardware centre during the run (the survey moves away from it).
    centre: u64,
    pub survey: Option<Vec<LevelSample>>,
    /// Centre the hardware is tuned to (the survey moves away).
    at_centre: f64,
    /// Width of the listened channel (for the amplifier trial).
    channel_bw: f64,
    /// Test modes `--amp-compare`, `--gain-grid`.
    compare: CompareKind,
    /// The user allowed the amplifier to be tried (the option).
    amp_allowed: bool,
    search: Option<Box<SearchRun>>,
    /// `--gain-grid --after-auto`: the grid's reference (Auto's choice).
    pub grid_ref: Option<(Gains, bool)>,
    /// Converter noise at the user's setting (Calib), LSB.
    lsb_user: f32,
    /// The gain search follows the classification (normal Auto).
    search_pending: bool,
    /// `--gain-grid`: blocks still to listen to (`None` before the first).
    grid: Option<Vec<Vec<(Gains, bool)>>>,
    scratch: Vec<f32>,
    /// When the probe was last armed (diagnostics).
    armed_at: std::time::Instant,
}

/// A steady signal (channel S/R at least `STEADY_SNR_DB`) sitting in the
/// channel this long without a streaming result gets one quick
/// classification: the streaming classifier ignores steady lines and never
/// finishes on a bare carrier.
const STEADY_SNR_DB: f32 = 10.0;
const STEADY_S: f64 = 4.0;
/// Length of that quick classification.
const QUICK_S: f64 = 0.5;
/// After a quick classification that found nothing, wait this long before
/// trying again.
const QUICK_RETRY_S: f64 = 30.0;
/// Comparison mode: a transmission is present when the channel S/R stays at
/// least this high this long; each state is then listened to this long.
const ACTIVITY_SNR_DB: f32 = 8.0;
const ACTIVITY_S: f64 = 0.3;
/// Each candidate setting is listened to this long per round, for this many
/// rounds (order rotated every round). One safety check covers one
/// comparison: about 4 x 4 x 1.5 s = 24 s.
const COMPARE_LISTEN_S: f64 = 1.5;
const COMPARE_ROUNDS: usize = 4;
/// Auto's search: a reference visit under this channel S/N means the
/// station stopped (wait for the next transmission) while the station's
/// typical S/R is unknown; otherwise the limit is that S/R minus
/// `PRESENT_BELOW_TYPICAL_DB`, within `PRESENT_MIN_DB..=SEARCH_PRESENT_SNR_DB`
/// (a station 6 dB over the noise reads ~5 dB). After a wait longer than
/// `RECHECK_AFTER_S` the amplifier safety check is made again before any
/// switch-on.
const SEARCH_PRESENT_SNR_DB: f32 = 6.0;
const PRESENT_BELOW_TYPICAL_DB: f32 = 5.0;
const PRESENT_MIN_DB: f32 = 2.0;
const RECHECK_AFTER_S: f64 = 30.0;
/// The search visits once the activity tracker has been active this long
/// (a guard after the key-up: the first reference must not straddle it).
const SEARCH_ACTIVE_S: f32 = 0.5;
/// After a "station gone" verdict the search resumes on a new over, or when
/// the tracker accumulated this much more activity (the station did not stop:
/// the probe misread it). Under 1 s, so "aspetto che trasmetta" is never
/// shown for long while the station is audible.
const RESUME_SAME_OVER_S: f64 = 0.7;
/// The search gives up (the user's gains stay) after this much activity
/// (waiting on the tracker plus the visits) or this many pauses.
const SEARCH_MAX_ACTIVITY_S: f64 = 45.0;
const SEARCH_MAX_PAUSES: u32 = 40;
/// The classifier: after this much activity without a result, a quick
/// classification during activity; if that gives nothing usable, the band's
/// mode.
const CLASSIFY_ACTIVE_S: f64 = 4.0;

/// Decision log: every paired difference per point of a search stage, the
/// reference-vs-reference steps (the null spread) and the pairs discarded.
fn log_diffs(stage: u8, s: &Search) {
    let fmt = |v: &[f32]| v.iter().map(|d| format!("{d:+.1}")).collect::<Vec<_>>().join(" ");
    let pts: Vec<String> = (1..s.points.len())
        .map(|i| {
            let p = s.points[i];
            format!("{}{}/{}: [{}]", if p.amp { "AMP " } else { "" }, p.gains.lna, p.gains.vga, fmt(s.diffs(i)))
        })
        .collect();
    crate::applog!(
        "[auto] ricerca, fase {stage}: differenze prova - riferimenti {}; riferimento - riferimento [{}], dispersione {:.2} dB, margine chiaro {:.2} dB, coppie scartate {}",
        pts.join("; "),
        fmt(s.null_diffs()),
        s.scatter_db(),
        s.clear_db(),
        s.rejected
    );
}

fn median(v: &[f32]) -> f32 {
    let mut w: Vec<f32> = v.iter().copied().filter(|x| x.is_finite()).collect();
    if w.is_empty() {
        return f32::NAN;
    }
    w.sort_by(|a, b| a.total_cmp(b));
    w[w.len() / 2]
}

/// The app's default gains (a plausible manual setting).
const DEFAULT_GAINS: Gains = Gains { lna: 16, vga: 20 };
/// `--gain-grid`: each point is listened to this long; the reference is
/// revisited after every `GRID_REF_EVERY` points; blocks of this many
/// segments, each after its own amplifier procedure.
const GRID_LISTEN_S: f64 = 1.2;
const GRID_REF_EVERY: usize = 3;
const GRID_BLOCK: usize = 24;
/// A reference visit with the channel S/N under this: the station is gone.
const GRID_PRESENT_SNR_DB: f32 = 6.0;

/// The grid amplifier x LNA (0-40 in 8 dB) x VGA (0-60 in 4 dB), in a
/// shuffled order (drift is not mistaken for a gain trend), the reference
/// `r` (amplifier off) between every few points, cut into blocks that each
/// start with the reference.
pub(super) fn grid_blocks(r: Gains, ra: bool) -> Vec<Vec<(Gains, bool)>> {
    let mut pts: Vec<(Gains, bool)> = Vec::new();
    for amp in [false, true] {
        for lna in (0..=40).step_by(8) {
            for vga in (0..=60).step_by(4) {
                pts.push((Gains { lna: lna as u8, vga: vga as u8 }, amp));
            }
        }
    }
    // Deterministic shuffle (xorshift), amplifier-off points first.
    let mut s = 0x2545_f491u32;
    let half = pts.len() / 2;
    for part in [0..half, half..pts.len()] {
        let (a, b) = (part.start, part.end);
        for i in (a + 1..b).rev() {
            s ^= s << 13;
            s ^= s >> 17;
            s ^= s << 5;
            let j = a + (s as usize) % (i - a + 1);
            pts.swap(i, j);
        }
    }
    let mut seq: Vec<(Gains, bool)> = Vec::new();
    for (i, p) in pts.into_iter().enumerate() {
        if i % GRID_REF_EVERY == 0 {
            seq.push((r, ra));
        }
        seq.push(p);
    }
    seq.push((r, ra));
    let mut blocks: Vec<Vec<(Gains, bool)>> = Vec::new();
    for c in seq.chunks(GRID_BLOCK) {
        let mut b = c.to_vec();
        if b[0] != (r, ra) {
            b.insert(0, (r, ra));
        }
        blocks.push(b);
    }
    blocks
}

/// The classification phase: the streaming classifier, and the quick one
/// for a steady signal.
struct Classify {
    cls: Classifier,
    last_progress: f32,
    waiting: Option<bool>,
    /// Sample index since which the channel S/R has been steady and high.
    steady_since: Option<u64>,
    quick: Option<Classifier>,
    /// No quick classification before this sample index.
    quick_not_before: u64,
    /// The tracker's accumulated activity when the classification started
    /// (`None` until the first block reads it).
    act_start: Option<f64>,
    /// The quick classification running was started because the station
    /// was active `CLASSIFY_ACTIVE_S` without a result: if it finds nothing
    /// usable, the band decides.
    by_activity: bool,
}

/// Classifier set up for the band at `vfo` (channel width, plausible kinds).
fn classifier_for(c: Classifier, vfo: f64) -> Classifier {
    let mut c = c;
    c.set_channel_width(crate::bandplan::channel_width_hz(vfo));
    c.set_plausible(crate::bandplan::plausible_kinds(vfo));
    c
}


impl AutoRun {
    #[allow(clippy::too_many_arguments)]
    pub fn start(
        req: AutoRequest,
        rate: u32,
        offset: f64,
        bandwidth: f32,
        centre: u64,
        total: u64,
        gains_before: Gains,
        amp_before: bool,
        survey: Option<Vec<LevelSample>>,
        compare: CompareKind,
        source: &mut Source,
        shared: &Shared,
    ) -> AutoRun {
        let mut run = AutoRun {
            id: req.id,
            hint: req.hint,
            try_amp: req.try_amp && !amp_before,
            phase: Phase::Finished,
            probe: Probe::new(PROBE_FFT, PROBE_FRAMES),
            gains_before,
            amp_before,
            cur_gains: gains_before,
            cur_amp: amp_before,
            centre,
            survey,
            at_centre: centre as f64,
            channel_bw: bandwidth as f64,
            compare,
            amp_allowed: req.try_amp,
            search: None,
            grid_ref: None,
            lsb_user: f32::NAN,
            search_pending: req.gains && compare == CompareKind::None,
            grid: None,
            scratch: Vec::new(),
            armed_at: std::time::Instant::now(),
        };
        {
            let mut r = shared.lock_auto();
            *r = super::AutoReport { id: req.id, offset_hz: offset, ..Default::default() };
            r.seq = r.seq.wrapping_add(1);
        }
        if req.gains && compare == CompareKind::None {
            // Classification first, at the user's gains: mode, centre and
            // width are applied at the first transmission; the gain search
            // follows (`begin_search`).
            run.start_classifier(rate, offset, shared);
        } else if req.gains {
            // From the minimum, not from the user's gains: AutoGain then puts
            // the gain in the LNA first (better noise figure). Seeding from a
            // high VGA (e.g. 16/20) ended at LNA 32 / VGA 24 on the board
            // instead of ~LNA 40 / VGA 8 for the same converter noise.
            let ag = AutoGain::new();
            let g = ag.first();
            if let Err(e) = run.set_hw(source, g, amp_before) {
                run.fail(shared, e);
                return run;
            }
            run.probe.arm_after_command(total, rate, source.block_bytes());
            run.phase = Phase::Gain { ag, current: g, amp: amp_before };
            run.publish(shared, |r| r.phase = AutoPhase::Gains);
        } else {
            run.start_classifier(rate, offset, shared);
        }
        run
    }

    /// Gains and amplifier the hardware is set to now.
    pub fn hw(&self) -> (Gains, bool) {
        (self.cur_gains, self.cur_amp)
    }

    pub fn finished(&self) -> bool {
        matches!(self.phase, Phase::Finished)
    }

    /// True while gains or the amplifier are being tried (audio muted).
    pub fn muting(&self) -> bool {
        match self.phase {
            Phase::Gain { .. } | Phase::Amp(_) | Phase::Calib => true,
            Phase::Search => self.search.as_ref().is_some_and(|s| !s.waiting),
            _ => false,
        }
    }

    /// True while the only thing changing is the gain setting of the search's
    /// visits (same tuning): in FM the demodulated audio does not depend on
    /// the gain, so the audio need not be muted then (see the DSP loop).
    pub fn visiting(&self) -> bool {
        matches!(self.phase, Phase::Search) && self.search.as_ref().is_some_and(|s| !s.waiting)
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

    fn publish(&self, shared: &Shared, f: impl FnOnce(&mut super::AutoReport)) {
        let mut r = shared.lock_auto();
        if r.id == self.id {
            f(&mut r);
            r.seq = r.seq.wrapping_add(1);
        }
    }

    fn fail(&mut self, shared: &Shared, msg: String) {
        crate::applog!("[auto] non riuscito: {msg}");
        self.phase = Phase::Finished;
        self.publish(shared, |r| {
            r.phase = AutoPhase::Failed;
            r.message = Some(msg);
        });
    }

    fn start_classifier(&mut self, rate: u32, offset: f64, shared: &Shared) {
        let vfo = self.centre as f64 + offset;
        self.phase = Phase::Classify(Box::new(Classify {
            cls: classifier_for(Classifier::new(rate, offset, self.hint), vfo),
            last_progress: -1.0,
            waiting: None,
            steady_since: None,
            quick: None,
            quick_not_before: 0,
            act_start: None,
            by_activity: false,
        }));
        self.publish(shared, |r| {
            r.phase = AutoPhase::Waiting;
            r.offset_hz = offset;
        });
    }

    /// Arms the probe after a command: the queue is discarded and the data
    /// still in flight plus a settling time are skipped (see
    /// `Probe::arm_after_command`). Sample-count settling alone measured
    /// stale blocks when the DSP thread lagged (the window's queue).
    fn arm_probe(&mut self, now: u64, rate: u32, source: &mut Source) {
        source.drain();
        self.probe.arm_after_command(now, rate, source.block_bytes());
        self.armed_at = std::time::Instant::now();
    }

    /// Decision log: one line per gain measurement.
    fn log_level(&self, what: &str, g: Gains, r: &ProbeResult) {
        crate::applog!(
            "[auto] {what}: LNA {} VGA {} amp {}, peak AC {:.1} dBFS, RMS AC {:.1} dBFS, clip {:.2e}, floor {:.1} dBFS, {:.0} ms after arming",
            g.lna,
            g.vga,
            self.cur_amp,
            r.reading.ac_peak_dbfs,
            r.reading.ac_rms_dbfs,
            r.reading.clip_fraction,
            r.floor_dbfs,
            self.armed_at.elapsed().as_secs_f64() * 1e3
        );
    }

    /// Executes a step of the amplifier procedure. Gains go down before a
    /// retune and up after it; every command is followed by the full
    /// settling, a repeated window by none.
    #[allow(clippy::too_many_arguments)]
    fn amp_step(&mut self, mut proc: Box<AmpProcedure>, next: Next, now: u64, rate: u32, offset: f64, source: &mut Source, shared: &Shared) -> Result<(), String> {
        match next {
            Next::Measure { centre, gains, amp, fresh } => {
                let lower = gains.lna as u32 + gains.vga as u32 <= self.cur_gains.lna as u32 + self.cur_gains.vga as u32;
                match centre {
                    Some(c) if c != self.at_centre => {
                        if lower {
                            self.set_hw(source, gains, amp)?;
                            source.set_frequency(c as u64)?;
                        } else {
                            source.set_frequency(c as u64)?;
                            self.set_hw(source, gains, amp)?;
                        }
                        self.at_centre = c;
                    }
                    _ => self.set_hw(source, gains, amp)?,
                }
                if fresh {
                    self.arm_probe(now, rate, source);
                } else {
                    self.probe.arm(now);
                }
                self.phase = Phase::Amp(proc);
            }
            Next::Done { keep_on, text, on_gains } => {
                if let Some(s) = proc.survey_to_cache.take() {
                    self.survey = Some(s);
                }
                if proc.check_only {
                    if self.at_centre != self.centre as f64 {
                        source.set_frequency(self.centre)?;
                        self.at_centre = self.centre as f64;
                    }
                    return self.after_check(keep_on, text, now, rate, source, shared);
                }
                let g = shared.lock_auto().outcome.map(|o| o.gains).unwrap_or(self.gains_before);
                // Home: retune first, gains and amplifier last.
                if self.at_centre != self.centre as f64 {
                    source.set_frequency(self.centre)?;
                    self.at_centre = self.centre as f64;
                }
                self.set_hw(source, g, keep_on)?;
                if self.compare != CompareKind::None {
                    // Comparison: interleaved rounds over the candidate
                    // settings (amplifier ones only after a passed safety
                    // check), then the amplifier off for good.
                    let passed = !text.starts_with(crate::ampdecide::REFUSAL_PREFIX);
                    let (list, rounds, seg_s) = if self.compare == CompareKind::Grid {
                        let (rg, ra) = self.grid_ref.unwrap_or((g, false));
                        let blocks = self.grid.get_or_insert_with(|| grid_blocks(rg, ra));
                        let mut b = if blocks.is_empty() { Vec::new() } else { blocks.remove(0) };
                        if !passed {
                            b.retain(|x| !x.1);
                        }
                        if b.is_empty() {
                            b.push((g, false));
                        }
                        (b, 1, GRID_LISTEN_S)
                    } else {
                        let mut list = vec![(g, false)];
                        if passed {
                            list.push((on_gains.unwrap_or(g), true));
                        }
                        list.push((DEFAULT_GAINS, false));
                        if passed {
                            list.push((DEFAULT_GAINS, true));
                        }
                        (list, COMPARE_ROUNDS, COMPARE_LISTEN_S)
                    };
                    let (lg, la) = list[0];
                    self.set_hw(source, lg, la)?;
                    self.arm_probe(now, rate, source);
                    let until = now + (seg_s * rate as f64) as u64;
                    let total = list.len() * rounds;
                    self.publish(shared, |rep| {
                        rep.amp_text = Some(text);
                        rep.listen_candidates = list.clone();
                        rep.listen_state = Some(0);
                        rep.listen_seq = rep.listen_seq.wrapping_add(1);
                    });
                    self.phase = Phase::Listen { list, idx: 0, left: total - 1, total, until, snr: None };
                    return Ok(());
                }
                self.publish(shared, |rep| {
                    rep.amp_text = Some(text);
                    rep.amp_on = Some(keep_on);
                });
                if keep_on {
                    let ag = AutoGain::starting_at(on_gains.unwrap_or(g));
                    self.set_hw(source, ag.first(), true)?;
                    self.arm_probe(now, rate, source);
                    let first = ag.first();
                    self.phase = Phase::Gain { ag, current: first, amp: true };
                    self.publish(shared, |rep| rep.phase = AutoPhase::Gains);
                } else {
                    source.drain();
                    self.start_classifier(rate, offset, shared);
                }
            }
        }
        Ok(())
    }
    /// The amplifier safety check alone (survey, level here), before the
    /// search may switch the amplifier on.
    fn start_check(&mut self, now: u64, rate: u32, offset: f64, source: &mut Source, shared: &Shared) -> Result<(), String> {
        let (mut proc, next) = AmpProcedure::start(
            self.centre as f64,
            self.cur_gains,
            self.survey.clone(),
            &SURVEY_CENTRES,
            Some(Channel { offset_hz: offset, bw_hz: self.channel_bw, rate: rate as f64 }),
            "auto",
        );
        proc.check_only = true;
        self.publish(shared, |r| r.search_progress = Some((0, 0, false)));
        self.amp_step(Box::new(proc), next, now, rate, offset, source, shared)
    }

    /// After the safety check (or without it): builds the search, or
    /// resumes it after a re-check.
    fn after_check(&mut self, passed: bool, text: String, now: u64, rate: u32, source: &mut Source, shared: &Shared) -> Result<(), String> {
        if let Some(mut sr) = self.search.take() {
            // Re-check before switching the amplifier on again after a pause.
            sr.amp_ok = passed;
            if !passed {
                sr.amp_note = if self.amp_before { format!("{AMP_WARNING}{text}") } else { text };
                crate::applog!("[auto] controllo di sicurezza non superato prima di riaccendere l'amplificatore: {}", sr.amp_note);
                return self.finish_search(sr, SearchEnd::Refused, rate, source, shared);
            }
            sr.wait_started = std::time::Instant::now();
            return self.next_visit(sr, now, rate, source, shared);
        }
        let user = Point { gains: self.gains_before, amp: self.amp_before };
        let (reference, choices, note): (Point, Vec<bool>, String) = if !self.amp_allowed {
            (user, vec![user.amp], "amplifier left as it was: the option «Auto/scan try the AMP» is off".into())
        } else if passed {
            (user, vec![false, true], text)
        } else if self.amp_before {
            // Refused with the user's amplifier on: Auto does not switch it
            // off behind the user's back; it searches with the amplifier as
            // the user set it and says it should be off.
            let note = format!("{AMP_WARNING}{text}");
            crate::applog!("[auto] controllo di sicurezza non superato con l'amplificatore acceso dall'utente: resta acceso, avviso mostrato ({note})");
            let n = note.clone();
            self.publish(shared, |r| r.amp_text = Some(n));
            (user, vec![true], note)
        } else {
            // Refused: the amplifier stays off.
            (user, vec![false], text)
        };
        let points = gainsearch::frontend_points(reference, self.lsb_user, &choices);
        let list: Vec<String> = points.iter().map(|p| format!("{}{}/{}", if p.amp { "AMP " } else { "" }, p.gains.lna, p.gains.vga)).collect();
        crate::applog!("[auto] ricerca: {} LSB al tuo {}/{}; punti {}", self.lsb_user, user.gains.lna, user.gains.vga, list.join(", "));
        let n = points.len();
        let sr = Box::new(SearchRun {
            s: Search::new(points),
            stage: 1,
            stage1: None,
            visit: None,
            waiting: true,
            paused_at: None,
            active_at_start: shared.activity().active_total_s,
            present_db: SEARCH_PRESENT_SNR_DB,
            wait_started: std::time::Instant::now(),
            amp_ok: self.amp_allowed && passed,
            amp_note: note,
            noise: vec![Vec::new(); n],
            snrs: vec![Vec::new(); n],
            noise_user: f32::NAN,
            lsb: vec![f32::NAN; n],
            clip: vec![0.0; n],
            peak: vec![f32::MIN; n],
            muted_s: 0.0,
            visit_started: std::time::Instant::now(),
            visit_act: (false, 0.0),
            over_t0: None,
            pauses: 0,
            base: (0, 0),
        });
        self.set_hw(source, reference.gains, reference.amp)?;
        source.drain();
        self.search = Some(sr);
        self.phase = Phase::Search;
        self.publish(shared, |r| {
            r.phase = AutoPhase::Gains;
            r.search_progress = Some((0, n - 1, true));
        });
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn search_step(&mut self, iq: &[i8], start: u64, now: u64, rate: u32, offset: f64, source: &mut Source, shared: &Shared) -> Result<(), String> {
        let Some(mut sr) = self.search.take() else { return Err("search without state".into()) };
        self.phase = Phase::Search;
        let act = shared.activity();
        // Bounded: the user's gains stay when the transmissions are too
        // short or too weak to finish the comparison.
        let activity_s = act.active_total_s - sr.active_at_start + sr.muted_s;
        if activity_s >= SEARCH_MAX_ACTIVITY_S || sr.pauses >= SEARCH_MAX_PAUSES {
            crate::applog!(
                "[auto] ricerca interrotta: {activity_s:.0} s di attività e {} pause senza finire ({} confronti misurati): restano i tuoi guadagni",
                sr.pauses,
                sr.s.measured
            );
            return self.finish_search(sr, SearchEnd::Bounded, rate, source, shared);
        }
        if sr.waiting {
            // The reference plays (not muted) until the station transmits:
            // the activity tracker (level and spectral witnesses) says when.
            let go = act.active_at_least(SEARCH_ACTIVE_S)
                && match sr.paused_at {
                    None => true,
                    Some((onsets, total)) => act.onsets != onsets || act.active_total_s - total >= RESUME_SAME_OVER_S,
                };
            if !go {
                self.search = Some(sr);
                return Ok(());
            }
            sr.present_db = if act.snr_active_db.is_finite() {
                (act.snr_active_db - PRESENT_BELOW_TYPICAL_DB).clamp(PRESENT_MIN_DB, SEARCH_PRESENT_SNR_DB)
            } else {
                SEARCH_PRESENT_SNR_DB
            };
            crate::applog!(
                "[auto] ricerca: trasmette (attivo da {:.1} s, S/R tipico {:.1} dB): misuro; stazione assente sotto {:.1} dB",
                act.active_for_s,
                act.snr_active_db,
                sr.present_db
            );
            sr.waiting = false;
            sr.over_t0 = std::time::Instant::now().checked_sub(std::time::Duration::from_secs_f32(act.active_for_s.max(0.0)));
            let amp_points = sr.s.points.iter().any(|p| p.amp);
            // The check made before the wait is old by now, whether the wait
            // was the first one or a pause: again before any switch-on.
            if sr.amp_ok && amp_points && sr.wait_started.elapsed().as_secs_f64() > RECHECK_AFTER_S {
                self.search = Some(sr);
                return self.start_check(now, rate, offset, source, shared);
            }
            return self.next_visit(sr, now, rate, source, shared);
        }
        let Some(r) = self.probe.feed(iq, start) else {
            self.search = Some(sr);
            return Ok(());
        };
        let lo = offset - self.channel_bw / 2.0;
        let hi = offset + self.channel_bw / 2.0;
        let c = crate::snr::channel_measure(self.probe.spectrum_db(), rate as f64, lo, hi, &mut self.scratch);
        let (snr, noise, level) = c.map_or((f32::NAN, f32::NAN, f32::NAN), |c| (c.snr_db, c.noise_dbfs, c.channel_dbfs));
        let Some(v) = sr.visit else { return self.next_visit(sr, now, rate, source, shared) };
        sr.muted_s += sr.visit_started.elapsed().as_secs_f64();
        let idx = match v {
            Visit::Reference => 0,
            Visit::Point(i) => i,
        };
        {
            let p = sr.s.points[idx];
            let a_end = shared.activity();
            crate::applog!(
                "[auto] prova {}{} LNA {} VGA {}: S/R canale {snr:.1} dB, livello canale {level:.1} dBFS, rumore vicino {noise:.1} dBFS, {:.2} LSB, saturati {:.1e}; {:.2} s dall'inizio della trasmissione ({}), {:.0} ms di prova, alla fine {}",
                if idx == 0 { "riferimento " } else { "" },
                if p.amp { "AMP" } else { "" },
                p.gains.lna,
                p.gains.vga,
                r.noise_lsb,
                r.reading.clip_fraction,
                sr.visit_act.1,
                if sr.visit_act.0 { "attiva" } else { "non attiva" },
                sr.visit_started.elapsed().as_secs_f64() * 1e3,
                if a_end.active { "attiva" } else { "non attiva" }
            );
        }
        if v == Visit::Reference && (!snr.is_finite() || snr < sr.present_db) {
            // The station stopped: wait for the next transmission on the
            // reference (audible), then go on where the search was.
            sr.s.lost();
            sr.waiting = true;
            let act = shared.activity();
            sr.paused_at = Some((act.onsets, act.active_total_s));
            sr.wait_started = std::time::Instant::now();
            sr.pauses += 1;
            let p = sr.s.points[0];
            self.set_hw(source, p.gains, p.amp)?;
            source.drain();
            let (d, t) = sr.s.progress();
            let (bd, bt) = sr.base;
            self.search = Some(sr);
            self.publish(shared, |r| r.search_progress = Some((bd + d, bt + t, true)));
            return Ok(());
        }
        sr.s.feed(v, snr);
        if noise.is_finite() {
            sr.noise[idx].push(noise);
        }
        if snr.is_finite() {
            sr.snrs[idx].push(snr);
        }
        sr.lsb[idx] = r.noise_lsb;
        sr.clip[idx] = sr.clip[idx].max(r.reading.clip_fraction);
        sr.peak[idx] = sr.peak[idx].max(r.reading.ac_peak_dbfs);
        self.next_visit(sr, now, rate, source, shared)
    }

    /// Sets the hardware for the next visit, or ends the stage.
    fn next_visit(&mut self, mut sr: Box<SearchRun>, now: u64, rate: u32, source: &mut Source, shared: &Shared) -> Result<(), String> {
        loop {
            if let Some(v) = sr.s.next() {
                let p = match v {
                    Visit::Reference => sr.s.points[0],
                    Visit::Point(i) => sr.s.points[i],
                };
                self.set_hw(source, p.gains, p.amp)?;
                self.arm_probe(now, rate, source);
                sr.visit = Some(v);
                sr.visit_started = std::time::Instant::now();
                let a = shared.activity();
                sr.visit_act = (a.active, sr.over_t0.map_or(f32::NAN, |t| t.elapsed().as_secs_f32()));
                let (d, t) = sr.s.progress();
                let (bd, bt) = sr.base;
                self.search = Some(sr);
                self.phase = Phase::Search;
                self.publish(shared, |r| r.search_progress = Some((bd + d, bt + t, false)));
                return Ok(());
            }
            log_diffs(sr.stage, &sr.s);
            if sr.stage == 1 {
                sr.base = sr.s.progress();
                let d = sr.s.decide_with(&sr.infos());
                let pts = sr.s.points.clone();
                let winner = pts[d.best];
                sr.noise_user = median(&sr.noise[0]);
                sr.stage1 = Some((d, pts));
                let v = gainsearch::vga_points(winner);
                sr.noise = vec![Vec::new(); v.len()];
                sr.snrs = vec![Vec::new(); v.len()];
                sr.lsb = vec![f32::NAN; v.len()];
                sr.clip = vec![0.0; v.len()];
                sr.peak = vec![f32::MIN; v.len()];
                sr.s = Search::new(v);
                sr.stage = 2;
                sr.visit = None;
                continue;
            }
            return self.finish_search(sr, SearchEnd::Done, rate, source, shared);
        }
    }

    /// Applies the best setting and reports it; then the classifier.
    fn finish_search(&mut self, sr: Box<SearchRun>, end: SearchEnd, rate: u32, source: &mut Source, shared: &Shared) -> Result<(), String> {
        let aborted = end != SearchEnd::Done;
        let user = Point { gains: self.gains_before, amp: self.amp_before };
        let mut station_snr = f32::NAN;
        let (final_p, text, detail, amp_text, shift) = match (&sr.stage1, aborted) {
            (Some((d1, pts1)), false) => {
                let d2 = sr.s.decide_with(&sr.infos());
                let fin = sr.s.points[d2.best];
                let over_user = d1.vs_user[d1.best] + if d2.best != 0 { d2.vs_user[d2.best] } else { 0.0 };
                let worst = d1.vs_user.iter().copied().filter(|x| x.is_finite()).fold(f32::MAX, f32::min);
                let tried = pts1.len() + sr.s.points.len() - 1;
                let name = |p: Point| format!("LNA {}, VGA {}{}", p.gains.lna, p.gains.vga, if p.amp { ", AMP on" } else { "" });
                let text = if fin == user {
                    format!("Gains: yours ({})\n{} of {tried} trials equivalent: {}", name(user), d1.equal, d1.why)
                } else {
                    format!(
                        "Gains: {}\n{:+.1} dB over yours, {:+.1} over the worst, {tried} trials;\n{} equivalent, chosen for {}",
                        name(fin),
                        over_user,
                        over_user - worst,
                        d1.equal,
                        d1.why
                    )
                };
                let mut lines: Vec<String> = pts1
                    .iter()
                    .zip(&d1.vs_user)
                    .map(|(p, v)| format!("{}: {v:+.1} dB", name(*p)))
                    .collect();
                lines.push(format!(
                    "Measurement: S/N in the channel (signal in the listening width over the noise beside it), each trial against your gains measured before and after; scatter {:.1} dB. Audio muted {:.1} s in all, {} pauses waiting for a transmission.",
                    d1.scatter_db, sr.muted_s, sr.pauses
                ));
                let detail = format!("Trials against your gains:\n{}", lines.join("\n"));
                // Amplifier: best with against best without.
                let best_of = |amp: bool| pts1.iter().zip(&d1.vs_user).filter(|(p, _)| p.amp == amp).map(|(_, v)| *v).fold(f32::NAN, f32::max);
                let amp_text = if !sr.amp_ok {
                    sr.amp_note.clone()
                } else {
                    let (on, off) = (best_of(true), best_of(false));
                    if fin.amp {
                        format!("amplifier on: {:+.1} dB of S/N over the best without [{}]", on - off, sr.amp_note)
                    } else {
                        format!("amplifier off: no improvement ({:+.1} dB with the best on) [{}]", on - off, sr.amp_note)
                    }
                };
                let shift = median(sr.noise.get(d2.best).map_or(&[][..], |v| &v[..])) - sr.noise_user;
                station_snr = median(sr.snrs.get(d2.best).map_or(&[][..], |v| &v[..]));
                (fin, text, detail, amp_text, shift)
            }
            _ => {
                // The user's setting as it was, amplifier included: Auto
                // never switches off an amplifier the user switched on
                // without saying so (the warning is in the amplifier line).
                let text = match end {
                    SearchEnd::Bounded => "Gains: yours (45 s of transmissions were not enough for a safe comparison)",
                    _ => "Gains: yours (amplifier check not passed)",
                };
                (user, text.to_string(), String::new(), sr.amp_note.clone(), f32::NAN)
            }
        };
        self.set_hw(source, final_p.gains, final_p.amp)?;
        source.drain();
        crate::applog!("[auto] ricerca finita: {} | {} | {}", text.replace('\n', " "), amp_text, detail.replace('\n', "; "));
        let lsb = sr.lsb.first().copied().unwrap_or(f32::NAN);
        let o = etere_dsp::Outcome {
            gains: final_p.gains,
            reason: etere_dsp::Reason::DitherReached,
            steps: sr.s.measured as u32,
            noise_lsb: lsb,
            quantization_loss_db: (10.0 * (1.0 + 1.0 / (12.0 * lsb * lsb)).log10()).max(0.0),
            under_dithered: lsb < 0.5,
        };
        self.publish(shared, |r| {
            r.outcome = Some(o);
            r.amp_on = Some(final_p.amp);
            r.amp_text = Some(amp_text);
            r.search_text = Some((text, detail));
            r.search_progress = None;
            r.noise_shift_db = shift.is_finite().then_some(shift);
            r.station_snr_db = station_snr.is_finite().then_some(station_snr);
        });
        let _ = rate;
        self.phase = Phase::Finished;
        self.publish(shared, |r| r.phase = AutoPhase::Done);
        Ok(())
    }

    /// After the classification (mode, centre and width applied by the
    /// window): the gain search, from the user's gains as they are now.
    pub fn begin_search(&mut self, now: u64, rate: u32, source: &mut Source, shared: &Shared) {
        if !matches!(self.phase, Phase::Hold) {
            return;
        }
        self.search_pending = false;
        self.arm_probe(now, rate, source);
        self.phase = Phase::Calib;
        self.publish(shared, |r| {
            r.phase = AutoPhase::Gains;
            r.search_progress = Some((0, 0, false));
        });
    }

    /// After the classification the window applies mode, centre and width:
    /// those changes do not stop Auto (the search measures the channel as
    /// it is then); before it, any change does.
    pub fn follows_retune(&self) -> bool {
        matches!(self.phase, Phase::Hold | Phase::Calib | Phase::Search | Phase::Amp(_)) && self.compare == CompareKind::None
    }

    /// The listening width in force (the search measures that channel).
    pub fn set_channel_bw(&mut self, bw: f32) {
        self.channel_bw = bw as f64;
    }

    /// The hardware centre moved (the window kept the VFO in view).
    pub fn set_centre(&mut self, c: u64) {
        self.centre = c;
        self.at_centre = c as f64;
    }

    /// Cancels the run: during the gain or amplifier phase the previous
    /// gains, amplifier state and centre come back.
    pub fn cancel(&mut self, source: &mut Source, shared: &Shared, why: &str) {
        if self.muting() || matches!(self.phase, Phase::Listen { .. } | Phase::WaitActivity { .. } | Phase::Search | Phase::Hold) {
            // Retune first (the survey may be elsewhere), gains last.
            let (g, a) = (self.gains_before, self.amp_before);
            let (cg, ca) = (self.cur_gains, self.cur_amp);
            let _ = source.set_frequency(self.centre);
            source.drain();
            let r = self.set_hw(source, g, a);
            crate::applog!(
                "[auto] annullato: rimessi LNA {} VGA {} AMP {} (in prova: LNA {} VGA {} AMP {}){}",
                self.cur_gains.lna,
                self.cur_gains.vga,
                if self.cur_amp { "acceso" } else { "spento" },
                cg.lna,
                cg.vga,
                if ca { "acceso" } else { "spento" },
                r.err().map(|e| format!(", errore: {e}")).unwrap_or_default()
            );
        }
        let was_running = !self.finished();
        self.phase = Phase::Finished;
        if was_running {
            crate::applog!("[auto] annullato: {why}");
            let why = why.to_string();
            self.publish(shared, |r| {
                r.phase = AutoPhase::Cancelled;
                r.message = Some(why);
            });
        }
    }

    /// Processes one block. `start` is the sample index of its first sample.
    pub fn block(&mut self, iq: &[i8], start: u64, rate: u32, offset: f64, source: &mut Source, shared: &Shared) {
        if let Err(e) = self.step(iq, start, rate, offset, source, shared) {
            self.fail(shared, e);
        }
    }

    fn step(&mut self, iq: &[i8], start: u64, rate: u32, offset: f64, source: &mut Source, shared: &Shared) -> Result<(), String> {
        let now = start + (iq.len() / 2) as u64;
        let phase = std::mem::replace(&mut self.phase, Phase::Finished);
        match phase {
            Phase::Finished => {}
            Phase::Gain { mut ag, current, amp } => {
                let Some(r) = self.probe.feed(iq, start) else {
                    self.phase = Phase::Gain { ag, current, amp };
                    return Ok(());
                };
                self.log_level("gain step", current, &r);
                let m = Measurement::new(&r.reading, r.noise_lsb);
                let next = ag.feed(m);
                let log = GainStepLog { gains: current, m, next };
                match next {
                    Step::Try(g) => {
                        self.set_hw(source, g, amp)?;
                        self.arm_probe(now, rate, source);
                        self.phase = Phase::Gain { ag, current: g, amp };
                        self.publish(shared, |r| r.steps.push(log));
                    }
                    Step::Done(o) => {
                        self.set_hw(source, o.gains, amp)?;
                        self.publish(shared, |r| {
                            r.steps.push(log);
                            r.outcome = Some(o);
                        });
                        if self.try_amp && !amp {
                            self.try_amp = false; // one trial per run
                            if self.compare != CompareKind::None {
                                self.phase = Phase::WaitActivity { since: None };
                                self.publish(shared, |r| r.phase = AutoPhase::Waiting);
                                return Ok(());
                            }
                            let (proc, next) = AmpProcedure::start(
                                self.centre as f64,
                                o.gains,
                                self.survey.clone(),
                                &SURVEY_CENTRES,
                                Some(Channel { offset_hz: offset, bw_hz: self.channel_bw, rate: rate as f64 }),
                                "auto",
                            );
                            self.amp_step(Box::new(proc), next, now, rate, offset, source, shared)?;
                        } else {
                            self.start_classifier(rate, offset, shared);
                        }
                    }
                }
            }
            Phase::WaitActivity { since } => {
                let snr = shared.stats.snr_db.get();
                let since = if snr.is_finite() && snr >= ACTIVITY_SNR_DB { Some(since.unwrap_or(start)) } else { None };
                if since.is_some_and(|s| now - s >= (ACTIVITY_S * rate as f64) as u64) {
                    let g = shared.lock_auto().outcome.map(|o| o.gains).unwrap_or(self.gains_before);
                    let (proc, next) = AmpProcedure::start(
                        self.centre as f64,
                        g,
                        self.survey.clone(),
                        &SURVEY_CENTRES,
                        Some(Channel { offset_hz: offset, bw_hz: self.channel_bw, rate: rate as f64 }),
                        "confronto",
                    );
                    self.amp_step(Box::new(proc), next, now, rate, offset, source, shared)?;
                } else {
                    self.phase = Phase::WaitActivity { since };
                }
            }
            Phase::Listen { list, idx, left, total, until, mut snr } => {
                if snr.is_none() {
                    if let Some(r) = self.probe.feed(iq, start) {
                        let lo = offset - self.channel_bw / 2.0;
                        let hi = offset + self.channel_bw / 2.0;
                        let c = crate::snr::channel_measure(self.probe.spectrum_db(), rate as f64, lo, hi, &mut self.scratch);
                        let (g, amp) = list[idx];
                        let rf = ListenRf {
                            seq: 0,
                            gains: g,
                            amp,
                            channel_dbfs: c.map_or(f32::NAN, |c| c.channel_dbfs),
                            noise_dbfs: c.map_or(f32::NAN, |c| c.noise_dbfs),
                            snr_db: c.map_or(f32::NAN, |c| c.snr_db),
                            noise_lsb: r.noise_lsb,
                            clip_fraction: r.reading.clip_fraction,
                            peak_dbfs: r.reading.ac_peak_dbfs,
                        };
                        snr = Some(rf.snr_db);
                        self.publish(shared, |rep| rep.listen_rf.push(ListenRf { seq: rep.listen_seq, ..rf }));
                    }
                }
                if now < until {
                    self.phase = Phase::Listen { list, idx, left, total, until, snr };
                    return Ok(());
                }
                // Grid: the station gone at a reference visit: the rest of the
                // block waits for the next transmission (and a fresh
                // amplifier procedure before it).
                if self.compare == CompareKind::Grid && list[idx] == list[0] && !snr.is_some_and(|x| x >= GRID_PRESENT_SNR_DB) {
                    let rest = list[idx..].to_vec();
                    if let Some(b) = self.grid.as_mut() {
                        b.insert(0, rest);
                    }
                    let (rg, _) = list[0];
                    // Back to the reference with the amplifier off while
                    // waiting (the block's procedure comes before any on).
                    self.set_hw(source, rg, false)?;
                    source.drain();
                    self.publish(shared, |rep| {
                        rep.listen_state = None;
                        rep.amp_text = None;
                        rep.phase = AutoPhase::Waiting;
                    });
                    self.phase = Phase::WaitActivity { since: None };
                    return Ok(());
                }
                let g = shared.lock_auto().outcome.map(|o| o.gains).unwrap_or(self.gains_before);
                let seg_s = if self.compare == CompareKind::Grid { GRID_LISTEN_S } else { COMPARE_LISTEN_S };
                match left {
                    1.. => {
                        // Next candidate; each round starts one later.
                        let n = list.len();
                        let done = total - left;
                        let next = (done % n + done / n) % n;
                        let (ng, na) = list[next];
                        self.set_hw(source, ng, na)?;
                        self.arm_probe(now, rate, source);
                        self.publish(shared, |rep| {
                            rep.listen_state = Some(next);
                            rep.listen_seq = rep.listen_seq.wrapping_add(1);
                        });
                        self.phase = Phase::Listen { list, idx: next, left: left - 1, total, until: now + (seg_s * rate as f64) as u64, snr: None };
                    }
                    0 if self.compare == CompareKind::Grid && self.grid.as_ref().is_some_and(|b| !b.is_empty()) => {
                        // Next block: the amplifier procedure again first
                        // (its safety check before any switch-on).
                        self.set_hw(source, g, false)?;
                        let (proc, next) = AmpProcedure::start(
                            self.centre as f64,
                            g,
                            self.survey.clone(),
                            &SURVEY_CENTRES,
                            Some(Channel { offset_hz: offset, bw_hz: self.channel_bw, rate: rate as f64 }),
                            "griglia",
                        );
                        self.publish(shared, |rep| {
                            rep.listen_state = None;
                            rep.amp_text = None;
                        });
                        self.amp_step(Box::new(proc), next, now, rate, offset, source, shared)?;
                    }
                    0 => {
                        self.set_hw(source, g, false)?;
                        source.drain();
                        self.phase = Phase::Finished;
                        self.publish(shared, |rep| {
                            rep.listen_state = None;
                            rep.compare_done = true;
                            rep.amp_on = Some(false);
                            rep.phase = AutoPhase::Cancelled;
                            rep.message = Some("comparison finished".into());
                        });
                    }
                }
            }
            Phase::Hold => self.phase = Phase::Hold,
            Phase::Calib => {
                let Some(r) = self.probe.feed(iq, start) else {
                    self.phase = Phase::Calib;
                    return Ok(());
                };
                self.lsb_user = r.noise_lsb;
                if self.amp_allowed {
                    self.start_check(now, rate, offset, source, shared)?;
                } else {
                    self.after_check(false, String::new(), now, rate, source, shared)?;
                }
            }
            Phase::Search => self.search_step(iq, start, now, rate, offset, source, shared)?,
            Phase::Amp(mut proc) => {
                let Some(r) = self.probe.feed(iq, start) else {
                    self.phase = Phase::Amp(proc);
                    return Ok(());
                };
                let next = proc.feed(&r, self.probe.spectrum_db());
                self.amp_step(proc, next, now, rate, offset, source, shared)?;
            }
            Phase::Classify(mut k) => {
                // A steady signal the streaming classifier will not finish on:
                // one quick classification of it.
                let act = shared.activity();
                let act_start = *k.act_start.get_or_insert(act.active_total_s);
                if k.quick.is_none() && !k.by_activity && act.active_total_s - act_start >= CLASSIFY_ACTIVE_S && act.active_at_least(SEARCH_ACTIVE_S) {
                    // The station has been audible for a while and the
                    // streaming classifier still has no answer: one quick
                    // classification now, while it transmits.
                    crate::applog!(
                        "[auto] {:.1} s di attività senza riconoscimento: classificazione rapida durante la trasmissione",
                        act.active_total_s - act_start
                    );
                    let vfo = self.centre as f64 + offset;
                    k.quick = Some(classifier_for(Classifier::quick(rate, offset, self.hint, QUICK_S), vfo));
                    k.by_activity = true;
                }
                if let Some(q) = k.quick.as_mut() {
                    if let ClassifierState::Done(mut c) = q.push(iq) {
                        k.quick = None;
                        let usable = c.kind != etere_dsp::SignalKind::NoSignal;
                        if !usable && k.by_activity && self.hint.is_some() {
                            // Nothing usable either: the band's mode, so
                            // centre, width, squelch and gains can proceed.
                            c.kind = etere_dsp::SignalKind::Unknown;
                            c.mode = self.hint;
                            c.decided_by_hint = true;
                            c.centre_offset_hz = None;
                            crate::applog!("[auto] classificazione rapida senza esito: modo {:?} scelto in base alla banda", self.hint);
                        } else if k.by_activity {
                            crate::applog!("[auto] classificazione rapida: {:?} ({:.2})", c.kind, c.confidence);
                        }
                        if usable || (k.by_activity && self.hint.is_some()) {
                            self.publish(shared, |r| {
                                r.phase = AutoPhase::Done;
                                if c.noise_dbfs_per_hz.is_some() {
                                    r.noise_dbfs_per_hz = c.noise_dbfs_per_hz;
                                }
                                r.result = Some(c);
                                r.progress = 1.0;
                                r.quick = true;
                            });
                            if self.search_pending {
                                self.phase = Phase::Hold;
                            }
                            return Ok(());
                        }
                        k.quick_not_before = now + (QUICK_RETRY_S * rate as f64) as u64;
                        k.steady_since = None;
                    }
                } else {
                    let snr = shared.stats.snr_db.get();
                    if snr.is_finite() && snr >= STEADY_SNR_DB {
                        let since = *k.steady_since.get_or_insert(start);
                        if now >= k.quick_not_before && now - since >= (STEADY_S * rate as f64) as u64 {
                            let vfo = self.centre as f64 + offset;
                            k.quick = Some(classifier_for(Classifier::quick(rate, offset, self.hint, QUICK_S), vfo));
                        }
                    } else {
                        k.steady_since = None;
                    }
                }
                match k.cls.push(iq) {
                    ClassifierState::Waiting { noise_dbfs_per_hz } => {
                        // Publish on entering the state and about once a second.
                        if k.waiting != Some(true) || (start / rate as u64) != (now / rate as u64) {
                            k.waiting = Some(true);
                            self.publish(shared, |r| {
                                r.phase = AutoPhase::Waiting;
                                if noise_dbfs_per_hz.is_some() {
                                    r.noise_dbfs_per_hz = noise_dbfs_per_hz;
                                }
                            });
                        }
                    }
                    ClassifierState::Collecting { progress, noise_dbfs_per_hz, .. } => {
                        if k.waiting != Some(false) || (progress - k.last_progress).abs() >= 0.02 {
                            k.waiting = Some(false);
                            k.last_progress = progress;
                            self.publish(shared, |r| {
                                r.phase = AutoPhase::Collecting;
                                r.progress = progress;
                                if noise_dbfs_per_hz.is_some() {
                                    r.noise_dbfs_per_hz = noise_dbfs_per_hz;
                                }
                            });
                        }
                    }
                    ClassifierState::Done(c) => {
                        self.publish(shared, |r| {
                            r.phase = AutoPhase::Done;
                            if c.noise_dbfs_per_hz.is_some() {
                                r.noise_dbfs_per_hz = c.noise_dbfs_per_hz;
                            }
                            r.result = Some(c);
                            r.progress = 1.0;
                        });
                        if self.search_pending {
                            self.phase = Phase::Hold;
                        }
                        return Ok(());
                    }
                }
                self.phase = Phase::Classify(k);
            }        }
        Ok(())
    }
}
