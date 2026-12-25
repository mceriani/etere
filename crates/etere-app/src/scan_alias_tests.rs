//! Acceptance test of the scan against receiver aliases (simulator only):
//! the strong FM stations at 107.0 and 107.9 MHz alias to 127.0 and
//! 127.9 MHz at 20 MS/s at the same RF in every scan tuning, so cross-tuning
//! corroboration alone would confirm them; so do the world's 99.5-100.6 MHz
//! signals (to 119.5-120.6 MHz). Only the check at another sample rate tells
//! them apart, and only if nothing far away folds onto the row there.

use std::sync::atomic::Ordering;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use etere_dsp::Mode;

use crate::audio::{AudioSink, Capture};
use crate::engine::{Command, Engine, EngineParams, RunState, ScanRequest};
use crate::scanfmt::{self, Group};
use crate::source::{sim, SourceKind, SourceParams};
use etere_dsp::scan::InternalCheck;

/// Copies of the strong FM stations.
const ALIASES_HZ: [f64; 2] = [127_000_000.0, 127_900_000.0];
/// Copies of the world's signals around 100 MHz (99.5, 99.65, 99.8, 100.0,
/// 100.6125 MHz).
const NEAR_100_ALIASES_HZ: [f64; 5] = [119_500_000.0, 119_650_000.0, 119_800_000.0, 120_000_000.0, 120_612_500.0];
const NEAR_HZ: f64 = 150_000.0;
/// Passes the scan always makes.
const PASSES: u32 = 6;
/// The scan goes on past [`PASSES`] while a row still awaits its check at
/// another sample rate (the checks have a real-time budget per pass: on a
/// loaded machine fewer fit in a pass), up to this many passes.
const MAX_PASSES: u32 = 14;

/// Strong stations modulated by a 15 kHz tone: their copies are combs of
/// narrow lines.
#[test]
fn airband_aliases_never_confirmed() {
    with_scene(15_000, false, false, || assert_ok(run_scan().0));
}

/// Confirmed only with recognised content: in the same scene with a steady
/// unmodulated carrier and a continuous speech AM station added, both are
/// found real by the re-observation; the carrier ends "presente, contenuto
/// non riconosciuto", the speech station "confermato (verificato)"; no
/// alias row ever becomes either (checked by `run_scan`).
#[test]
fn content_decides_confirmation() {
    with_scene(15_000, false, false, || {
        sim::CONTENT_SCENE.store(true, Ordering::Relaxed);
        let r = std::panic::catch_unwind(run_scan);
        sim::CONTENT_SCENE.store(false, Ordering::Relaxed);
        let (mut v, entries) = r.unwrap_or_else(|p| std::panic::resume_unwind(p));
        let near = |f: f64| entries.iter().filter(move |x| (x.centre_hz - f).abs() <= 5_000.0);
        let state = |f: f64| near(f).map(|x| format!("{} ({:?}, {})", scanfmt::state_label(x), x.internal_check, scanfmt::type_info(x).text)).collect::<Vec<_>>();
        if !near(sim::CONTENT_CARRIER_HZ).any(|x| x.internal_check == InternalCheck::VerifiedReal && scanfmt::state_label(x) == scanfmt::PRESENT_UNRECOGNISED) {
            v.push(format!("carrier: {:?}", state(sim::CONTENT_CARRIER_HZ)));
        }
        if near(sim::CONTENT_CARRIER_HZ).any(|x| scanfmt::group(x) == Group::Confirmed) {
            v.push(format!("carrier confirmed: {:?}", state(sim::CONTENT_CARRIER_HZ)));
        }
        if !near(sim::CONTENT_SPEECH_HZ).any(|x| scanfmt::state_label(x) == "confirmed (verified)") {
            v.push(format!("speech station: {:?}", state(sim::CONTENT_SPEECH_HZ)));
        }
        assert_ok(v);
    });
}

/// Strong stations modulated by a 1 kHz tone: their copies are wide humps.
/// Weak steady lines lie across the copies.
#[test]
fn airband_wide_aliases_never_confirmed() {
    with_scene(1_000, true, false, || assert_ok(run_scan().0));
}

/// The same scene with the rule before the level match: a weak narrow line
/// inside a wide copy's window made the copy "present" at another sample
/// rate (the board's 126.7076 MHz row). Shows the scene catches it; slow,
/// run on demand with `--ignored`.
#[test]
#[ignore]
fn old_presence_rule_confirms_wide_aliases() {
    with_scene(1_000, true, true, || {
        let (v, _) = run_scan();
        eprintln!("violations with the old rule: {v:?}");
        // Requirement (1) specifically: an alias row was confirmed (not
        // just left awaiting the check when the budget ran out).
        assert!(v.iter().any(|x| x.starts_with("alias rows confirmed:")), "the old rule confirmed no alias row");
    });
}

fn assert_ok(v: Vec<String>) {
    assert!(v.is_empty(), "{}", v.join("\n"));
}

/// Runs `f` with the strong stations' tone at `tone_hz`, the weak lines on
/// if `weak`, the old presence rule if `old_rule`; restores the defaults.
fn with_scene(tone_hz: u32, weak: bool, old_rule: bool, f: impl FnOnce() + std::panic::UnwindSafe) {
    let _g = sim::WORLD_TEST_LOCK.lock().unwrap_or_else(|p| p.into_inner());
    sim::STRONG_FM_TONE_HZ.store(tone_hz, Ordering::Relaxed);
    sim::WEAK_LINES.store(weak, Ordering::Relaxed);
    crate::scancheck::OLD_PRESENCE_RULE.store(old_rule, Ordering::Relaxed);
    let r = std::panic::catch_unwind(f);
    sim::STRONG_FM_TONE_HZ.store(15_000, Ordering::Relaxed);
    sim::WEAK_LINES.store(false, Ordering::Relaxed);
    crate::scancheck::OLD_PRESENCE_RULE.store(false, Ordering::Relaxed);
    if let Err(p) = r {
        std::panic::resume_unwind(p);
    }
}

/// A narrow row on one of the scene's weak lines (when they are on) is a
/// real signal, not a copy.
fn on_weak_line(x: &etere_dsp::scan::LogEntry) -> bool {
    sim::WEAK_LINES.load(Ordering::Relaxed)
        && x.width_hz <= 3_000.0
        && sim::weak_lines_hz().iter().any(|&w| (x.centre_hz - w).abs() <= 1_000.0)
}

/// Shown confirmed, or present with unrecognised content (which a copy must
/// never be either).
fn shown_present(x: &etere_dsp::scan::LogEntry) -> bool {
    scanfmt::group(x) == Group::Confirmed || scanfmt::present_unrecognised(x)
}

/// Scans 118-137 MHz in the simulator; returns the violations (empty if the
/// scan met every requirement) and the final list.
fn run_scan() -> (Vec<String>, Vec<etere_dsp::scan::LogEntry>) {
    let params = EngineParams {
        kind: SourceKind::Simulator,
        source: SourceParams { center_hz: 118_000_000, rate: 8_000_000, lna_db: 16, vga_db: 20, amp: false, bb_filter_hz: 0 },
        offset: crate::tuning::LO_SHIFT_HZ,
        mode: Mode::Nfm,
        bandwidth: 12_500.0,
        squelch: None,
        fft_size: 8192,
        fps: 30,
        volume: 1.0,
        digital: crate::engine::digital::DigitalSetting::Off,
        first: [None; crate::engine::FIRST_COMMANDS],
    };
    let e = Engine::start(params, AudioSink::Null(Arc::new(Mutex::new(Capture::new()))), None);
    let t = Instant::now();
    while e.shared.state() != RunState::Running {
        assert!(t.elapsed() < Duration::from_secs(15), "simulator did not start");
        std::thread::sleep(Duration::from_millis(20));
    }
    let mut req = ScanRequest::new(1, 118_000_000.0, 137_000_000.0, 10.0);
    req.max_passes = Some(MAX_PASSES);
    e.send(Command::ScanStart(req));
    let near_alias = |x: &etere_dsp::scan::LogEntry| ALIASES_HZ.iter().any(|&a| (x.centre_hz - a).abs() <= NEAR_HZ) && !on_weak_line(x);
    let near_100_alias = |f: f64| NEAR_100_ALIASES_HZ.iter().any(|&a| (f - a).abs() <= NEAR_HZ);
    // Every alias row ever seen confirmed, with the first pass it was.
    let mut wrong: Vec<String> = Vec::new();
    let t = Instant::now();
    let mut stop = false;
    let mut stopped = false;
    let entries = loop {
        std::thread::sleep(Duration::from_millis(50));
        assert!(t.elapsed() < Duration::from_secs(900), "scan did not finish");
        if stop && !stopped {
            e.send(Command::ScanStop);
            stopped = true;
        }
        let s = e.shared.lock_scan();
        if s.id != 1 {
            continue;
        }
        let pass = s.pass_seconds.len();
        if let Some(sc) = s.scanner.as_ref() {
            for x in sc.log().entries() {
                // First time each row is seen confirmed.
                let w = format!("{:.4} MHz", x.centre_hz / 1e6);
                if (near_alias(x) || near_100_alias(x.centre_hz)) && shown_present(x) && !wrong.iter().any(|s| s.starts_with(&w)) {
                    wrong.push(format!("{w} {} (during pass {})", scanfmt::state_label(x), pass + 1));
                }
            }
            // The planned passes are done and no row awaits its check.
            stop = pass >= PASSES as usize && !sc.log().entries().iter().any(scanfmt::awaiting_check);
        }
        if !s.running {
            let per_pass: Vec<usize> = (0..MAX_PASSES).map(|p| s.checks.iter().filter(|c| c.pass == p).count()).collect();
            eprintln!("checks per pass: {per_pass:?}, pass seconds: {:.1?}", s.pass_seconds);
            break s.scanner.as_ref().map(|sc| sc.log().entries().to_vec()).unwrap_or_default();
        }
    };
    let checks: Vec<String> = e
        .shared
        .lock_scan()
        .checks
        .iter()
        .filter(|c| ALIASES_HZ.iter().any(|&a| (c.freq_hz - a).abs() <= NEAR_HZ))
        .map(|c| format!("p{} {:.4} {:+.1} {:?} {:?}", c.pass, c.freq_hz / 1e6, c.over_floor_db, c.scan_look, c.outcome))
        .collect();
    eprintln!("checks near the copies: {checks:?}");
    {
        // Diagnostics of the content readings (the scene's speech station).
        let s = e.shared.lock_scan();
        let snaps: Vec<String> = s
            .snaps
            .iter()
            .filter(|x| (x.freq_hz - sim::CONTENT_SPEECH_HZ).abs() <= 5_000.0 || (x.freq_hz - sim::CONTENT_CARRIER_HZ).abs() <= 5_000.0)
            .map(|x| format!("p{} {:.4} {:?}", x.pass, x.freq_hz / 1e6, x.outcome.snap.ident))
            .collect();
        eprintln!(
            "snapshots {} (busy {}, budget {}), look snapshots {} (busy {}, lost {}), source blocks dropped {}; content snapshots: {snaps:?}",
            s.snapshots,
            s.snapshots_busy,
            s.snapshots_budget,
            s.look_snapshots,
            s.look_snapshots_busy,
            s.look_snapshots_lost,
            e.shared.stats.dropped_blocks.load(Ordering::Relaxed)
        );
    }
    e.join();
    let mut report = String::new();
    for x in &entries {
        report.push_str(&format!(
            "  {:.4} MHz {:.1} kHz {:+.1} dB {:?} {} [{}] {}\n",
            x.centre_hz / 1e6,
            x.width_hz / 1e3,
            x.snr_db,
            scanfmt::group(x),
            scanfmt::state_label(x),
            scanfmt::type_info(x).text,
            scanfmt::artefact_label(x).unwrap_or_default()
        ));
    }
    eprintln!("final list:\n{report}");
    let mut violations: Vec<String> = Vec::new();
    // (1) No alias row confirmed (or present with unrecognised content) at
    // any time.
    if !wrong.is_empty() {
        violations.push(format!("alias rows confirmed: {wrong:?}"));
    }
    // (2) At the end, every alias row the log's own rule confirms has been
    // re-observed and found a receiver artefact: none is left "confermato"
    // or "da verificare". Accepted besides: other receiver-artefact verdicts
    // and rows the log never confirmed (weak single sightings, noise
    // structure), which are hidden by default; they are listed.
    let internal = scanfmt::artefact_text(etere_dsp::scan::Artefact::Internal);
    let mut bad: Vec<String> = Vec::new();
    for x in entries.iter().filter(|x| near_alias(x) || near_100_alias(x.centre_hz)) {
        let row = format!("{:.4} MHz {} {}", x.centre_hz / 1e6, scanfmt::state_label(x), scanfmt::artefact_label(x).unwrap_or_default());
        let g = scanfmt::group(x);
        let ok_other = g == Group::Artefact || g == Group::Noise || (g == Group::Unconfirmed && !scanfmt::awaiting_check(x) && !scanfmt::present_unrecognised(x));
        if scanfmt::artefact_label(x).as_deref() == Some(internal.as_str()) {
            continue;
        }
        if ok_other {
            eprintln!("alias row, not by the line check: {row}");
        } else {
            bad.push(row);
        }
    }
    if !bad.is_empty() {
        violations.push(format!("alias rows confirmed or awaiting the check at the end: {bad:?}"));
    }
    // (3) The real steady airband channels (narrow and 22 kHz wide) are
    // found real by the re-observation: confirmed, or (the tone-modulated
    // AM channels, no speech in them) present with unrecognised content.
    for f in [126_000_000.0, sim::AIR_STEADY_HZ, sim::AIR_WIDE_HZ] {
        if !entries.iter().any(|x| (x.centre_hz - f).abs() <= 5_000.0 && x.internal_check == InternalCheck::VerifiedReal && shown_present(x)) {
            violations.push(format!("{:.4} MHz not confirmed", f / 1e6));
        }
    }
    if !violations.is_empty() {
        violations.push(format!("final list:\n{report}"));
    }
    (violations, entries)
}
