//! Scans of DMR stations that transmit in bursts (simulator, scene
//! `source::sim::dmr`): a repeater sending 0.18 s every 1.44 s and a handset
//! pulsed 27.5 ms on / 32.5 ms off must be confirmed and never given an
//! absence; a copy (one sample rate away) of a bursting repeater, with real
//! DMR content, must never be confirmed.
//!
//! The full acceptance runs (10 scans each) are ignored by default (slow):
//! `cargo test --release -p etere-app scan_dmr_tests -- --ignored --nocapture --test-threads 1`.

use std::sync::atomic::Ordering;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use etere_dsp::ident::Ident;
use etere_dsp::scan::LogEntry;
use etere_dsp::Mode;

use crate::audio::{AudioSink, Capture};
use crate::engine::{Command, Engine, EngineParams, RunState, ScanRequest};
use crate::scancheck::CheckStep;
use crate::scanfmt::{self, Group};
use crate::source::sim::{self, dmr};
use crate::source::{SourceKind, SourceParams};

const NEAR_HZ: f64 = 5_000.0;

/// What one scan showed about a station.
#[derive(Debug, Default)]
struct Seen {
    /// First pass (1-based) during which the row was shown confirmed as DMR.
    confirmed_in: Option<usize>,
    /// Shown confirmed or present-unrecognised at any time.
    ever_present: bool,
    /// Sighted at all.
    sighted: bool,
    /// Check outcomes on the row: absences and internal verdicts.
    absences: Vec<String>,
    checks: Vec<String>,
    final_row: String,
}

struct Report {
    stations: Vec<Seen>,
    pass_seconds: Vec<f64>,
    dwells: (u32, u32, f64),
    look_snapshots: u32,
    sandwich_gaps: Vec<f32>,
}

fn near(x: &LogEntry, f: f64) -> bool {
    (x.centre_hz - f).abs() <= NEAR_HZ || (x.peak_hz - f).abs() <= NEAR_HZ
}

fn shown_present(x: &LogEntry) -> bool {
    scanfmt::group(x) == Group::Confirmed || scanfmt::present_unrecognised(x)
}

/// Scans 455-470 MHz for `passes` passes in `scene`, watching `freqs`.
fn run(scene: u8, passes: u32, freqs: &[f64]) -> Report {
    let _g = sim::WORLD_TEST_LOCK.lock().unwrap_or_else(|p| p.into_inner());
    dmr::SCENE.store(scene, Ordering::Relaxed);
    let r = std::panic::catch_unwind(|| scan(passes, freqs));
    dmr::SCENE.store(dmr::OFF, Ordering::Relaxed);
    r.unwrap_or_else(|p| std::panic::resume_unwind(p))
}

fn scan(passes: u32, freqs: &[f64]) -> Report {
    let params = EngineParams {
        kind: SourceKind::Simulator,
        source: SourceParams { center_hz: 462_000_000, rate: 8_000_000, lna_db: 16, vga_db: 20, amp: false, bb_filter_hz: 0 },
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
    let mut req = ScanRequest::new(1, 455_000_000.0, 470_000_000.0, 10.0);
    req.max_passes = Some(passes);
    e.send(Command::ScanStart(req));
    let mut seen: Vec<Seen> = freqs.iter().map(|_| Seen::default()).collect();
    let t = Instant::now();
    let report = loop {
        std::thread::sleep(Duration::from_millis(50));
        assert!(t.elapsed() < Duration::from_secs(1800), "scan did not finish");
        let s = e.shared.lock_scan();
        if s.id != 1 {
            continue;
        }
        let pass = s.pass_seconds.len() + 1;
        if let Some(sc) = s.scanner.as_ref() {
            for (k, &f) in freqs.iter().enumerate() {
                for x in sc.log().entries().iter().filter(|x| near(x, f)) {
                    seen[k].sighted = true;
                    seen[k].ever_present |= shown_present(x);
                    let dmr = x.tally.settled().is_some_and(|st| st.ident == Ident::Dmr);
                    if seen[k].confirmed_in.is_none() && scanfmt::group(x) == Group::Confirmed && dmr {
                        seen[k].confirmed_in = Some(pass);
                    }
                }
            }
        }
        if !s.running {
            for (k, &f) in freqs.iter().enumerate() {
                for c in s.checks.iter().filter(|c| (c.freq_hz - f).abs() <= NEAR_HZ) {
                    let txt = format!("p{} {:+.1} dB {:?} {:?}", c.pass + 1, c.over_floor_db, c.scan_look, c.outcome);
                    if matches!(c.outcome, CheckStep::Absence(_) | CheckStep::Internal) {
                        seen[k].absences.push(txt.clone());
                    }
                    seen[k].checks.push(txt);
                }
                if let Some(sc) = s.scanner.as_ref() {
                    seen[k].final_row = sc
                        .log()
                        .entries()
                        .iter()
                        .filter(|x| near(x, f))
                        .map(|x| format!("{:.4} MHz {:+.1} dB {} [{}] {:?}", x.centre_hz / 1e6, x.snr_db, scanfmt::state_label(x), scanfmt::type_column(x, &scanfmt::type_info(x)), x.internal_check))
                        .collect::<Vec<_>>()
                        .join("; ");
                }
            }
            break Report {
                stations: std::mem::take(&mut seen),
                pass_seconds: s.pass_seconds.clone(),
                dwells: (s.dwells, s.dwells_found, s.dwell_seconds),
                look_snapshots: s.look_snapshots,
                sandwich_gaps: s.sandwich_gaps.clone(),
            };
        }
    };
    e.join();
    report
}

fn print(run: usize, r: &Report, names: &[&str]) {
    let mean = r.pass_seconds.iter().sum::<f64>() / r.pass_seconds.len().max(1) as f64;
    eprintln!(
        "run {run}: {} passes, {mean:.2} s per pass, dwells {} (found {}, {:.1} s), look snapshots {}, absence proofs {} (gaps {:.2?} s)",
        r.pass_seconds.len(),
        r.dwells.0,
        r.dwells.1,
        r.dwells.2,
        r.look_snapshots,
        r.sandwich_gaps.len(),
        r.sandwich_gaps
    );
    for (n, s) in names.iter().zip(&r.stations) {
        eprintln!("  {n}: confirmed in pass {:?}, absences {:?}, checks {:?}; final: {}", s.confirmed_in, s.absences, s.checks, s.final_row);
    }
}

/// Real stations: the repeater confirmed (DMR) within `confirm_passes`,
/// neither station ever given an absence. Returns the violations.
fn real_runs(runs: usize, passes: u32, confirm_passes: usize) -> Vec<String> {
    let names = ["bursting repeater", "pulsing handheld"];
    let mut v = Vec::new();
    for k in 0..runs {
        let r = run(dmr::REAL, passes, &[dmr::BURST_HZ, dmr::HANDSET_HZ]);
        print(k + 1, &r, &names);
        let rep = &r.stations[0];
        if rep.confirmed_in.is_none_or(|p| p > confirm_passes) {
            v.push(format!("run {}: repeater confirmed in pass {:?} ({})", k + 1, rep.confirmed_in, rep.final_row));
        }
        for (n, s) in names.iter().zip(&r.stations) {
            if !s.absences.is_empty() {
                v.push(format!("run {}: {n} given absences {:?}", k + 1, s.absences));
            }
        }
    }
    v
}

/// The copy of a bursting repeater (real DMR content): sighted, never
/// shown confirmed nor present.
fn copy_runs(runs: usize, passes: u32) -> Vec<String> {
    let mut v = Vec::new();
    for k in 0..runs {
        let r = run(dmr::COPY, passes, &[dmr::BURST_HZ]);
        print(k + 1, &r, &["copy"]);
        let s = &r.stations[0];
        if !s.sighted {
            v.push(format!("run {}: the copy was never sighted (the scene tests nothing)", k + 1));
        }
        if s.ever_present {
            v.push(format!("run {}: copy shown present: {}", k + 1, s.final_row));
        }
    }
    v
}

#[test]
fn bursting_dmr_once() {
    let v = real_runs(1, 10, 10);
    assert!(v.is_empty(), "{}", v.join("\n"));
}

#[test]
fn dmr_copy_once() {
    let v = copy_runs(1, 10);
    assert!(v.is_empty(), "{}", v.join("\n"));
}

/// Acceptance S1 (b): confirmed within 10 passes in 10 runs of 10.
#[test]
#[ignore]
fn bursting_dmr_confirmed_ten_runs() {
    let v = real_runs(10, 10, 10);
    assert!(v.is_empty(), "{}", v.join("\n"));
}

/// Acceptance S1 point 1: 10 runs of 40 passes, never an absence.
#[test]
#[ignore]
fn bursting_stations_never_absent_ten_runs() {
    let v = real_runs(10, 40, 40);
    assert!(v.is_empty(), "{}", v.join("\n"));
}

/// Acceptance S1: the copy never confirmed, 10 runs of 10.
#[test]
#[ignore]
fn dmr_copy_never_confirmed_ten_runs() {
    let v = copy_runs(10, 10);
    assert!(v.is_empty(), "{}", v.join("\n"));
}
