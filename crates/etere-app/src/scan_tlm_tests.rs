//! Scans of a telemetry station (simulator, scene `source::sim::tlm`), as a
//! live source: retunes, re-observations and listenings together. With valid
//! frames the row is named; with a wrong checksum it never is, and the
//! listenings stay within their budget.

use std::sync::atomic::Ordering;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use etere_dsp::Mode;

use crate::audio::{AudioSink, Capture};
use crate::engine::{Command, Engine, EngineParams, RunState, ScanRequest};
use crate::scanfmt;
use crate::source::sim::{self, tlm};
use crate::source::{SourceKind, SourceParams};

struct Seen {
    /// Type of the station's row at the end.
    text: String,
    hinted: bool,
    listenings: u32,
    listened_s: f64,
    elapsed_s: f64,
}

/// Scans 455-470 MHz until the row is named or `seconds` have passed.
fn scan(scene: u8, seconds: f64) -> Seen {
    let _g = sim::WORLD_TEST_LOCK.lock().unwrap_or_else(|p| p.into_inner());
    tlm::SCENE.store(scene, Ordering::Relaxed);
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
    while e.shared.state() != RunState::Running && t.elapsed() < Duration::from_secs(15) {
        std::thread::sleep(Duration::from_millis(20));
    }
    e.send(Command::ScanStart(ScanRequest::new(1, 455_000_000.0, 470_000_000.0, 10.0)));
    let t = Instant::now();
    let mut last = (false, 0);
    let seen = loop {
        std::thread::sleep(Duration::from_millis(100));
        let s = e.shared.lock_scan();
        let elapsed_s = t.elapsed().as_secs_f64();
        let row = s.scanner.as_ref().and_then(|sc| sc.log().entries().iter().filter(|x| (x.centre_hz - tlm::STATION_HZ).abs() <= 4_000.0).max_by(|a, b| a.snr_db.total_cmp(&b.snr_db)).copied());
        let state = (row.is_some_and(|x| x.tally.tlm_hint()), s.tlm_listens);
        if state != last {
            last = state;
            eprintln!("  {elapsed_s:.1} s, pass {} of {} tunings: hinted {}, {} listenings, {:.2} s", s.pass_seconds.len() + 1, s.tunes, state.0, state.1, s.tlm_listen_s);
        }
        if elapsed_s > seconds || row.is_some_and(|x| x.tally.telemetry()) {
            break Seen {
                text: row.map_or("no row".into(), |x| scanfmt::type_info(&x).text),
                hinted: row.is_some_and(|x| x.tally.tlm_hint()),
                listenings: s.tlm_listens,
                listened_s: s.tlm_listen_s,
                elapsed_s,
            };
        }
    };
    e.join();
    tlm::SCENE.store(tlm::OFF, Ordering::Relaxed);
    eprintln!("scene {scene}: {} (hinted {}), {} listenings, {:.1} s of {:.1} s", seen.text, seen.hinted, seen.listenings, seen.listened_s, seen.elapsed_s);
    seen
}

#[test]
fn a_telemetry_station_is_named() {
    let s = scan(tlm::GOOD, 120.0);
    assert_eq!(s.text, scanfmt::TELEMETRY);
    assert!(s.hinted && s.listenings >= 1);
}

#[test]
fn a_wrong_checksum_names_nothing_and_costs_little() {
    let s = scan(tlm::BAD, 40.0);
    assert!(s.hinted && s.listenings >= 1, "the modem was there");
    assert_ne!(s.text, scanfmt::TELEMETRY);
    assert!(s.listened_s <= 3.2 + 0.05 * s.elapsed_s, "{} s", s.listened_s);
}
