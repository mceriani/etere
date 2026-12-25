//! `--record-test <seconds> --wav-dir <folder>`: runs the normal receive
//! chain (simulator or recordings) with the recorder on, through the same
//! code path as the window's "Registra" button, then reports the file.

use std::path::PathBuf;
use std::process::ExitCode;
use std::sync::atomic::Ordering;
use std::sync::{Arc, Mutex, OnceLock};
use std::time::{Duration, Instant};

use etere_dsp::Mode;

use crate::audio::{AudioSink, Capture};
use crate::engine::{Engine, EngineParams, RunState};
use crate::source::{SourceKind, SourceParams};
use crate::testmodes::TestOpts;

static SECONDS: OnceLock<f64> = OnceLock::new();
static DIR: OnceLock<PathBuf> = OnceLock::new();

/// Command-line options of this mode; returns false if `arg` is not one.
pub fn parse_arg(arg: &str, value: &mut dyn FnMut(&str) -> Result<String, String>) -> Result<bool, String> {
    match arg {
        "--record-test" => {
            let v = value(arg)?;
            let s: f64 = v.replace(',', ".").parse().ok().filter(|s: &f64| (0.5..=36_000.0).contains(s)).ok_or(format!("--record-test: invalid duration: {v}"))?;
            let _ = SECONDS.set(s);
        }
        "--wav-dir" => {
            let _ = DIR.set(PathBuf::from(value(arg)?));
        }
        _ => return Ok(false),
    }
    Ok(true)
}

/// Runs the mode if it was asked for.
pub fn run_cli(o: &TestOpts, vfo: Option<u64>, centre: Option<u64>, mode: Option<Mode>, squelch: Option<f32>) -> Option<ExitCode> {
    let seconds = *SECONDS.get()?;
    crate::console::attach();
    Some(run(o, seconds, vfo, centre, mode, squelch))
}

fn run(o: &TestOpts, seconds: f64, vfo: Option<u64>, centre: Option<u64>, mode: Option<Mode>, squelch: Option<f32>) -> ExitCode {
    if o.kind == SourceKind::HackRf {
        println!("ERROR: --record-test is valid only with --simulate or --iq-file");
        return ExitCode::from(2);
    }
    let Some(dir) = DIR.get() else {
        println!("ERROR: --record-test needs --wav-dir <folder>");
        return ExitCode::from(2);
    };
    let vfo = vfo.unwrap_or(crate::source::sim::NFM_FREQ_HZ as u64) as f64;
    let centre = centre.map_or(vfo - crate::tuning::LO_SHIFT_HZ, |c| c as f64).max(0.0).round();
    let mode = mode.or(crate::bandplan::mode_hint(vfo)).unwrap_or(Mode::Nfm);
    println!(
        "Recording test: {:.4} MHz {}, {} s, squelch {}, folder {}",
        vfo / 1e6,
        crate::config::mode_name(mode),
        seconds,
        squelch.map_or("off".into(), |s| format!("{s:.0} dBFS")),
        dir.display()
    );
    let params = EngineParams {
        kind: o.kind,
        source: SourceParams { center_hz: centre as u64, rate: o.rate, lna_db: o.lna.unwrap_or(16), vga_db: o.vga.unwrap_or(20), amp: false, bb_filter_hz: 0 },
        offset: vfo - centre,
        mode,
        bandwidth: mode.default_bandwidth(),
        squelch,
        fft_size: 8192,
        fps: 30,
        volume: 1.0,
        digital: crate::engine::digital::DigitalSetting::Off,
        first: [None; crate::engine::FIRST_COMMANDS],
    };
    let e = Engine::start(params, AudioSink::Null(Arc::new(Mutex::new(Capture::new()))), None);
    let t = Instant::now();
    while e.shared.state() == RunState::Starting && t.elapsed() < Duration::from_secs(15) {
        std::thread::sleep(Duration::from_millis(20));
    }
    if e.shared.state() != RunState::Running {
        println!("ERROR: {}", e.shared.status().failure.map(|f| f.message()).unwrap_or("the source does not start".into()));
        e.join();
        return ExitCode::from(2);
    }
    println!("device: {}", e.shared.status().description);
    if o.denoise.is_some() {
        e.send(crate::engine::Command::Denoise(o.denoise));
    }
    // Let the chain settle (audio ring primed) before recording.
    std::thread::sleep(Duration::from_millis(500));
    let rec = match crate::recorder::start(dir, vfo, mode) {
        Ok(r) => r,
        Err(m) => {
            println!("ERROR: {m}");
            e.join();
            return ExitCode::from(2);
        }
    };
    println!("recording: {}", rec.path().display());
    let st = &e.shared.stats;
    let (a0, d0) = (st.audio_out.load(Ordering::Relaxed), st.dropped_blocks.load(Ordering::Relaxed));
    let t0 = Instant::now();
    while t0.elapsed().as_secs_f64() < seconds {
        std::thread::sleep(Duration::from_millis(50));
    }
    let fin = rec.stop();
    let st = &e.shared.stats;
    let (a1, d1) = (st.audio_out.load(Ordering::Relaxed), st.dropped_blocks.load(Ordering::Relaxed));
    println!(
        "audio produced by the chain meanwhile: {:.2} s; IQ blocks dropped by the source: {}",
        (a1 - a0) as f64 / crate::audio::AUDIO_RATE as f64,
        d1 - d0
    );
    e.join();
    if fin.kept {
        println!("file: {}", fin.path.display());
        println!("duration: {:.2} s", fin.seconds());
    } else {
        println!("file: none (squelch always closed: no audio recorded, the empty file has been removed)");
        println!("duration: 0.00 s");
    }
    println!("lost blocks: {}", fin.dropped);
    if let Some(err) = &fin.error {
        println!("ERROR: {err}");
        return ExitCode::from(1);
    }
    ExitCode::SUCCESS
}
