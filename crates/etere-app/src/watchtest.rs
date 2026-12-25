//! `--watch-test <s> --watch <f MHz>:<mode>:<width kHz>[,...]`: Sorveglianza
//! without the window, through the engine's own path (the DSP thread runs
//! the watch on its display frames and moves the VFO). Simulator or
//! recordings only; never reads or writes the user's settings or favourites.

use std::process::ExitCode;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use etere_dsp::watch::Event;
use etere_dsp::Mode;

use crate::audio::{AudioSink, Capture};
use crate::config;
use crate::engine::watch::{mhz, WatchCmd, WatchTarget};
use crate::engine::{Command, Engine, EngineParams, RunState};
use crate::source::sim::watch as simw;
use crate::source::{SourceKind, SourceParams};

/// Parses `145.5:NFM:12.5,433.5:AM:8` (mode and width optional; a fourth
/// field `ignore` (or the old `ignora`) marks the channel "ignored by Watch").
pub fn parse_list(v: &str) -> Result<Vec<WatchTarget>, String> {
    let mut out = Vec::new();
    for item in v.split(',').map(str::trim).filter(|s| !s.is_empty()) {
        let mut it = item.split(':');
        let f: f64 = it.next().unwrap_or("").parse().map_err(|_| format!("--watch: invalid frequency: {item}"))?;
        let mode = match it.next() {
            Some(m) if !m.is_empty() => config::mode_from_name(&m.to_uppercase()).ok_or(format!("--watch: invalid mode: {item}"))?,
            _ => Mode::Nfm,
        };
        let bw = match it.next() {
            Some(w) if !w.is_empty() => w.parse::<f32>().map_err(|_| format!("--watch: invalid width: {item}"))? * 1000.0,
            _ => mode.default_bandwidth(),
        };
        let ignored = match it.next() {
            Some("ignore") | Some("ignora") => true,
            None | Some("") => false,
            Some(_) => return Err(format!("--watch: invalid fourth field (only «ignore»): {item}")),
        };
        out.push(WatchTarget { name: format!("{f} MHz"), freq_hz: f * 1e6, mode, bandwidth_hz: bw, ignored });
    }
    if out.is_empty() {
        return Err("--watch: no channel".into());
    }
    Ok(out)
}

/// `--listen-test --watch`: switches Sorveglianza on (default threshold
/// and hold) on `targets` (those inside the band).
pub fn start(e: &Engine, targets: &[WatchTarget]) {
    let cfg = etere_dsp::watch::Config::default();
    e.send(Command::Watch(WatchCmd::Config(cfg.open_db, cfg.hold_s as f32)));
    e.shared.watch.lock().unwrap_or_else(|p| p.into_inner()).request = targets.to_vec();
    e.send(Command::Watch(WatchCmd::On));
    let t = Instant::now();
    loop {
        let r = e.shared.watch.lock().unwrap_or_else(|p| p.into_inner());
        if r.on || r.off_reason.is_some() || t.elapsed() > Duration::from_secs(5) {
            println!(
                "watch: {} channels requested, {} in the band, threshold {:.1} dB, hold {:.1} s{}",
                targets.len(),
                r.channels.len(),
                cfg.open_db,
                cfg.hold_s,
                r.off_reason.as_ref().map_or(String::new(), |m| format!(" ({m})"))
            );
            return;
        }
        drop(r);
        std::thread::sleep(Duration::from_millis(10));
    }
}

/// Prints the watch events after the first `seen` (stream time and, for a
/// recording, the position in it: "file" s).
pub fn print_new(e: &Engine, seen: &mut usize) {
    let r = e.shared.watch.lock().unwrap_or_else(|p| p.into_inner());
    for l in r.log.iter().skip(*seen) {
        let f = |ch: usize| r.channels.get(ch).map_or("?".to_string(), |c| mhz(c.freq_hz));
        let what = match l.event {
            Event::Open { ch, level_db } => format!("opens {} level {:.1} dB", f(ch), level_db),
            Event::Close { ch, after_s } => format!("closes {} after {:.2} s", f(ch), after_s),
            Event::Jump { ch, level_db } => format!("JUMP to {} (level {:.1} dB)", f(ch), level_db),
            Event::Waiting => "waiting".to_string(),
            Event::Released { ch } => format!("steady carrier, released: {}", f(ch)),
        };
        let out = l.out_sample as f64 / crate::audio::AUDIO_RATE as f64;
        match l.t_file {
            Some(tf) => println!("  [watch {:8.3} s, file {:8.3} s, output {out:8.3} s] {what}", l.t, tf),
            None => println!("  [watch {:8.3} s, output {out:8.3} s] {what}", l.t),
        }
    }
    *seen = r.log.len();
    drop(r);
    // The reason it went off, printed once (test runs only own this copy).
    let mut r = e.shared.watch.lock().unwrap_or_else(|p| p.into_inner());
    if !r.on {
        if let Some(m) = r.off_reason.take() {
            println!("  [watch] off: {m}");
        }
    }
}

/// Per-channel counters and the per-frame cost of the watch.
pub fn summary(e: &Engine) {
    let r = e.shared.watch.lock().unwrap_or_else(|p| p.into_inner());
    println!("watch: {}", if r.on { "on" } else { "off" });
    for (c, ct) in r.channels.iter().zip(&r.counters) {
        println!("  {:>16} {:?} {:.1} kHz: transmissions {}, heard {}, seconds listened {:.1}", mhz(c.freq_hz), c.mode, c.bandwidth_hz / 1000.0, ct.opens, ct.heard, ct.heard_s);
    }
    if r.frames > 1 {
        println!(
            "  cost per frame: mean {:.1} us, maximum {:.1} us, over 50 us {} of {}",
            r.total_ns as f64 / (r.frames - 1) as f64 / 1000.0,
            r.max_ns as f64 / 1000.0,
            r.slow_frames,
            r.frames - 1
        );
    }
}

pub struct WatchTestArgs {
    pub seconds: f64,
    pub kind: SourceKind,
    pub centre_hz: Option<u64>,
    pub rate: u32,
    pub targets: Vec<WatchTarget>,
    pub sim_watch: bool,
    pub open_db: f32,
    pub hold_s: f32,
}

pub fn run(a: WatchTestArgs) -> ExitCode {
    if a.kind == SourceKind::HackRf {
        eprintln!("etere: --watch-test needs --simulate or --iq-file");
        return ExitCode::from(2);
    }
    let centre = match (a.centre_hz, a.sim_watch) {
        (Some(c), _) => c,
        (None, true) => simw::CENTRE_HZ as u64,
        (None, false) => {
            eprintln!("etere: --watch-test needs --freq <MHz> (centre)");
            return ExitCode::from(2);
        }
    };
    let capture = Arc::new(Mutex::new(Capture::new()));
    let params = EngineParams {
        kind: a.kind,
        source: SourceParams { center_hz: centre, rate: a.rate, lna_db: 16, vga_db: 20, amp: false, bb_filter_hz: 0 },
        offset: 50_000.0,
        mode: Mode::Nfm,
        bandwidth: 12_500.0,
        squelch: None,
        fft_size: 8192,
        fps: 30,
        volume: 1.0,
        digital: crate::engine::digital::DigitalSetting::Off,
        first: [None; crate::engine::FIRST_COMMANDS],
    };
    let e = Engine::start(params, AudioSink::Null(capture), None);
    let t = Instant::now();
    while e.shared.state() == RunState::Starting && t.elapsed() < Duration::from_secs(15) {
        std::thread::sleep(Duration::from_millis(20));
    }
    if e.shared.state() != RunState::Running {
        eprintln!("etere: {}", e.shared.status().failure.map(|f| f.message()).unwrap_or_else(|| "the source does not start".into()));
        e.join();
        return ExitCode::from(1);
    }
    println!(
        "test watch: centre {}, {} MS/s, FFT 8192 at 30 frames/s, threshold {:.1} dB, hold {:.1} s, {} channels requested",
        mhz(centre as f64),
        a.rate as f64 / 1e6,
        a.open_db,
        a.hold_s,
        a.targets.len()
    );
    e.send(Command::Watch(WatchCmd::Config(a.open_db, a.hold_s)));
    e.shared.watch.lock().unwrap().request = a.targets.clone();
    e.send(Command::Watch(WatchCmd::On));
    // Wait for the watch to start.
    let t = Instant::now();
    loop {
        let r = e.shared.watch.lock().unwrap();
        if r.on || r.off_reason.is_some() || t.elapsed() > Duration::from_secs(5) {
            break;
        }
        drop(r);
        std::thread::sleep(Duration::from_millis(10));
    }
    let chans = e.shared.watch.lock().unwrap().channels.clone();
    println!("channels watched (in the band): {}", chans.len());
    for c in a.targets.iter().filter(|t| !chans.iter().any(|c| c.freq_hz == t.freq_hz)) {
        println!("  out of band, excluded: {}", mhz(c.freq_hz));
    }
    let mut printed = 0;
    let mut log = Vec::new();
    let deadline = Instant::now() + Duration::from_secs_f64(a.seconds * 3.0 + 30.0);
    let (frames, total_ns, max_ns, slow) = loop {
        std::thread::sleep(Duration::from_millis(20));
        let r = e.shared.watch.lock().unwrap();
        for l in &r.log[printed..] {
            let f = |ch: usize| mhz(chans[ch].freq_hz);
            match l.event {
                Event::Open { ch, level_db } => println!("[{:8.3} s] opens {} level {:.1} dB", l.t, f(ch), level_db),
                Event::Close { ch, after_s } => println!("[{:8.3} s] closes {} after {:.2} s", l.t, f(ch), after_s),
                Event::Jump { ch, level_db } => println!("[{:8.3} s] jump to {} (level {:.1} dB)", l.t, f(ch), level_db),
                Event::Waiting => println!("[{:8.3} s] waiting", l.t),
                Event::Released { ch } => println!("[{:8.3} s] steady carrier, released: {}", l.t, f(ch)),
            }
            log.push(*l);
        }
        printed = r.log.len();
        if !r.on || r.now_t >= a.seconds || Instant::now() > deadline {
            if !r.on {
                println!("watch off: {}", r.off_reason.clone().unwrap_or_default());
            }
            break (r.frames, r.total_ns, r.max_ns, r.slow_frames);
        }
    };
    let counters = e.shared.watch.lock().unwrap().counters.clone();
    e.join();

    println!("\nsummary per channel:");
    for (k, c) in chans.iter().enumerate() {
        let mut levels: Vec<f32> = log.iter().filter_map(|l| if let Event::Open { ch, level_db } = l.event { (ch == k).then_some(level_db) } else { None }).collect();
        levels.sort_by(f32::total_cmp);
        let active: f64 = log.iter().filter_map(|l| if let Event::Close { ch, after_s } = l.event { (ch == k).then_some(after_s) } else { None }).sum();
        let ct = counters.get(k).copied().unwrap_or_default();
        if ct.opens == 0 && chans.len() > 10 {
            continue;
        }
        let jumps = log.iter().filter(|l| matches!(l.event, Event::Jump { ch, .. } if ch == k)).count();
        println!(
            "  {:>16} {:?} {:.1} kHz{}: transmissions {}, jumps {jumps}, heard {}, seconds listened {:.1}, seconds active (closed) {:.1}, median level {}",
            mhz(c.freq_hz),
            c.mode,
            c.bandwidth_hz / 1000.0,
            if c.ignored { " (ignored)" } else { "" },
            ct.opens,
            ct.heard,
            ct.heard_s,
            active.abs(),
            levels.get(levels.len() / 2).map_or("-".into(), |l| format!("{l:.1} dB"))
        );
    }
    let silent = (0..chans.len()).filter(|&k| counters.get(k).is_none_or(|c| c.opens == 0)).count();
    println!("  channels without any event: {silent} of {}", chans.len());
    if frames > 0 {
        println!(
            "cost per frame: mean {:.1} us, maximum {:.1} us (first frame, which computes the channels, excluded),              over 50 us: {} of {} frames ({} channels)",
            total_ns as f64 / frames as f64 / 1000.0,
            max_ns as f64 / 1000.0,
            slow,
            frames,
            chans.len()
        );
    }
    if a.sim_watch {
        sim_report(&chans, &log, a.hold_s as f64);
    }
    ExitCode::SUCCESS
}

/// `--sim-watch`: scheduled transmissions against what was detected.
fn sim_report(chans: &[WatchTarget], log: &[crate::engine::watch::WatchLog], hold: f64) {
    println!("\nsimulator schedule against detected:");
    let idx = |hz: f64| chans.iter().position(|c| (c.freq_hz - hz).abs() < 1.0);
    for (name, hz, sched) in [("A", simw::A_HZ, simw::A_ON), ("B", simw::B_HZ, simw::B_ON)] {
        let Some(k) = idx(hz) else { continue };
        for (i, &(s, e)) in sched.iter().enumerate() {
            // A jump belongs to this transmission if it comes before the next one.
            let next = sched.get(i + 1).map_or(f64::INFINITY, |n| n.0 - 0.2);
            let open = log.iter().find(|l| matches!(l.event, Event::Open { ch, .. } if ch == k) && l.t >= s - 0.2 && l.t < e + 0.5).map(|l| l.t);
            let jump = log.iter().find(|l| matches!(l.event, Event::Jump { ch, .. } if ch == k) && l.t >= s - 0.2 && l.t < (e + hold + 1.0).min(next)).map(|l| l.t);
            println!(
                "  {name} {} scheduled {:6.2}-{:6.2} s: opening {}, jump {}",
                mhz(hz),
                s,
                e,
                open.map_or("none".into(), |t| format!("{t:.3} s (+{:.3})", t - s)),
                jump.map_or("none".into(), |t| format!("{t:.3} s (+{:.3})", t - s))
            );
        }
    }
    let count = |hz: f64, jumps_only: bool| {
        idx(hz).map_or(0, |k| {
            log.iter()
                .filter(|l| match l.event {
                    Event::Jump { ch, .. } => ch == k,
                    Event::Open { ch, .. } | Event::Close { ch, .. } | Event::Released { ch } => !jumps_only && ch == k,
                    Event::Waiting => false,
                })
                .count()
        })
    };
    println!("  jumps to the steady carrier {}: {}", mhz(simw::C_HZ), count(simw::C_HZ, true));
    println!("  events on the empty frequency {}: {}", mhz(simw::EMPTY_HZ), count(simw::EMPTY_HZ, false));
    // Openings of A / B outside their schedule (the noise rises included).
    let mut spurious = 0;
    for (hz, sched) in [(simw::A_HZ, simw::A_ON), (simw::B_HZ, simw::B_ON)] {
        if let Some(k) = idx(hz) {
            spurious += log
                .iter()
                .filter(|l| matches!(l.event, Event::Open { ch, .. } if ch == k) && !sched.iter().any(|&(s, e)| l.t >= s - 0.2 && l.t < e + 0.5))
                .count();
        }
    }
    let other = log
        .iter()
        .filter(|l| match l.event {
            Event::Open { ch, .. } => ![simw::A_HZ, simw::B_HZ, simw::C_HZ].contains(&chans[ch].freq_hz),
            _ => false,
        })
        .count();
    println!("  unscheduled openings on A/B: {spurious}; openings on other channels (neither A, B nor C): {other}");
    let rises: Vec<String> = (0..10).map(|k| 20.0 + 40.0 * k as f64).take_while(|&s| s < 1e4).take(3).map(|s| format!("{s:.0}-{:.0} s", s + 12.0)).collect();
    println!("  noise rises of 6 dB: {} (then every 40 s)", rises.join(", "));
}
