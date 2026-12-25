//! `--selftest <seconds>`: source -> DSP -> audio ring without a window or a
//! sound card, then a report on stdout.

use std::process::ExitCode;
use std::sync::atomic::Ordering;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use etere_dsp::Mode;

use crate::audio::{AudioSink, Capture, AUDIO_RATE};
use crate::engine::{Command, Engine, EngineParams, RunState};
use crate::source::{sim, SourceKind, SourceParams};

pub struct SelftestArgs {
    pub seconds: f64,
    pub kind: SourceKind,
    pub rate: u32,
    /// Hardware / recordings: centre frequency, Hz.
    pub center_hz: Option<u64>,
    /// Hardware / recordings: listened frequency, Hz.
    pub vfo_hz: Option<u64>,
    pub mode: Option<Mode>,
    /// Baseband filter, Hz; 0 = automatic.
    pub bb_filter_hz: u32,
    /// `--amp-on` (simulator / recordings only, checked in `main`).
    pub amp: bool,
    /// `--denoise`: speech noise reduction method, off if `None`.
    pub denoise: Option<etere_dsp::DenoiseMethod>,
    /// `--digital`: digital decoding of the channel.
    pub digital: crate::engine::digital::DigitalSetting,
}

struct Snapshot {
    t: Instant,
    samples: u64,
    audio: u64,
    busy_ns: u64,
    dropped: u64,
    overruns: u64,
    digital_ns: u64,
}

fn snapshot(e: &Engine) -> Snapshot {
    let s = &e.shared.stats;
    let (samples, t) = *s.last_block.lock().unwrap_or_else(|p| p.into_inner());
    Snapshot {
        overruns: s.device_overruns.load(Ordering::Relaxed),
        t: t.unwrap_or_else(Instant::now),
        samples,
        audio: s.audio_out.load(Ordering::Relaxed),
        busy_ns: s.busy_ns.load(Ordering::Relaxed),
        dropped: s.dropped_blocks.load(Ordering::Relaxed),
        digital_ns: e.shared.digital.busy_ns.load(Ordering::Relaxed),
    }
}

/// `--cycle-test <n>`: the start / rate change / stop sequence the window
/// performs (same `Engine` calls, sound card included), `n` times.
pub fn cycle(n: u32, simulate: bool) -> ExitCode {
    let kind = if simulate { SourceKind::Simulator } else { SourceKind::HackRf };
    let rates = [10_000_000u32, 20_000_000, 8_000_000];
    let mut ok = true;
    for i in 0..n {
        let rate = rates[i as usize % 3];
        let params = EngineParams {
            kind,
            source: SourceParams { center_hz: 99_750_000, rate, lna_db: 16, vga_db: 20, amp: false, bb_filter_hz: 0 },
            offset: 250_000.0,
            mode: Mode::Wfm,
            bandwidth: 180_000.0,
            squelch: None,
            fft_size: 8192,
            fps: 30,
            volume: 0.0,
            digital: crate::engine::digital::DigitalSetting::Off,
            first: [None; crate::engine::FIRST_COMMANDS],
        };
        let t = Instant::now();
        let e = Engine::start(params, AudioSink::Device, None);
        while e.shared.state() == RunState::Starting && t.elapsed() < Duration::from_secs(10) {
            std::thread::sleep(Duration::from_millis(10));
        }
        let started = t.elapsed();
        if e.shared.state() != RunState::Running {
            println!("cycle {i}: not started: {:?}", e.shared.status().failure.map(|f| f.message()));
            ok = false;
            e.join();
            break;
        }
        std::thread::sleep(Duration::from_millis(1000));
        let s0 = e.shared.stats.samples.load(Ordering::Relaxed);
        // Rate change while running, as the side panel does.
        let new_rate = rates[(i as usize + 1) % 3];
        e.send(crate::engine::Command::Rate(new_rate));
        e.send(crate::engine::Command::Center(101_000_000));
        // Baseband filter changes while running: narrowest, then automatic.
        std::thread::sleep(Duration::from_millis(500));
        e.send(crate::engine::Command::BasebandFilter(1_750_000));
        std::thread::sleep(Duration::from_millis(500));
        e.send(crate::engine::Command::BasebandFilter(0));
        std::thread::sleep(Duration::from_millis(500));
        let rate_seen = e.shared.stats.rate_measured.get();
        let s1 = e.shared.stats.samples.load(Ordering::Relaxed);
        let st = e.shared.status();
        let t_stop = Instant::now();
        e.request_stop();
        while !e.is_finished() && t_stop.elapsed() < Duration::from_secs(10) {
            std::thread::sleep(Duration::from_millis(5));
        }
        let stopped = e.is_finished();
        let stop_time = t_stop.elapsed();
        let dropped = e.shared.stats.dropped_blocks.load(Ordering::Relaxed);
        let flowing = s1 > s0;
        println!(
            "cycle {i}: start {:.0} ms at {:.1} MS/s, change to {:.1} MS/s -> measured {:.3} MS/s, samples {}, \
             stop {} in {:.0} ms, lost blocks {dropped}{}",
            started.as_secs_f64() * 1e3,
            rate as f64 / 1e6,
            new_rate as f64 / 1e6,
            rate_seen / 1e6,
            if flowing { "ok" } else { "STOPPED" },
            if stopped { "ok" } else { "STUCK" },
            stop_time.as_secs_f64() * 1e3,
            st.failure.map(|f| format!(", ERROR: {}", f.message())).unwrap_or_default()
        );
        ok &= flowing && stopped;
        if !stopped {
            break;
        }
        e.join();
    }
    println!("RESULT: {}", if ok { "OK" } else { "FAILED" });
    if ok {
        ExitCode::SUCCESS
    } else {
        ExitCode::from(1)
    }
}

pub fn run(a: SelftestArgs) -> ExitCode {
    let kind = a.kind;
    let simulate = kind == SourceKind::Simulator;
    // Simulator: listen to the NFM test signal. Hardware: WFM at --vfo (or
    // centre + 250 kHz), a broadcast station is likely around 100 MHz.
    // Recording: NFM on the recorded VFO when there is one, else WFM.
    let center = match (a.center_hz, a.vfo_hz) {
        (Some(c), _) => c,
        (None, Some(v)) => v.saturating_sub(250_000),
        (None, None) => 100_000_000,
    };
    let recorded_vfo = crate::source::file::catalog()
        .filter(|_| kind == SourceKind::File)
        .is_some_and(|c| c.list.iter().any(|r| r.centre_hz == center && r.vfo_hz.is_some()));
    let (mode, offset, bw) = if simulate {
        (Mode::Nfm, sim::NFM_FREQ_HZ - center as f64, 12_500.0)
    } else if recorded_vfo {
        (Mode::Nfm, a.vfo_hz.map_or(250_000.0, |v| v as f64 - center as f64), 12_500.0)
    } else {
        let off = a.vfo_hz.map_or(250_000.0, |v| v as f64 - center as f64);
        (Mode::Wfm, off, 180_000.0)
    };
    let mode = a.mode.unwrap_or(mode);
    let bw = if a.mode.is_some() { mode.default_bandwidth() } else { bw };
    let params = EngineParams {
        kind,
        source: SourceParams {
            center_hz: center,
            rate: a.rate,
            lna_db: 16,
            vga_db: 20,
            amp: a.amp && !matches!(kind, SourceKind::HackRf),
            bb_filter_hz: a.bb_filter_hz,
        },
        offset,
        mode,
        bandwidth: bw,
        squelch: None,
        fft_size: 8192,
        fps: 30,
        volume: 1.0,
        digital: a.digital,
        first: [None; crate::engine::FIRST_COMMANDS],
    };
    let capture = Arc::new(Mutex::new(Capture::new()));
    let engine = Engine::start(params, AudioSink::Null(capture.clone()), None);
    engine.send(Command::Denoise(a.denoise));
    // The test tone deviates fully at 700 Hz, where the NFM de-emphasis
    // lifts it 2.7 dB over full scale into the soft limiter (real voice,
    // pre-emphasised, does not): measured without it. Click canceller on.
    engine.send(Command::FmAudio(false, true));

    println!(
        "Etere selftest: source {}, {:.3} MS/s, {} s",
        kind.label(),
        a.rate as f64 / 1e6,
        a.seconds
    );
    match a.denoise {
        Some(etere_dsp::DenoiseMethod::Spectral(s)) => println!("noise reduction:          spectral, strength {:.0} %", s * 100.0),
        Some(etere_dsp::DenoiseMethod::Neural) => println!("noise reduction:          neural"),
        None => {}
    }

    let t_start = Instant::now();
    loop {
        match engine.shared.state() {
            RunState::Running => break,
            RunState::Failed | RunState::Stopped => {
                let st = engine.shared.status();
                let msg = st.failure.map(|f| f.message()).unwrap_or_default();
                println!("ERROR: {msg}");
                engine.join();
                return ExitCode::from(2);
            }
            RunState::Starting => {
                if t_start.elapsed() > Duration::from_secs(15) {
                    println!("ERROR: the source does not start");
                    return ExitCode::from(2);
                }
                std::thread::sleep(Duration::from_millis(20));
            }
        }
    }
    println!("device:                   {}", engine.shared.status().description);

    // Warm-up: let the audio ring prime and the drift loop settle a little.
    std::thread::sleep(Duration::from_millis(700));
    let s0 = snapshot(&engine);
    std::thread::sleep(Duration::from_secs_f64(a.seconds));
    let s1 = snapshot(&engine);
    let st = engine.shared.status();
    let stats = &engine.shared.stats;
    let level = stats.level_dbfs.get();
    let underruns = engine.shared.audio.underruns.load(Ordering::Relaxed);
    let audio_dropped = stats.audio_dropped.load(Ordering::Relaxed);
    let trim = stats.trim.get();
    let profile: String;
    let (peak_hz, peak_db, bin_hz, floor_db) = {
        let slot = engine.shared.lock_spectrum();
        let mut sorted = slot.bins.clone();
        sorted.sort_by(f32::total_cmp);
        let floor = sorted.get(sorted.len() / 2).copied().unwrap_or(f32::NAN);
        let n = slot.bins.len();
        let (k, v) = slot
            .bins
            .iter()
            .enumerate()
            .fold((0, f32::MIN), |b, (i, &v)| if v > b.1 { (i, v) } else { b });
        let bin = slot.rate as f64 / n.max(1) as f64;
        // Median level by distance from the centre: shows the baseband filter.
        let bands = [(0.1e6, 0.5e6), (0.5e6, 0.9e6), (0.9e6, 1.5e6), (1.5e6, 2.5e6), (2.5e6, 4.0e6)];
        let mut prof = String::new();
        for (lo, hi) in bands {
            let mut v: Vec<f32> = slot
                .bins
                .iter()
                .enumerate()
                .filter(|(i, _)| {
                    let off = ((*i as f64) - (n / 2) as f64).abs() * bin;
                    off >= lo && off < hi && off < slot.rate as f64 * 0.48
                })
                .map(|(_, &x)| x)
                .collect();
            if v.is_empty() {
                continue;
            }
            v.sort_by(f32::total_cmp);
            prof.push_str(&format!(" {:.1}-{:.1} MHz: {:.1};", lo / 1e6, hi / 1e6, v[v.len() / 2]));
        }
        profile = prof;
        (slot.center_hz as f64 + (k as f64 - (n / 2) as f64) * bin, v, bin, floor)
    };
    let audio = capture.lock().unwrap_or_else(|p| p.into_inner()).ordered();
    let digital_dropped = engine.shared.digital.dropped.load(Ordering::Relaxed);
    engine.join();

    let dt = (s1.t - s0.t).as_secs_f64();
    let samples_s = (s1.samples - s0.samples) as f64 / dt;
    let audio_s = (s1.audio - s0.audio) as f64 / dt;
    let load = (s1.busy_ns - s0.busy_ns) as f64 / 1e9 / dt * 100.0;
    let dropped = s1.dropped - s0.dropped;
    let overruns = (s1.overruns != u64::MAX && s0.overruns != u64::MAX).then(|| s1.overruns.wrapping_sub(s0.overruns));

    println!("samples/s measured:       {samples_s:.0}");
    println!("blocks dropped:           {dropped} (since the start: {})", s1.dropped);
    match overruns {
        Some(o) => println!("device overruns:          {o} (firmware counter: {})", s1.overruns),
        None if kind == SourceKind::HackRf => println!("device overruns:          not available (firmware)"),
        None => {}
    }
    println!("noise floor (median):     {floor_db:.1} dBFS/bin");
    println!("median by distance from the centre (dBFS/bin):{profile}");
    if kind == SourceKind::HackRf {
        let f = if a.bb_filter_hz == 0 { "automatic".to_string() } else { format!("{:.2} MHz", a.bb_filter_hz as f64 / 1e6) };
        println!("baseband filter:          {f}");
    }
    println!("DSP thread load:          {load:.1} % of a core");
    let dig = (s1.digital_ns - s0.digital_ns) as f64 / 1e9 / dt * 100.0;
    println!(
        "digital decoding:         {}, thread {dig:.2} % of a core, channel blocks lost {}",
        a.digital.label(),
        digital_dropped
    );
    println!("signal level:             {level:.1} dBFS");
    println!("spectrum peak:            {:.6} MHz ({peak_db:.1} dBFS)", peak_hz / 1e6);
    println!("audio samples/s:          {audio_s:.0}");
    println!("audio: underruns {underruns}, dropped {audio_dropped}, trim {trim:.5}");

    let mut ok = st.failure.is_none() && dropped == 0 && overruns.unwrap_or(0) == 0;
    ok &= (audio_s - AUDIO_RATE as f64).abs() < 0.02 * AUDIO_RATE as f64;
    let rate_err = (samples_s / a.rate as f64 - 1.0) * 100.0;
    println!("offset from nominal rate: {rate_err:+.3} %");
    ok &= rate_err.abs() < 0.1;
    if audio.len() >= 4800 {
        let tail = &audio[audio.len() - 4800..];
        let rms = (tail.iter().map(|&v| v as f64 * v as f64).sum::<f64>() / tail.len() as f64).sqrt();
        println!("audio RMS (last 100 ms):  {rms:.4}");
    }
    if simulate {
        let expected = sim::PEAK_FREQ_HZ;
        let peak_ok = (peak_hz - expected).abs() <= 1.5 * bin_hz;
        println!("expected peak:            {:.6} MHz -> {}", expected / 1e6, if peak_ok { "ok" } else { "NO" });
        ok &= peak_ok;
        if audio.len() >= AUDIO_RATE as usize / 2 {
            let tail = &audio[audio.len() - AUDIO_RATE as usize / 2..];
            let tone = etere_dsp::synth::analyze_tone(tail, AUDIO_RATE as f64);
            let tone_ok = (tone.freq_hz - sim::NFM_TONE_HZ).abs() < 5.0 && tone.snr_db > 20.0;
            println!(
                "NFM audio tone:           {:.1} Hz, SNR {:.1} dB (expected {:.0} Hz) -> {}",
                tone.freq_hz,
                tone.snr_db,
                sim::NFM_TONE_HZ,
                if tone_ok { "ok" } else { "NO" }
            );
            ok &= tone_ok;
        } else {
            println!("NFM audio tone:           not enough audio -> NO");
            ok = false;
        }
    }
    if let Some(w) = st.warning {
        println!("warning:                  {w}");
    }
    if let Some(f) = st.failure {
        println!("ERROR: {}", f.message());
    }
    println!("RESULT: {}", if ok { "OK" } else { "FAILED" });
    if ok {
        ExitCode::SUCCESS
    } else {
        ExitCode::from(1)
    }
}
