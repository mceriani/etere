//! Command-line test modes for Auto, the scanner, the retune settle time and
//! the listening test. They never read or write the user's settings or
//! favourites, never touch antenna power, and switch the RF amplifier on only
//! through the amplifier option, which here needs `--allow-amp`.

use std::process::ExitCode;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use etere_dsp::scan::InternalCheck;
use etere_dsp::{Mode, Spectrum, Step, Window};

use crate::audio::{AudioSink, Capture, AUDIO_RATE};
use crate::bandplan;
use crate::engine::{self, AutoPhase, AutoReport, AutoRequest, Command, Engine, EngineParams, RunState, ScanRequest};
use crate::source::{Source, SourceKind, SourceParams};
use crate::tuning::LO_SHIFT_HZ;
use crate::{autologic, listen, scanfmt};

/// Options shared by the test modes.
#[derive(Clone, Debug)]
pub struct TestOpts {
    pub kind: SourceKind,
    pub rate: u32,
    /// Fixed gains (`--lna` / `--vga`); otherwise defaults or Auto's.
    pub lna: Option<u8>,
    pub vga: Option<u8>,
    pub allow_amp: bool,
    /// `--amp-on`: start with the amplifier on (simulator / recordings only,
    /// checked in `main`).
    pub amp_on: bool,
    pub seconds: f64,
    /// Simulated stall after these seconds (exercises the recovery).
    pub force_stall: Option<f64>,
    /// `--denoise`: speech noise reduction method, off if `None`.
    pub denoise: Option<etere_dsp::DenoiseMethod>,
    /// `--auto-test --search`: after the classification, the gain search
    /// too (as the window starts it), until it ends.
    pub search: bool,
    /// `--auto-test --wav <file>`: the audio of the whole test, with the
    /// recorded sample count logged every 50 ms (to place the log lines).
    pub wav: Option<std::path::PathBuf>,
    /// `--digital`: digital decoding of the channel (default automatic).
    pub digital: crate::engine::digital::DigitalSetting,
    /// `--dmr-hint` (`--listen-test`): the DMR hint, as a click on a DMR
    /// row of the scan gives it.
    pub dmr_hint: bool,
    /// `--dab-station <sub-channel id>` (`--listen-test`): the DAB+ station
    /// chosen, as a click on its row does.
    pub dab_station: Option<u8>,
    /// `--tetra-slot <1-4>` (`--listen-test`, feature `tetra-voice`): the
    /// TETRA timeslot played (0: automatic).
    #[cfg(feature = "tetra-voice")]
    pub tetra_slot: u8,
    /// `--tetra-hint` (`--listen-test`, feature `tetra-voice`): the TETRA
    /// hint, as a click on a TETRA row of the scan gives it.
    #[cfg(feature = "tetra-voice")]
    pub tetra_hint: bool,
    /// `--squelch <dBFS|auto>` (`--listen-test`): squelch on, manual at
    /// that threshold (`Some`) or automatic (`None`).
    pub squelch: Option<Option<f32>>,
    /// `--listen-test`: mode and width instead of the band plan's, and
    /// retunes (`--retune-after <s> <MHz>`: s after the start of the test).
    pub mode: Option<Mode>,
    pub bw_hz: Option<f32>,
    pub retune_after: Vec<(f32, f64)>,
    /// `--watch` (`--listen-test`): Sorveglianza on these channels, switched
    /// on when the recording starts (default threshold and hold).
    pub watch: Vec<crate::engine::watch::WatchTarget>,
}

fn kind(simulate: bool) -> SourceKind {
    if simulate {
        SourceKind::Simulator
    } else {
        SourceKind::HackRf
    }
}

fn wait_running(e: &Engine) -> Result<(), String> {
    let t = Instant::now();
    loop {
        match e.shared.state() {
            RunState::Running => return Ok(()),
            RunState::Starting if t.elapsed() < Duration::from_secs(15) => std::thread::sleep(Duration::from_millis(20)),
            _ => {
                return Err(e.shared.status().failure.map(|f| f.message()).unwrap_or_else(|| "the source does not start".into()))
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn start_engine(o: &TestOpts, centre: u64, rate: u32, offset: f64, mode: Mode, bandwidth: f32, capture: Arc<Mutex<Capture>>) -> Result<Engine, String> {
    start_engine_with(o, centre, rate, offset, mode, bandwidth, capture, &[])
}

/// [`start_engine`] with commands applied before the first block (besides
/// the noise reduction of `o`).
#[allow(clippy::too_many_arguments)]
fn start_engine_with(o: &TestOpts, centre: u64, rate: u32, offset: f64, mode: Mode, bandwidth: f32, capture: Arc<Mutex<Capture>>, cmds: &[Command]) -> Result<Engine, String> {
    let mut first = [None; crate::engine::FIRST_COMMANDS];
    let denoise = o.denoise.is_some().then_some(Command::Denoise(o.denoise));
    for (f, c) in first.iter_mut().zip(denoise.iter().chain(cmds)) {
        *f = Some(*c);
    }
    let params = EngineParams {
        kind: o.kind,
        source: SourceParams {
            center_hz: centre,
            rate,
            lna_db: o.lna.unwrap_or(16),
            vga_db: o.vga.unwrap_or(20),
            amp: o.amp_on && o.kind != SourceKind::HackRf,
            bb_filter_hz: 0,
        },
        offset,
        mode,
        bandwidth,
        squelch: None,
        fft_size: 8192,
        fps: 30,
        volume: 1.0,
        digital: o.digital,
        first,
    };
    let e = Engine::start(params, AudioSink::Null(capture), None);
    if let Err(m) = wait_running(&e) {
        e.join();
        return Err(m);
    }
    if let Some(s) = o.force_stall {
        println!("restart test: simulated stall of the board in {s} s");
        e.send(Command::ForceStall(s));
    }
    Ok(e)
}

/// Prints each automatic recovery once, with the time since `t0`.
fn note_recovery(e: &Engine, seen: &mut u64, t0: Instant) {
    let n = e.shared.stats.recoveries.load(Ordering::Relaxed);
    if n > *seen {
        *seen = n;
        let w = e.shared.status().warning.unwrap_or_default();
        println!("[{:6.2} s] automatic restart no. {n}: {w}", t0.elapsed().as_secs_f64());
    }
}

fn step_text(s: &Step) -> String {
    match s {
        Step::Try(g) => format!("trial LNA {} VGA {}", g.lna, g.vga),
        Step::Done(o) => format!(
            "end: LNA {} VGA {} ({:?}, {} measurements, noise {:.2} LSB, quant. loss {:.2} dB{})",
            o.gains.lna,
            o.gains.vga,
            o.reason,
            o.steps,
            o.noise_lsb,
            o.quantization_loss_db,
            if o.under_dithered { ", UNDER-DITHERED" } else { "" }
        ),
    }
}

fn print_steps(r: &AutoReport, printed: &mut usize, t0: Instant) {
    for s in &r.steps[*printed..] {
        *printed += 1;
        println!(
            "[{:6.2} s] step {}: LNA {:2} VGA {:2} -> noise {:5.2} LSB, AC peak {:6.1} dBFS, AC RMS {:6.1} dBFS, peak {:6.1} dBFS, saturated {:.6} -> {}",
            t0.elapsed().as_secs_f64(),
            *printed,
            s.gains.lna,
            s.gains.vga,
            s.m.noise_lsb,
            s.m.ac_peak_dbfs,
            s.m.ac_rms_dbfs,
            s.m.peak_dbfs,
            s.m.clip_fraction,
            step_text(&s.next)
        );
    }
}

/// `--auto-test --vfo <MHz> [--freq <MHz>] [--simulate] [--seconds n] [--allow-amp] [--lna/--vga]`
/// `--freq` sets the hardware centre (default: the VFO minus the usual LO shift).
pub fn auto_test(vfo_hz: f64, centre_hz: Option<f64>, o: &TestOpts) -> ExitCode {
    let centre = centre_hz.unwrap_or(vfo_hz - LO_SHIFT_HZ).max(0.0).round();
    let hint = bandplan::mode_hint(vfo_hz);
    let mode = hint.unwrap_or(Mode::Nfm);
    let bw = bandplan::lookup(vfo_hz).filter(|b| b.mode == Some(mode)).map_or(mode.default_bandwidth(), |b| b.bw_hz);
    println!(
        "Auto test: VFO {:.6} MHz, centre {:.6} MHz, {:.1} MS/s, source {}, band plan: {} (suggests {}), initial gains LNA {} VGA {}, AMP trial {}",
        vfo_hz / 1e6,
        centre / 1e6,
        o.rate as f64 / 1e6,
        o.kind.label(),
        bandplan::service_name(vfo_hz).unwrap_or("not in the table"),
        hint.map(crate::config::mode_name).unwrap_or("no mode"),
        o.lna.unwrap_or(16),
        o.vga.unwrap_or(20),
        if o.allow_amp { "allowed" } else { "no" }
    );
    let capture = Arc::new(Mutex::new(if o.wav.is_some() { Capture::recording(o.seconds + 30.0) } else { Capture::new() }));
    // `--squelch auto`: the automatic squelch, which Auto leaves as it is.
    let sq_auto = o.squelch == Some(None);
    let sq_cmds: &[Command] = if sq_auto { &[Command::SquelchAuto(true), Command::Squelch(Some(-60.0))] } else { &[] };
    let e = match start_engine_with(o, centre as u64, o.rate, vfo_hz - centre, mode, bw, capture.clone(), sq_cmds) {
        Ok(e) => e,
        Err(m) => {
            println!("ERROR: {m}");
            return ExitCode::from(2);
        }
    };
    println!("device: {}", e.shared.status().description);
    if sq_auto {
        println!("squelch: on, automatic");
    }
    std::thread::sleep(Duration::from_millis(400));
    let t0 = Instant::now();
    let recorded = || capture.lock().unwrap_or_else(|p| p.into_inner()).record.as_ref().map_or(0, |r| r.len());
    let mut recovered = 0u64;
    e.send(Command::AutoStart(AutoRequest { id: 1, hint, gains: true, try_amp: o.allow_amp }));
    let mut printed = 0;
    let mut last_phase = AutoPhase::Idle;
    let mut last_progress_print = -1.0f32;
    let mut last_noise_print = Instant::now() - Duration::from_secs(10);
    let mut amp_printed = false;
    let mut gains_printed = false;
    let mut result = None;
    let mut search_sent: Option<f64> = None;
    let mut ok = true;
    loop {
        std::thread::sleep(Duration::from_millis(50));
        if o.wav.is_some() {
            crate::applog!("[audio] campioni {}", recorded());
        }
        if let Some(f) = e.shared.status().failure {
            println!("ERROR of the engine: {}", f.message());
            return ExitCode::from(2);
        }
        note_recovery(&e, &mut recovered, t0);
        let r = e.shared.lock_auto().clone();
        if r.id != 1 {
            continue;
        }
        print_steps(&r, &mut printed, t0);
        if let (Some(t), false) = (&r.amp_text, amp_printed) {
            amp_printed = true;
            println!("[{:6.2} s] amplifier: {t}", t0.elapsed().as_secs_f64());
        }
        if r.phase != last_phase {
            let t = t0.elapsed().as_secs_f64();
            match r.phase {
                AutoPhase::Waiting => {
                    if let (Some(out), false) = (r.outcome, gains_printed) {
                        gains_printed = true;
                        let (g, d) = autologic::gains_label(&out, r.amp_on.unwrap_or(false));
                        println!("[{t:6.2} s] {} ({})", g.replace('\n', " / "), d.replace('\n', " "));
                    }
                    println!("[{t:6.2} s] classifier: waiting for a signal");
                }
                AutoPhase::Collecting => println!("[{t:6.2} s] classifier: signal present, collecting"),
                _ => {}
            }
            last_phase = r.phase;
        }
        match r.phase {
            AutoPhase::Waiting if last_noise_print.elapsed() >= Duration::from_secs(5) => {
                last_noise_print = Instant::now();
                println!(
                    "[{:6.2} s]   waiting, noise {}",
                    t0.elapsed().as_secs_f64(),
                    r.noise_dbfs_per_hz.map(|n| format!("{n:.1} dBFS/Hz")).unwrap_or("not estimated yet".into())
                );
            }
            AutoPhase::Collecting if r.progress - last_progress_print >= 0.25 => {
                last_progress_print = r.progress;
                println!("[{:6.2} s]   collecting {:.0}%", t0.elapsed().as_secs_f64(), r.progress * 100.0);
            }
            AutoPhase::Done if o.search && r.search_text.is_none() => {
                if search_sent.is_none() {
                    let t = t0.elapsed().as_secs_f64();
                    println!("[{t:6.2} s] result: starting the gain search");
                    e.send(Command::AutoSearch);
                    search_sent = Some(t);
                    result = Some(r.clone());
                }
            }
            AutoPhase::Done => {
                if let (Some(ts), Some((text, detail))) = (search_sent, &r.search_text) {
                    let t = t0.elapsed().as_secs_f64();
                    println!("[{t:6.2} s] SEARCH FINISHED after {:.1} s: {} | {}", t - ts, text.replace('\n', " / "), detail.replace('\n', " / "));
                    println!("amplifier: {}", r.amp_text.clone().unwrap_or_default());
                } else {
                    result = Some(r.clone());
                }
                break;
            }
            AutoPhase::Failed | AutoPhase::Cancelled => {
                println!("Auto ended: {:?} {}", r.phase, r.message.unwrap_or_default());
                ok = false;
                break;
            }
            _ => {}
        }
        if t0.elapsed().as_secs_f64() > o.seconds {
            println!("[{:6.2} s] no result within {} s: cancelling", t0.elapsed().as_secs_f64(), o.seconds);
            e.send(Command::AutoCancel);
            let tc = Instant::now();
            while tc.elapsed() < Duration::from_secs(3) {
                let r = e.shared.lock_auto().clone();
                if r.phase == AutoPhase::Cancelled {
                    println!("cancelled: {} (previous phase: {:?})", r.message.unwrap_or_default(), last_phase);
                    break;
                }
                std::thread::sleep(Duration::from_millis(20));
            }
            break;
        }
    }
    if let Some(wav) = &o.wav {
        // The audio of the whole test time (with and without the search
        // alike), then the WAV.
        while t0.elapsed().as_secs_f64() < o.seconds {
            std::thread::sleep(Duration::from_millis(50));
            crate::applog!("[audio] campioni {}", recorded());
        }
        let audio = capture.lock().unwrap_or_else(|p| p.into_inner()).record.take().unwrap_or_default();
        match std::fs::write(wav, listen::wav_bytes(&audio, AUDIO_RATE)) {
            Ok(()) => println!("WAV written: {} ({:.1} s)", wav.display(), audio.len() as f64 / AUDIO_RATE as f64),
            Err(err) => println!("WAV not written: {err}"),
        }
    }
    let stats = &e.shared.stats;
    if let Some(r) = result {
        let c = r.result.unwrap();
        let step = bandplan::lookup(vfo_hz).map_or(1_000.0, |b| b.step_hz);
        let plan = autologic::plan_apply(&c, vfo_hz, step, r.noise_dbfs_per_hz);
        println!(
            "[{:6.2} s] RESULT{}: {}{}",
            t0.elapsed().as_secs_f64(),
            if r.quick { " (quick classification of a steady signal)" } else { "" },
            plan.summary,
            if sq_auto { "\nsquelch: stays automatic" } else { "" }
        );
        println!(
            "  type {:?}, confidence {:.2}, alternative {:?}, mode {:?}{}, suggested width {:?} Hz",
            c.kind,
            c.confidence,
            c.runner_up,
            c.mode,
            if c.decided_by_hint { " (from the band plan)" } else { "" },
            c.bandwidth_hz.map(|b| b.round())
        );
        println!(
            "  centre correction {:?} Hz -> VFO {:.6} MHz; SNR {:.1} dB; occupancy {:.0} Hz",
            c.centre_offset_hz.map(|x| x.round()),
            plan.vfo_hz / 1e6,
            c.snr_db,
            c.occupied_bw_hz
        );
        let f = c.features;
        println!(
            "  measurements: wide {}, flatness {:.1} dB, envelope index {:.3}, carrier {:.2} at {:.0} Hz, slope {:.1} dB, symbols {:?} Hz (+{:.1} dB)",
            f.wide,
            f.flatness_db,
            f.envelope_mod_index,
            f.carrier_fraction,
            f.carrier_offset_hz,
            f.tilt_db,
            f.symbol_rate_hz.map(|s| s.round()),
            f.symbol_line_db
        );
        if sq_auto {
            let t = e.shared.stats.squelch_auto_dbfs.get();
            println!(
                "  noise {} dBFS/Hz -> squelch: stays automatic, no manual threshold written (automatic threshold now {})",
                r.noise_dbfs_per_hz.map(|n| format!("{n:.1}")).unwrap_or("not estimated".into()),
                if t.is_finite() { format!("{t:.1} dBFS") } else { "on the hiss".into() }
            );
        } else {
            println!(
                "  noise {} dBFS/Hz -> suggested squelch: {}",
                r.noise_dbfs_per_hz.map(|n| format!("{n:.1}")).unwrap_or("not estimated".into()),
                plan.squelch_db.map(|s| format!("{s:.1} dBFS")).unwrap_or("none".into())
            );
        }
    }
    std::thread::sleep(Duration::from_millis(300));
    println!(
        "ADC last 250 ms: peak {:.1} dBFS, RMS {:.1} dBFS, saturated {:.6}; channel level {:.1} dBFS; channel S/N {:.1} dB; lost blocks {}",
        stats.adc_peak_dbfs.get(),
        stats.adc_rms_dbfs.get(),
        stats.adc_clip_fraction.get(),
        stats.level_dbfs.get(),
        stats.snr_db.get(),
        stats.dropped_blocks.load(Ordering::Relaxed)
    );
    println!("DSP thread load: {:.1} % of a core", stats.dsp_load_pct.get());
    e.join();
    if ok {
        ExitCode::SUCCESS
    } else {
        ExitCode::from(1)
    }
}

/// Scan settings for `--scan-test` (overridable to compare on the board).
#[derive(Clone, Copy, Debug)]
pub struct ScanParams {
    pub passes: u32,
    pub threshold_db: f32,
    pub rate: u32,
    pub fft: usize,
    pub frames: u32,
}

/// `--scan-test <start MHz> <stop MHz> [--passes n] [--seconds s] [--threshold dB] [--csv file]`
pub fn scan_test(start_hz: f64, stop_hz: f64, sp: ScanParams, o: &TestOpts, csv: Option<&std::path::Path>) -> ExitCode {
    println!(
        "Scan test: {:.3}-{:.3} MHz, threshold {} dB, {} passes (or {} s), {} MS/s, FFT {}, {} averages, source {}, AMP trial {}",
        start_hz / 1e6,
        stop_hz / 1e6,
        sp.threshold_db,
        sp.passes,
        o.seconds,
        sp.rate as f64 / 1e6,
        sp.fft,
        sp.frames,
        o.kind.label(),
        if o.allow_amp { "allowed" } else { "no" }
    );
    // Recordings: start on the recorded tuning nearest to the range.
    let (centre0, rate0) = match crate::source::file::catalog().filter(|_| o.kind == SourceKind::File) {
        Some(c) => {
            let r = c.pick(Some(start_hz));
            (r.centre_hz, r.rate)
        }
        None => (start_hz as u64, 8_000_000),
    };
    let e = match start_engine(o, centre0, rate0, LO_SHIFT_HZ, Mode::Nfm, 12_500.0, Arc::new(Mutex::new(Capture::new()))) {
        Ok(e) => e,
        Err(m) => {
            println!("ERROR: {m}");
            return ExitCode::from(2);
        }
    };
    println!("device: {}", e.shared.status().description);
    let t0 = Instant::now();
    let mut recovered = 0u64;
    let mut req = ScanRequest::new(1, start_hz, stop_hz, sp.threshold_db);
    req.max_passes = Some(sp.passes);
    req.rate = sp.rate;
    req.fft = sp.fft;
    req.frames = sp.frames;
    req.try_amp = o.allow_amp;
    e.send(Command::ScanStart(req));
    let (mut printed_passes, mut printed_snaps, mut printed_checks, mut printed_gains, mut printed_amp) = (0, 0, 0, 0, 0);
    // First pass at which each entry's type settled (entry id, pass).
    let mut settled_at: Vec<(u32, u32)> = Vec::new();
    let mut started = false;
    let mut cpu: Vec<f64> = Vec::new();
    let mut last_busy = (Instant::now(), e.shared.stats.busy_ns.load(Ordering::Relaxed));
    loop {
        std::thread::sleep(Duration::from_millis(100));
        if let Some(f) = e.shared.status().failure {
            println!("ERROR of the engine: {}", f.message());
            return ExitCode::from(2);
        }
        note_recovery(&e, &mut recovered, t0);
        let s = e.shared.lock_scan();
        if s.id != 1 {
            // The engine never picked the request up (a hardware call that
            // does not return): say so instead of waiting forever.
            if t0.elapsed().as_secs_f64() > 15.0 {
                println!("ERROR: the scan did not start within 15 s (engine stuck?)");
                drop(s);
                e.send(Command::Stop);
                return ExitCode::from(2);
            }
            continue;
        }
        if !started {
            started = true;
            println!(
                "plan: {} tunings per pass at {} MS/s, FFT {} ({:.0} Hz/bin), {} FFTs averaged per tuning, wait after every retune {:.0} ms",
                s.tunes,
                s.rate as f64 / 1e6,
                s.fft_size,
                s.rate as f64 / s.fft_size as f64,
                s.frames_per_tune,
                s.settle_s * 1e3
            );
        }
        let set: Vec<_> = s.tune_gains.iter().flatten().collect();
        while printed_gains < set.len() {
            let g = set[printed_gains];
            println!(
                "  gains tuning {:.3} MHz: LNA {} VGA {}{} noise {:.2} LSB ({:?})",
                g.centre_hz / 1e6,
                g.gains.lna,
                g.gains.vga,
                if g.amp { " AMP" } else { "" },
                g.noise_lsb,
                g.reason
            );
            printed_gains += 1;
        }
        while printed_amp < s.amp_texts.len() {
            let (c, t) = &s.amp_texts[printed_amp];
            println!("  amplifier at {:.3} MHz: {t}", c / 1e6);
            printed_amp += 1;
        }
        while printed_passes < s.pass_seconds.len() {
            let n = s.scanner.as_ref().map_or(0, |sc| sc.log().entries().len());
            println!(
                "pass {}: {:.2} s (sweep {:.2} s), log entries: {n}, snapshots so far {} (skipped: analysis busy {}, time up {}), lost blocks so far {}",
                printed_passes + 1,
                s.pass_seconds[printed_passes],
                s.sweep_seconds.get(printed_passes).copied().unwrap_or(f64::NAN),
                s.snapshots,
                s.snapshots_busy,
                s.snapshots_budget,
                e.shared.stats.dropped_blocks.load(Ordering::Relaxed)
            );
            printed_passes += 1;
        }
        while printed_checks < s.checks.len() {
            let c = &s.checks[printed_checks];
            use crate::scancheck::CheckStep;
            let what = match c.outcome {
                CheckStep::VerifiedReal => "present: real signal".to_string(),
                CheckStep::Internal => format!(
                    "absent, but present in the scan tuning: absence {} confirmed, internal interference",
                    crate::scancheck::ABSENCES_FOR_INTERNAL
                ),
                CheckStep::Absence(n) => format!(
                    "absent, but present in the scan tuning: absence confirmed {n} of {}, no verdict",
                    crate::scancheck::ABSENCES_FOR_INTERNAL
                ),
                CheckStep::Marginal => format!(
                    "weak (between {:.0} and {:.0} dB over the noise): not conclusive",
                    crate::scancheck::EMPTY_OVER_FLOOR_DB,
                    crate::scancheck::PRESENT_OVER_FLOOR_DB
                ),
                CheckStep::Inconclusive | CheckStep::LookInScanTuning => "absent also in the scan tuning: not conclusive".to_string(),
            };
            let scan = match c.scan_look {
                Some((_, o)) => format!(", scan tuning {o:+.1} dB"),
                None => String::new(),
            };
            println!(
                "  check of row {:.4} MHz at {} MS/s, centre {:.3} MHz: {what} ({:+.1} dB over the noise{scan})",
                c.freq_hz / 1e6,
                c.rate as f64 / 1e6,
                c.centre_hz / 1e6,
                c.over_floor_db
            );
            printed_checks += 1;
        }
        printed_snaps = printed_snaps.max(s.snaps_dropped);
        while printed_snaps < s.snaps_dropped + s.snaps.len() {
            let d = &s.snaps[printed_snaps - s.snaps_dropped];
            let o = &d.outcome;
            let class = o.class.map(|c| {
                format!(
                    "classifier {:?} {:.2}, symbols {:?} Hz ({:.0} dB), width {:.0} Hz, PM voice {:.0} dB",
                    c.kind,
                    c.confidence,
                    c.features.symbol_rate_hz.map(|r| r.round()),
                    c.features.symbol_line_db,
                    c.occupied_bw_hz,
                    c.features.pm_band_db
                )
            });
            let fsk = o.fsk.map(|f| format!(", sync {:?} x{} CC {:?} ({} readings, {} agreeing), deviation {:.0} Hz", f.sync, f.syncs, f.colour_code, f.colour_reads, f.colour_agree, f.deviation_hz));
            let four = o.four.map(|f| format!(", 4 levels {:.0} symbols/s {:.0}% dev. {:.0} Hz", f.symbol_rate, f.fraction * 100.0, f.deviation_hz));
            let speech = o.speech.map(|p| {
                format!(
                    ", speech: {:.2} s, {} frames, voiced {:.1} %, pitch +-{:.1} Hz, level {:.1} dB -> {} ({:.2} ms)",
                    p.seconds,
                    p.frames,
                    100.0 * p.voiced_fraction,
                    p.pitch_sd_hz,
                    p.energy_spread_db,
                    if p.speech { "SPEECH" } else { "not speech" },
                    o.speech_ms
                )
            });
            let tlm = if o.tlm_hint == etere_dsp::tlm300::Hint::None { String::new() } else { format!(", telemetry modem: {:?} ({:.2} ms)", o.tlm_hint, o.tlm_ms) };
            println!(
                "  snapshot pass {} {:.4} MHz: {:?} {} (extra {:#x}) -> {} [{}{}{}{}{tlm}]",
                d.pass + 1,
                d.freq_hz / 1e6,
                o.snap.ident,
                o.snap.confidence,
                o.snap.extra,
                d.settled.map_or("pending".to_string(), scanfmt::settled_text),
                class.unwrap_or_else(|| "classifier: nothing".into()),
                fsk.unwrap_or_default(),
                four.unwrap_or_default(),
                speech.unwrap_or_default()
            );
            if d.settled.is_some() && !settled_at.iter().any(|x| x.0 == d.entry_id) {
                settled_at.push((d.entry_id, d.pass));
            }
            printed_snaps += 1;
        }
        let busy = e.shared.stats.busy_ns.load(Ordering::Relaxed);
        let dt = last_busy.0.elapsed().as_secs_f64();
        if dt >= 1.0 {
            cpu.push((busy - last_busy.1) as f64 / 1e9 / dt * 100.0);
            last_busy = (Instant::now(), busy);
        }
        if let Some(err) = &s.error {
            println!("ERROR: {err}");
            break;
        }
        if !s.running {
            break;
        }
        if t0.elapsed().as_secs_f64() > o.seconds {
            println!("time planned ({} s) elapsed: stopping the scan", o.seconds);
            break;
        }
    }
    e.send(Command::ScanStop);
    std::thread::sleep(Duration::from_millis(400));
    {
        // Rows re-observed at another sample rate, by outcome; and rows the
        // log's rule confirms that were never re-observed.
        let s = e.shared.lock_scan();
        let rows: Vec<etere_dsp::LogEntry> = s.scanner.as_ref().map(|sc| sc.log().entries().to_vec()).unwrap_or_default();
        let checked = |x: &etere_dsp::LogEntry| s.checks.iter().any(|c| c.entry_id == x.id || (c.freq_hz - x.peak_hz).abs() <= 3_000.0);
        let real = rows.iter().filter(|x| x.internal_check == InternalCheck::VerifiedReal).count();
        let internal = rows.iter().filter(|x| x.internal_check == InternalCheck::Internal).count();
        let open = rows.iter().filter(|x| x.internal_check == InternalCheck::NotChecked && checked(x)).count();
        let never = rows
            .iter()
            .filter(|x| x.internal_check == InternalCheck::NotChecked && !checked(x) && scanfmt::group_by_log_rule(x) == Group::Confirmed)
            .count();
        println!(
            "rows verified at another sample rate: {} (real {real}, interference {internal}, not concluded {open}); never verified {never}; checks done {}",
            real + internal + open,
            s.checks.len()
        );
    }
    let pending: Vec<(f64, u32)> = e.shared.lock_scan().pending_absences.clone();
    if pending.is_empty() {
        println!("confirmed absences pending: none");
    } else {
        let list: Vec<String> = pending.iter().map(|(f, n)| format!("{:.4} MHz ({n} of {})", f / 1e6, crate::scancheck::ABSENCES_FOR_INTERNAL)).collect();
        println!("confirmed absences pending (no verdict): {}", list.join(", "));
    }
    let (mut entries, passes, under, clipped, chunks) = {
        let s = e.shared.lock_scan();
        match s.scanner.as_ref() {
            Some(sc) => (sc.log().entries().to_vec(), sc.passes_completed(), s.under_dithered_chunks, s.clipped_chunks, s.chunks),
            None => (Vec::new(), 0, 0, 0, 0),
        }
    };
    scanfmt::sort_entries(&mut entries, scanfmt::SortKey::Frequency);
    use scanfmt::Group;
    let count = |g: Group| entries.iter().filter(|x| scanfmt::group(x) == g).count();
    println!(
        "entries: {} confirmed emissions, {} not confirmed (of which {} to be verified, {} present with content not recognised), {} noise floor, {} receiver artefacts, {} in wide digital transmissions (in {passes} passes, {:.1} s); blocks with under-dithered converter {under}/{chunks}, saturated {clipped}/{chunks}",
        count(Group::Confirmed),
        count(Group::Unconfirmed),
        entries.iter().filter(|x| scanfmt::awaiting_check(x)).count(),
        entries.iter().filter(|x| scanfmt::present_unrecognised(x)).count(),
        count(Group::Noise),
        count(Group::Artefact),
        count(Group::WideDigital),
        t0.elapsed().as_secs_f64()
    );
    println!("  state        frequency MHz  width kHz   dB noise   seen         tunings +/-   type / band");
    for x in &entries {
        let state = match scanfmt::group(x) {
            Group::Artefact => "interference",
            Group::Noise => "noise",
            Group::Confirmed => "confirmed",
            Group::Unconfirmed if scanfmt::awaiting_check(x) => "to verify",
            Group::Unconfirmed if scanfmt::present_unrecognised(x) => "pres.unrec.",
            Group::Unconfirmed => "not conf.",
            Group::WideDigital => "wide dig.",
        };
        let ti = scanfmt::type_info(x);
        let extra = match scanfmt::artefact_label(x) {
            Some(a) => format!(" [{a}]"),
            None if x.internal_check == InternalCheck::VerifiedReal => " [row verified: real]".into(),
            None => String::new(),
        };
        let when = format!(
            " · first pass {}{}",
            x.first_pass + 1,
            settled_at.iter().find(|s| s.0 == x.id).map_or(String::new(), |s| format!(", type settled at pass {}", s.1 + 1))
        );
        let when = match &x.device {
            Some(d) => format!(
                "{when} · device: frames {}, passes {}, first with a valid frame {}, listening centres {}",
                d.frames,
                d.passes,
                d.first_pass + 1,
                match d.centre_mask {
                    0b11 => "1+2",
                    0b10 => "2",
                    _ => "1",
                }
            ),
            None => when,
        };
        println!(
            "  {:<11}  {:12.6}   {:9.1}  {:9.1}  {:>3}/{:<3} {:3.0}%  {:>4}/{:<4}  {}{} · {}{}{when}",
            state,
            x.centre_hz / 1e6,
            x.width_hz / 1e3,
            x.snr_db,
            x.observations,
            x.looked,
            x.seen_fraction() * 100.0,
            x.corroborated,
            x.contradicted,
            if scanfmt::group(x) == Group::Artefact { scanfmt::artefact_short(x).to_string() } else { format!("{} ({})", ti.text, ti.detail) },
            if ti.look == scanfmt::Look::Listenable && scanfmt::group(x) == Group::Confirmed { " [listenable]" } else { "" },
            scanfmt::band_label(x.centre_hz),
            extra
        );
    }
    // Rows per type: the default list (confirmed emissions) and the other
    // groups.
    for (title, g) in [
        ("confirmed emissions", Group::Confirmed),
        ("not confirmed", Group::Unconfirmed),
        ("wide digital transmissions", Group::WideDigital),
        ("interference", Group::Artefact),
    ] {
        let mut by: Vec<(String, usize)> = Vec::new();
        for x in entries.iter().filter(|x| scanfmt::group(x) == g) {
            let t = if g == Group::Artefact { scanfmt::artefact_short(x).to_string() } else { scanfmt::type_info(x).text };
            match by.iter_mut().find(|b| b.0 == t) {
                Some(b) => b.1 += 1,
                None => by.push((t, 1)),
            }
        }
        by.sort_by_key(|c| std::cmp::Reverse(c.1));
        let list: Vec<String> = by.iter().map(|(t, n)| format!("{t} {n}")).collect();
        println!("types, {title}: {}", if list.is_empty() { "none".into() } else { list.join(", ") });
    }
    // Confirmed emissions seen in at least half the passes: settled by pass 6?
    let half: Vec<&etere_dsp::LogEntry> = entries.iter().filter(|x| scanfmt::group(x) == Group::Confirmed && x.hits * 2 >= passes.max(1)).collect();
    let by6 = half.iter().filter(|x| x.tally.settled().is_some() && settled_at.iter().any(|s| s.0 == x.id && s.1 < 6)).count();
    let late: Vec<String> = half.iter().filter(|x| !(x.tally.settled().is_some() && settled_at.iter().any(|s| s.0 == x.id && s.1 < 6))).map(|x| format!("{:.4}", x.centre_hz / 1e6)).collect();
    println!(
        "confirmed emissions seen in at least half of the passes: {}, identified by pass 6: {by6}{}",
        half.len(),
        if late.is_empty() { String::new() } else { format!(" (not yet: {})", late.join(", ")) }
    );
    if !cpu.is_empty() {
        println!("DSP thread load during the scan: {:.1} % of a core (mean over {} s)", cpu.iter().sum::<f64>() / cpu.len() as f64, cpu.len());
        let s = e.shared.lock_scan();
        let np = s.pass_seconds.len().max(1) as f64;
        println!("time of the scanner (detection and log): {:.1} ms per pass", s.scanner_seconds * 1e3 / np);
        let mean = |v: &[f64]| if v.is_empty() { f64::NAN } else { v.iter().sum::<f64>() / v.len() as f64 };
        println!(
            "snapshots: {} ({:.1} per pass; skipped: analysis busy {}, time up {}); mean sweep {:.2} s, mean pass {:.2} s; stream time for the snapshots {:.2} s per pass",
            s.snapshots,
            s.snapshots as f64 / np,
            s.snapshots_busy,
            s.snapshots_budget,
            mean(&s.sweep_seconds),
            mean(&s.pass_seconds),
            s.snapshot_stream_seconds / np
        );
        println!(
            "cost of the snapshots: DSP thread {:.1} ms per pass (copy of the stream), analysis thread {:.0} ms per snapshot, {:.1} % of a core on average",
            s.snapshot_dsp_seconds * 1e3 / np,
            s.worker_seconds * 1e3 / (s.snapshots.max(1) as f64),
            s.worker_seconds / t0.elapsed().as_secs_f64() * 100.0
        );
    }
    {
        let s = e.shared.lock_scan();
        let gaps = &s.sandwich_gaps;
        let max_gap = gaps.iter().copied().fold(0f32, f32::max);
        println!(
            "checks: snapshots in the check tuning {} (skipped: analysis busy {}, lost blocks {}); stops {} (found {}, {:.1} s in all); absence trials {} (maximum interval {:.2} s)",
            s.look_snapshots, s.look_snapshots_busy, s.look_snapshots_lost, s.dwells, s.dwells_found, s.dwell_seconds, s.sandwiches, max_gap
        );
    }
    {
        let s = e.shared.lock_scan();
        if s.listens > 0 {
            println!(
                "listening 169/433/868 MHz: {} listens, {:.1} s of stream ({:.2} s per listen), processing {:.1} % of the listening time, valid frames {}, receiver copies {}{}",
                s.listens,
                s.listen_stream_s,
                s.listen_stream_s / s.listens as f64,
                100.0 * s.listen_proc_s / s.listen_stream_s.max(1e-9),
                s.listen_frames,
                s.listen_copies,
                if crate::engine::scan::ISM_TWO_CENTRES.load(Ordering::Relaxed) { "; recording: second listening centre emulated (--ism-two-centres)" } else { "" }
            );
        }
    }
    {
        let s = e.shared.lock_scan();
        let count = |f: fn(&etere_dsp::ident::Tally) -> bool| s.scanner.as_ref().map_or(0, |sc| sc.log().entries().iter().filter(|x| f(&x.tally)).count());
        println!("#tlmscan;{};{};{:.2};{}", count(|t| t.tlm_hint()), s.tlm_listens, s.tlm_listen_s, count(|t| t.telemetry()));
    }
    println!("lost blocks: {}", e.shared.stats.dropped_blocks.load(Ordering::Relaxed));
    match e.shared.stats.device_overruns.load(Ordering::Relaxed) {
        u64::MAX => println!("board overruns: not available"),
        n => println!("board overruns (firmware): {n}"),
    }
    // The board's frequency error from the confirmed rows; this run is the
    // session, so it is calibrated when its own estimate says so.
    let rows: Vec<crate::freqcal::Row> = entries.iter().filter_map(|x| crate::freqcal::row_of(x, x.centre_hz)).collect();
    let measure = crate::freqcal::estimate(&rows);
    let now = crate::freqcorr::ppm() as f64;
    let calibrated = crate::freqcal::calibrated(measure.valid().map(|v| now + v.missing_ppm), now);
    let freq = |x: &etere_dsp::LogEntry| (x.centre_hz, crate::freqcal::row_of(x, x.centre_hz).and_then(|r| crate::freqcal::channel(&r, calibrated)));
    if let Some(p) = csv {
        match std::fs::write(p, scanfmt::to_csv(&entries, passes, freq)) {
            Ok(()) => println!("CSV written: {}", p.display()),
            Err(err) => println!("CSV not written: {err}"),
        }
    }
    println!("{}", crate::freqcal::report_line(&measure));
    e.join();
    ExitCode::SUCCESS
}

/// `--listen-test --vfo <MHz> --seconds n [--wav <file>] [--lna/--vga]`:
/// records the demodulated audio (band-plan mode) to a WAV and reports
/// every transmission found.
/// The digital events added since `seen` (the window's list), one per line.
fn print_digital_events(e: &Engine, seen: &mut u64, status: &mut String) {
    // The small devices' messages, as the window's panel lists them.
    static ITEMS_SEEN: AtomicU64 = AtomicU64::new(0);
    // Radiosonde frames and tone events, as --sonde-test / --tone-test print them.
    let lines = e.shared.digital.test_log.lock().unwrap_or_else(|p| p.into_inner()).as_mut().map(std::mem::take).unwrap_or_default();
    for l in lines {
        // "#" lines (the 9600 bit/s frames) for the scripts, unindented.
        if l.starts_with('#') {
            println!("{l}");
        } else {
            println!("  {l}");
        }
    }
    let mut items = Vec::new();
    ITEMS_SEEN.store(e.shared.digital.items.since(ITEMS_SEEN.load(Ordering::Relaxed), &mut items), Ordering::Relaxed);
    for it in items.iter().filter(|it| it.system == "Sensor") {
        if let crate::engine::items::ItemKind::Message { from, text, .. } = &it.kind {
            println!("  [sensor {:.4} MHz] {from} | {text}", it.freq_hz / 1e6);
        }
    }
    let r = e.shared.digital.lock();
    let new = r.events_total.saturating_sub(*seen) as usize;
    let skip = r.events.len().saturating_sub(new);
    for ev in r.events.iter().skip(skip) {
        println!("  [digital {:7.2} s] {}", ev.t, ev.text);
    }
    *seen = r.events_total;
    // NXDN idle transmissions after the first update their line in place:
    // each one is printed here.
    static NX_IDLE: AtomicU64 = AtomicU64::new(0);
    if r.nx.idle > 1 && r.nx.idle != NX_IDLE.load(Ordering::Relaxed) {
        if let Some(ev) = r.events.iter().rev().find(|e| e.text.contains("repeater idle:")) {
            println!("  [digital {:7.2} s] (updated line) {}", r.nx.idle_last_t, ev.text);
        }
    }
    NX_IDLE.store(r.nx.idle, Ordering::Relaxed);
    // Sensor lines updated in place: the updated lines, each time.
    static SENSOR_UPD: AtomicU64 = AtomicU64::new(0);
    let upd = SENSOR_UPD.swap(r.sensor_updates, Ordering::Relaxed);
    if r.sensor_updates > upd {
        for ev in r.events.iter().filter(|e| e.text.starts_with("Sensor · ")) {
            println!("  [digital {:7.2} s] (line) {}", ev.t, ev.text);
        }
    }
    // The window's status-bar line, whenever it changes.
    let line = r.status_line();
    if line != *status {
        println!("  [digital status] \"{line}\"");
        *status = line;
    }
}

/// FT8, telegraphy, teleprinter: counts, the lines still open, costs.
fn hf_summary(d: &crate::engine::digital::DigitalShared, v: &crate::engine::hfdigi::HfView, secs: f64) {
    let st = &d.hf_stats;
    let slots = st.ft8_slots.load(Ordering::Relaxed);
    let log = d.hf.lock().unwrap_or_else(|p| p.into_inner());
    for (open, lines, tag) in [(log.cw_open, &log.cw, "cw"), (log.rtty_open, &log.rtty, "rtty"), (log.psk_open, &log.psk, "psk31")] {
        if let Some(l) = lines.back().filter(|_| open) {
            println!("  [{tag}] {} {} (open line)", l.clock, l.text.trim_end());
        }
    }
    println!(
        "digital: FT8: messages {} (type not decoded {}), stations {}; slots decoded {}, decoding of a slot mean {:.0} ms, maximum {:.0} ms; {}",
        v.ft8_messages,
        v.ft8_undecoded,
        v.ft8_stations,
        slots,
        st.ft8_slot_ns_sum.load(Ordering::Relaxed) as f64 / 1e6 / slots.max(1) as f64,
        st.ft8_slot_ns_max.load(Ordering::Relaxed) as f64 / 1e6,
        v.clock_text().unwrap_or_else(|| "no clock line".into())
    );
    println!(
        "digital: cw: lines {}, characters {}; rtty: lines {}, characters {}; panel {}; header \"{}\"",
        v.cw_lines,
        v.cw_chars,
        v.rtty_lines,
        v.rtty_chars,
        v.shown.map_or("none", |k| k.name()),
        v.head_parts().join(" · ")
    );
    println!(
        "digital: memory FT8 {} kB, cw {} kB, rtty {} kB",
        st.mem_ft8.load(Ordering::Relaxed) / 1024,
        st.mem_cw.load(Ordering::Relaxed) / 1024,
        st.mem_rtty.load(Ordering::Relaxed) / 1024
    );
    let pc = |a: &AtomicU64| a.load(Ordering::Relaxed) as f64 / 1e9 / secs.max(1e-9) * 100.0;
    println!("digital: cw and rtty in the thread: slicing {:.2} %, cw {:.2} %, rtty {:.2} % of a core", pc(&st.ns_front), pc(&st.ns_cw), pc(&st.ns_rtty));
    // FT4, WSPR, PSK31 (this round's decoders).
    let slot_ms = |n: &AtomicU64, sum: &AtomicU64, max: &AtomicU64| {
        let k = n.load(Ordering::Relaxed);
        (k, sum.load(Ordering::Relaxed) as f64 / 1e6 / k.max(1) as f64, max.load(Ordering::Relaxed) as f64 / 1e6)
    };
    let (k4, m4, x4) = slot_ms(&st.ft4_slots, &st.ft4_slot_ns_sum, &st.ft4_slot_ns_max);
    println!(
        "digital: ft4: messages {} (type not decoded {}), stations {}; slots decoded {}, decoding of a slot mean {:.0} ms, maximum {:.0} ms; FT4 {:.2} % of a core",
        v.ft4_messages,
        v.ft4_undecoded,
        v.ft4_stations,
        k4,
        m4,
        x4,
        pc(&st.ns_ft4)
    );
    let (kw, mw, xw) = slot_ms(&st.wspr_slots, &st.wspr_slot_ns_sum, &st.wspr_slot_ns_max);
    println!(
        "digital: wspr: spots {}, stations {}, not shown (types 2 and 3, badly formed) {}, refused by the re-encoding check {}; slots decoded {}, decoding of a slot mean {:.0} ms, maximum {:.0} ms; WSPR {:.2} % of a core",
        v.wspr_spots,
        v.wspr_stations,
        st.wspr_other.load(Ordering::Relaxed),
        st.wspr_refused.load(Ordering::Relaxed),
        kw,
        mw,
        xw,
        pc(&st.ns_wspr)
    );
    println!("digital: psk: lines {}, characters {}, signal at {:.0} Hz; PSK31 {:.2} % of a core (slicing apart)", v.psk_lines, v.psk_chars, v.psk_audio_hz, pc(&st.ns_psk));
    println!(
        "digital: memory FT4 {} kB, WSPR {} kB, PSK31 {} kB",
        st.mem_ft4.load(Ordering::Relaxed) / 1024,
        st.mem_wspr.load(Ordering::Relaxed) / 1024,
        st.mem_psk.load(Ordering::Relaxed) / 1024
    );
    // One line per row kept for the panel (for the scripts).
    let hms = |u: i64| crate::engine::hfdigi::utc_clock(u).replace(':', "");
    for (tag, rows) in [("ft8", &log.ft8), ("ft4", &log.ft4)] {
        for r in rows {
            println!("#{tag};{};{:.1};{:.2};{:.1};{}", hms(r.slot_unix), r.snr_db, r.dt_s, r.freq_hz, if r.decoded { r.text.as_str() } else { "type not decoded" });
        }
    }
    for r in &log.wspr {
        println!("#wspr;{};{:.1};{:.1};{:.1};{:.2};{};{};{}", &hms(r.slot_unix)[..4], r.snr_db, r.dt_s, r.audio_hz, r.drift, r.call, r.locator, r.dbm);
    }
    for l in &log.psk {
        println!("#psk;{:.0};{}", l.audio_hz, l.text);
    }
}

/// What the digital decoder found, and what it cost.
/// The GSM decision-log lines since the last call (nothing positional).
fn print_gsm_lines() {
    let lines = crate::applog::CAPTURE.lock().unwrap_or_else(|p| p.into_inner()).as_mut().map(std::mem::take).unwrap_or_default();
    for l in lines.iter().filter(|l| l.starts_with("GSM: ") || l.starts_with("DAB+: ") || l.starts_with("Meteor: ")) {
        println!("  {l}");
    }
}

/// While GSM was active: valid blocks and the worker's CPU time.
fn gsm_summary(e: &Engine) {
    print_gsm_lines();
    let g = &e.shared.gsm;
    if g.sent.load(Ordering::Relaxed) == 0 {
        return;
    }
    // The worker publishes at least once a second: give it the last blocks.
    std::thread::sleep(Duration::from_millis(1200));
    let s = g.lock().clone();
    println!(
        "GSM: blocks valid {} (thread CPU {:.2} % of a core for each second of signal, {:.1} s of signal; lost blocks {})",
        s.blocks_valid,
        100.0 * s.cpu_s / s.stream_s.max(1e-9),
        s.stream_s,
        g.dropped.load(Ordering::Relaxed)
    );
}

/// While DAB+ was active: the multiplex, the station and the worker's cost.
fn dab_summary(e: &Engine) {
    let d = &e.shared.dab;
    if d.sent.load(Ordering::Relaxed) == 0 {
        return;
    }
    std::thread::sleep(Duration::from_millis(1200));
    print_gsm_lines();
    let s = d.lock().clone();
    println!(
        "DAB+: {} stations, FIB valid {}, station sub-channel {}: units valid {}, decoder restarts {} (thread CPU {:.2} % of a core for each second of signal, {:.1} s of signal; lost blocks {}; decoder memory {:.1} MB)",
        s.rows.len(),
        s.fib_pct.map_or("-".to_string(), |p| format!("{p:.1} %")),
        s.chosen.map_or("-".to_string(), |c| c.to_string()),
        s.units_valid,
        s.restarts,
        100.0 * s.cpu_s / s.stream_s.max(1e-9),
        s.stream_s,
        d.dropped.load(Ordering::Relaxed),
        s.mem_bytes as f64 / 1048576.0
    );
    if let Some(p) = &s.picture {
        println!(
            "DAB+ picture: {}x{} ({} octets, {}, \"{}\") at {:02}:{:02}",
            p.image.width,
            p.image.height,
            p.file.len(),
            p.kind,
            p.name,
            p.received.0,
            p.received.1
        );
    }
    println!(
        "DAB+ on air: title \"{}\", artist \"{}\", other tags {}; next picture {}, not decoded {}",
        s.on_air.title,
        s.on_air.artist,
        s.on_air.tags.len(),
        s.picture_pct.map_or("-".to_string(), |p| format!("{p} %")),
        s.bad_pictures
    );
}

fn digital_summary(e: &Engine, ns0: u64, secs: f64) {
    let d = &e.shared.digital;
    let r = d.report();
    let cpu = (d.busy_ns.load(Ordering::Relaxed) - ns0) as f64 / 1e9 / secs.max(1e-9) * 100.0;
    println!(
        "digital: {}; status line \"{}\"; events {}; TETRA calls {}, statuses {}, SDS {}, encrypted PDUs {}; DMR clear voice frames {}{}",
        match r.system {
            Some(etere_dsp::digital::System::Dmr) => "DMR",
            Some(etere_dsp::digital::System::Tetra) => "TETRA",
            None if r.nxdn => "NXDN",
            None if r.dstar => "D-STAR",
            None if r.ysf => "YSF",
            None if r.dpmr => "dPMR",
            None if r.p25 => "P25",
            None => r.data_shown.map_or("no system recognised now", |s| s.name()),
        },
        r.status_line(),
        r.events_total,
        r.counts.tetra_calls,
        r.counts.tetra_status,
        r.counts.tetra_sds,
        r.counts.tetra_encrypted,
        r.counts.dmr_voice_frames,
        if r.voice_not_played { "; clear voice not played (vocoder not built in)" } else { "" }
    );
    println!(
        "digital: thread {cpu:.2} % of a core, empty channel not decoded {:.1} s (decoders on {:.2} % of the time{}), channel blocks lost {}, audio samples touched {}, from the DMR hint {}",
        d.gated_us.load(Ordering::Relaxed) as f64 / 1e6,
        (100.0 * (1.0 - d.gated_us.load(Ordering::Relaxed) as f64 / 1e6 / secs.max(1e-9))).clamp(0.0, 100.0),
        if d.no_chan_gate.load(Ordering::Relaxed) { ", --no-chan-gate" } else { "" },
        d.dropped.load(Ordering::Relaxed),
        d.touched.load(Ordering::Relaxed),
        d.hint_touched.load(Ordering::Relaxed)
    );
    for c in &r.data {
        println!("digital: data {}: valid {}, failed {}", c.system.name(), c.valid, c.failed);
    }
    if !r.sensor.is_empty() {
        println!("digital: sensor header \"Sensor · {}\"", r.sensor);
    }
    println!(
        "digital: radiosondes: frames {}, discarded as far from the VFO {}; {}",
        r.sonde_frames_total,
        r.sonde_off_frequency,
        match &r.sonde {
            Some(h) => format!("line \"Radiosonde {}{}\", serial {}, last frame {}", h.main_text(), if h.ptu_text().is_empty() { String::new() } else { format!(" · {}", h.ptu_text()) }, h.serial, h.frame_no.map_or("-".into(), |n| n.to_string())),
            None => "no Radiosonde line".to_string(),
        }
    );
    let t = &r.tones.counts;
    println!("digital: tones: events CTCSS {}, DCS {}, 5-tone {}, DTMF {}, 1750 Hz {}", t[0], t[1], t[2], t[3], t[4]);
    let tlm = r.data_count(etere_dsp::data::DataSystem::Tlm).map_or((0, 0), |c| (c.valid, c.failed));
    println!("digital: telemetry 300 Bd: messages {}, not decoded {}", tlm.0, tlm.1);
    println!("#tlmlive;{};{}", tlm.0, tlm.1);
    hf_summary(d, &r.hf, secs);
    crate::engine::sstv::summary(d, secs);
    crate::engine::fax::summary(d);
    d.hfdl.print();
    d.lora.print();
    d.vor.print();
    let mute = d.mute_log.lock().unwrap_or_else(|p| p.into_inner()).clone().unwrap_or_default();
    let mut from: Option<f64> = None;
    let mut n = 0;
    for (t, on) in mute {
        match (on, from) {
            (true, None) => from = Some(t),
            (false, Some(a)) => {
                if n < 40 {
                    println!("  [audio muted by digital] from {a:.3} to {t:.3} s of the stream");
                }
                n += 1;
                from = None;
            }
            _ => {}
        }
    }
    if let Some(a) = from {
        println!("  [audio muted by digital] from {a:.3} s of the stream to the end");
        n += 1;
    }
    println!("digital: audio muted by digital: {n} intervals");
    let n = &r.nx;
    println!(
        "digital: NXDN idle transmissions {}, calls {}, voice frames {}: to the vocoder {}, held back encrypted {}, held back waiting for the declaration {}",
        n.idle, n.calls, n.voice_frames, n.voice_delivered, n.withheld_encrypted, n.withheld_undeclared
    );
    println!("digital: D-STAR {}; transmissions {}", if r.dstar_search { "searched on this channel" } else { "not searched on this channel" }, r.dstar_count);
    println!("#dslive;{};{}", r.dstar_search as u8, r.dstar_count);
    println!("digital: YSF {}; transmissions {}", if r.ysf_search { "searched on this channel" } else { "not searched on this channel" }, r.ysf_count);
    println!("#yslive;{};{}", r.ysf_search as u8, r.ysf_count);
    println!("digital: dPMR {}; transmissions {}", if r.dpmr_search { "searched on this channel" } else { "not searched on this channel" }, r.dpmr_count);
    println!("#dplive;{};{}", r.dpmr_search as u8, r.dpmr_count);
    println!("digital: P25 {}; transmissions {}, control messages {}", if r.p25_search { "searched on this channel" } else { "not searched on this channel" }, r.p25_count.0, r.p25_count.1);
    println!("#p25live;{};{};{}", r.p25_search as u8, r.p25_count.0, r.p25_count.1);
    #[cfg(feature = "tetra-voice")]
    tetra_voice_summary(e, &r);
}

/// TETRA voice: the speech decoder, the frames given to it by verdict, the
/// frames withheld as encrypted, the timeslot choice (feature `tetra-voice`).
#[cfg(feature = "tetra-voice")]
fn tetra_voice_summary(e: &Engine, r: &crate::engine::digital::DigitalReport) {
    use crate::engine::tetra_sdec;
    let t = &e.shared.digital.tetra;
    let path = tetra_sdec::lib_path().map_or("-".to_string(), |p| p.display().to_string());
    let dll = match tetra_sdec::available() {
        Ok(()) => format!("found ({path})"),
        Err(why) => format!("not installed ({why})"),
    };
    let played = t.log.lock().unwrap_or_else(|p| p.into_inner()).as_ref().map_or(0, |l| l.len());
    let choice = t.slot_choice.load(Ordering::Relaxed);
    println!(
        "TETRA voice: voice decoder {dll}; timeslot {}; frames received and played {played}; frames to the voice decoder: declared clear {}, not declared {}, declared encrypted {}; frames held back as encrypted (declared by the network) {}, refused as marked encrypted {}",
        if choice == 0 { "automatic".to_string() } else { choice.to_string() },
        t.to_synth_clear.load(Ordering::Relaxed),
        t.to_synth_undeclared.load(Ordering::Relaxed),
        t.to_synth_encrypted.load(Ordering::Relaxed),
        t.withheld.load(Ordering::Relaxed),
        t.refused_encrypted.load(Ordering::Relaxed)
    );
    let ft = t.first_traffic.load(Ordering::Relaxed);
    if ft != u64::MAX {
        println!("TETRA voice: first traffic slot received in the block ending at {:.3} s", f64::from_bits(ft));
    }
    if choice != 0 && played == 0 {
        println!("TETRA voice: timeslot {choice}: no traffic, no frame played");
    }
    let lines = r.tetra_voice.lines();
    println!(
        "TETRA voice in the tab: {}",
        if lines.is_empty() { "no traffic now".to_string() } else { lines.into_iter().map(|l| l.0).collect::<Vec<_>>().join(" / ") }
    );
}

pub fn listen_test(vfo_hz: f64, centre_hz: Option<f64>, o: &TestOpts, wav: Option<&std::path::Path>) -> ExitCode {
    let centre = centre_hz.unwrap_or(vfo_hz - LO_SHIFT_HZ).max(0.0).round();
    let mode = o.mode.or(bandplan::mode_hint(vfo_hz)).unwrap_or(Mode::Am);
    let bw = o.bw_hz.unwrap_or_else(|| bandplan::lookup(vfo_hz).filter(|b| b.mode == Some(mode)).map_or(mode.default_bandwidth(), |b| b.bw_hz));
    let fixed = o.lna.is_some() || o.vga.is_some();
    println!(
        "Listening test: {:.4} MHz, {} {:.1} kHz, {} s, gains {}, file {}",
        vfo_hz / 1e6,
        crate::config::mode_name(mode),
        bw / 1e3,
        o.seconds,
        if fixed { format!("fixed LNA {} VGA {}", o.lna.unwrap_or(16), o.vga.unwrap_or(20)) } else { "of Auto".into() },
        wav.map_or("not written (no --wav)".into(), |w| w.display().to_string())
    );
    let capture = Arc::new(Mutex::new(Capture::recording(o.seconds + 30.0)));
    // The squelch and the hints apply from the first block (sent after the
    // start, the first blocks' hiss would be heard).
    let mut cmds: Vec<Command> = Vec::new();
    if let Some(level) = o.squelch {
        cmds.push(Command::SquelchAuto(level.is_none()));
        cmds.push(Command::Squelch(Some(level.unwrap_or(-60.0))));
    }
    #[cfg(feature = "tetra-voice")]
    if o.tetra_hint {
        cmds.push(Command::TetraHint);
    }
    if o.dmr_hint {
        cmds.push(Command::DmrHint);
    }
    let e = match start_engine_with(o, centre as u64, o.rate, vfo_hz - centre, mode, bw, capture.clone(), &cmds) {
        Ok(e) => e,
        Err(m) => {
            println!("ERROR: {m}");
            return ExitCode::from(2);
        }
    };
    // Radiosonde frames, tone events and the digital mute, printed below.
    *e.shared.digital.test_log.lock().unwrap_or_else(|p| p.into_inner()) = Some(Vec::new());
    e.shared.digital.hfdl.keep_bursts();
    e.shared.digital.lora.keep_packets(false);
    e.shared.digital.vor.keep_lines();
    *e.shared.digital.mute_log.lock().unwrap_or_else(|p| p.into_inner()) = Some(Vec::new());
    *e.shared.digital.sstv_out.lock().unwrap_or_else(|p| p.into_inner()) = crate::engine::sstv::test_out();
    *crate::applog::CAPTURE.lock().unwrap_or_else(|p| p.into_inner()) = Some(Vec::new());
    println!("device: {}", e.shared.status().description);
    if let Some(level) = o.squelch {
        *e.shared.squelch_log.lock().unwrap_or_else(|p| p.into_inner()) = Some(Vec::new());
        *e.shared.voice_log.lock().unwrap_or_else(|p| p.into_inner()) = Some(Vec::new());
        println!(
            "squelch: {}",
            match level {
                None if mode == Mode::Nfm => "automatic (on the hiss)".to_string(),
                None => "automatic (threshold from the noise beside the channel)".to_string(),
                Some(l) => format!("manual {l:.0} dBFS"),
            }
        );
    }
    #[cfg(feature = "tetra-voice")]
    {
        let t = &e.shared.digital.tetra;
        t.slot_choice.store(o.tetra_slot, Ordering::Relaxed);
        *t.log.lock().unwrap_or_else(|p| p.into_inner()) = Some(Vec::new());
        if o.tetra_slot != 0 {
            println!("TETRA voice: timeslot {} chosen (--tetra-slot)", o.tetra_slot);
        }
        if o.tetra_hint {
            println!("TETRA hint: on (as after a click on a TETRA row of the scan)");
        }
    }
    if o.dmr_hint {
        println!("DMR hint: on (as after a click on a DMR row of the scan)");
    }
    if let Some(n) = o.dab_station {
        match etere_dsp::dab::block_at(vfo_hz) {
            Some(b) => {
                e.shared.dab.choose(Some(crate::engine::dab::Choice { block_hz: b.hz, eid: None, subch: n, sid: None }));
                println!("DAB+ station: sub-channel {n} of block {} chosen (--dab-station)", b.name);
            }
            None => println!("DAB+ station: the VFO is not in a band III block (--dab-station ignored)"),
        }
    }
    if !fixed {
        e.send(Command::AutoStart(AutoRequest { id: 1, hint: Some(mode), gains: true, try_amp: false }));
        let t = Instant::now();
        loop {
            std::thread::sleep(Duration::from_millis(50));
            let r = e.shared.lock_auto().clone();
            if let Some(out) = r.outcome {
                let (g, d) = autologic::gains_label(&out, false);
                println!("{} ({})", g.replace('\n', " / "), d.replace('\n', " "));
                break;
            }
            if t.elapsed() > Duration::from_secs(10) || matches!(r.phase, AutoPhase::Failed) {
                println!("ERROR: Auto did not set the gains");
                e.join();
                return ExitCode::from(1);
            }
        }
        // Only the gains were wanted: the classifier would change nothing
        // here (results are applied by the window), but stop it anyway.
        e.send(Command::AutoCancel);
        std::thread::sleep(Duration::from_millis(200));
    }
    let mut watch_seen = 0usize;
    if !o.watch.is_empty() {
        crate::watchtest::start(&e, &o.watch);
    }
    // Recording starts now: drop what came before.
    let rec_start = {
        let mut c = capture.lock().unwrap_or_else(|p| p.into_inner());
        if let Some(r) = c.record.as_mut() {
            r.clear();
        }
        Instant::now()
    };
    let pos_start = e.shared.stats.file_pos_s.get() as f64;
    let busy0 = (e.shared.stats.busy_ns.load(Ordering::Relaxed), Instant::now());
    let mut recovered = 0u64;
    let mut series: Vec<(f64, f32)> = Vec::new();
    let mut last_print = Instant::now();
    let mut digital_seen = 0u64;
    let mut digital_status = String::new();
    let digital_ns0 = e.shared.digital.busy_ns.load(Ordering::Relaxed);
    println!("digital decoding: {}", o.digital.label());
    if crate::engine::digital::FORCE_SHARED_FRONT.load(Ordering::Relaxed) {
        println!("digital channel: shared slice of the small devices forced (--shared-front)");
    }
    let mut thresholds: Vec<f32> = Vec::new();
    let mut retunes = o.retune_after.clone();
    retunes.sort_by(|a, b| a.0.total_cmp(&b.0));
    let mut retunes = retunes.into_iter().peekable();
    // What the frequency memory holds for the tuned frequency, printed when
    // it changes (the hint and its wait on arrival depend on it).
    let mut mem_hz = vfo_hz;
    let mut mem_seen: Option<String> = None;
    // The satellite follower: (position in the recording, shift) once per
    // second of the recording while it follows.
    let mut follow: Vec<(f64, f32)> = Vec::new();
    let mut follow_sec = f64::NAN;
    let mut titles = crate::rdstest::Titles::default();
    while rec_start.elapsed().as_secs_f64() < o.seconds {
        std::thread::sleep(Duration::from_millis(50));
        {
            let st = &e.shared.stats;
            // The position in the recording; with a live source, the
            // listening time.
            let fp = st.file_pos_s.get() as f64;
            let fp = if fp.is_finite() { fp } else { rec_start.elapsed().as_secs_f64() };
            if fp.floor() != follow_sec {
                follow_sec = fp.floor();
                if st.follow_on.load(Ordering::Relaxed) {
                    follow.push((fp, st.follow_hz.get()));
                }
            }
        }
        if let Some(&(s, hz)) = retunes.peek() {
            if rec_start.elapsed().as_secs_f64() >= s as f64 {
                retunes.next();
                mem_hz = hz;
                e.send(Command::Offset(hz - centre));
                println!(
                    "retune to {:.4} MHz: {:.2} s into the recording, output {:.3} s",
                    hz / 1e6,
                    e.shared.stats.file_pos_s.get(),
                    e.shared.stats.audio_out.load(Ordering::Relaxed) as f64 / AUDIO_RATE as f64
                );
            }
        }
        if mode == Mode::Wfm {
            if let Some(r) = e.shared.rds.lock().unwrap_or_else(|p| p.into_inner()).as_ref() {
                titles.seen(rec_start.elapsed().as_secs_f64(), &r.on_air);
            }
        }
        let t = e.shared.stats.squelch_auto_dbfs.get();
        if t.is_finite() {
            thresholds.push(t);
        }
        if let Some(f) = e.shared.status().failure {
            println!("ERROR of the engine: {}", f.message());
            return ExitCode::from(2);
        }
        note_recovery(&e, &mut recovered, rec_start);
        let mem = e.shared.digital.memory.describe(mem_hz);
        if mem_seen.as_deref() != Some(mem.as_str()) {
            println!("  [memory {:7.2} s into the recording] {:.4} MHz: {mem}", e.shared.stats.file_pos_s.get(), mem_hz / 1e6);
            mem_seen = Some(mem);
        }
        print_digital_events(&e, &mut digital_seen, &mut digital_status);
        print_gsm_lines();
        if !o.watch.is_empty() {
            crate::watchtest::print_new(&e, &mut watch_seen);
        }
        // Time base: audio samples recorded (the RF reading at that moment).
        let n = capture.lock().unwrap_or_else(|p| p.into_inner()).record.as_ref().map_or(0, |r| r.len());
        series.push((n as f64 / AUDIO_RATE as f64, e.shared.stats.snr_db.get()));
        if last_print.elapsed() >= Duration::from_secs(30) {
            last_print = Instant::now();
            println!("  ... {:.0} s", rec_start.elapsed().as_secs_f64());
        }
    }
    print_digital_events(&e, &mut digital_seen, &mut digital_status);
    if !o.watch.is_empty() {
        crate::watchtest::print_new(&e, &mut watch_seen);
        crate::watchtest::summary(&e);
    }
    digital_summary(&e, digital_ns0, rec_start.elapsed().as_secs_f64());
    if !follow.is_empty() {
        for (t, hz) in &follow {
            println!("#follow;{t:.1};{:+.0}", hz);
        }
        println!("follow: active {} s of {:.0} s", follow.len(), rec_start.elapsed().as_secs_f64());
    }
    gsm_summary(&e);
    dab_summary(&e);
    crate::engine::meteor::summary(&e.shared.meteor, rec_start.elapsed().as_secs_f64());
    let stats = &e.shared.stats;
    println!(
        "mean DSP load: {:.2} % of a core",
        (stats.busy_ns.load(Ordering::Relaxed) - busy0.0) as f64 / 1e9 / busy0.1.elapsed().as_secs_f64() * 100.0
    );
    if o.squelch.is_some() {
        let log = e.shared.squelch_log.lock().unwrap_or_else(|p| p.into_inner()).take().unwrap_or_default();
        squelch_summary(&log, pos_start, stats.file_pos_s.get() as f64);
        // Decoded voice played, on the DSP output's timeline (the one of
        // `ETERE_RECORD_WAV`, from the start of reception).
        let voice = e.shared.voice_log.lock().unwrap_or_else(|p| p.into_inner()).take().unwrap_or_default();
        let mut from: Option<u64> = None;
        let mut n = 0;
        for (i, on) in voice {
            match (on, from) {
                (true, None) => from = Some(i),
                (false, Some(a)) => {
                    println!("  [voice played] {:.3} - {:.3} s of the output", a as f64 / AUDIO_RATE as f64, i as f64 / AUDIO_RATE as f64);
                    from = None;
                    n += 1;
                }
                _ => {}
            }
        }
        if let Some(a) = from {
            println!("  [voice played] {:.3} - end s of the output", a as f64 / AUDIO_RATE as f64);
            n += 1;
        }
        println!("decoded voice played: {n} intervals");
        if o.squelch == Some(None) && mode != Mode::Nfm {
            if thresholds.is_empty() {
                println!("automatic squelch: threshold not measured");
            } else {
                thresholds.sort_by(f32::total_cmp);
                println!(
                    "automatic squelch: threshold minimum {:.1}, median {:.1}, maximum {:.1} dBFS ({} readings)",
                    thresholds[0],
                    thresholds[thresholds.len() / 2],
                    thresholds[thresholds.len() - 1],
                    thresholds.len()
                );
            }
        }
    }
    println!(
        "ADC: peak {:.1} dBFS, saturated {:.6}; lost blocks {}",
        stats.adc_peak_dbfs.get(),
        stats.adc_clip_fraction.get(),
        stats.dropped_blocks.load(Ordering::Relaxed)
    );
    if mode == Mode::Wfm {
        let r = e.shared.rds().unwrap_or_default();
        crate::rdstest::print_lines(&r);
        match r.pi {
            Some(pi) => println!(
                "RDS: PI {pi:04X}, PS \"{}\", text \"{}\", valid blocks {} of {}",
                r.ps.unwrap_or_default(),
                r.text,
                r.good_blocks,
                r.total_blocks
            ),
            None => println!("RDS: not locked, valid blocks {} of {}", r.good_blocks, r.total_blocks),
        }
    }
    #[cfg(feature = "tetra-voice")]
    let tetra_log = e.shared.digital.tetra.log.lock().unwrap_or_else(|p| p.into_inner()).take().unwrap_or_default();
    // DAB+ ran: its audio is kept whatever the analysis below says.
    let dab_ran = e.shared.dab.sent.load(Ordering::Relaxed) > 0;
    e.join();
    let audio = capture.lock().unwrap_or_else(|p| p.into_inner()).record.take().unwrap_or_default();
    if let Some(dir) = wav.and_then(|w| w.parent()) {
        let _ = std::fs::create_dir_all(dir);
    }
    #[cfg(feature = "tetra-voice")]
    {
        // Test runs: speech period and burst time of every TETRA frame
        // played, next to the WAV (`<wav>.frames.csv`).
        let log = tetra_log;
        if let (false, Some(wav)) = (log.is_empty(), wav) {
            let mut p = wav.as_os_str().to_owned();
            p.push(".frames.csv");
            let text: String = std::iter::once("period;burst_end_s
".to_string()).chain(log.iter().map(|(k, t)| format!("{k};{t:.6}
"))).collect();
            match std::fs::write(&p, text) {
                Ok(()) => println!("TETRA frames played: {} lines in {}", log.len(), std::path::Path::new(&p).display()),
                Err(err) => println!("TETRA frames not written: {err}"),
            }
        }
    }
    let tx = listen::analyse(&series, &audio, AUDIO_RATE as f64);
    // A recording of noise only is not worth keeping.
    if tx.is_empty() && !dab_ran {
        println!("WAV not written: no transmission, noise only");
    } else if let Some(wav) = wav {
        match std::fs::write(wav, listen::wav_bytes(&audio, AUDIO_RATE)) {
            Ok(()) => println!("WAV written: {} ({:.1} s)", wav.display(), audio.len() as f64 / AUDIO_RATE as f64),
            Err(err) => println!("WAV not written: {err}"),
        }
    }
    println!("transmissions (carrier over {} dB of RF S/N):", listen::UP_DB);
    for x in &tx {
        println!(
            "  start {:6.1} s, duration {:5.1} s, RF S/N {:5.1} dB, audio S/N {:5.1} dB (speech against the pauses with the carrier present), saturated {:.4}%, AGC {} ({})",
            x.start_s,
            x.duration_s,
            x.rf_snr_db,
            x.audio_snr_db,
            x.clipped_fraction * 100.0,
            if x.pumping { "pumping" } else { "steady" },
            x.pumping_detail
        );
    }
    let busy: f64 = tx.iter().map(|x| x.duration_s).sum();
    if tx.is_empty() {
        println!("SUMMARY: no transmission in {:.0} s: silent frequency", o.seconds);
    } else {
        let mut a: Vec<f32> = tx.iter().map(|x| x.audio_snr_db).filter(|v| v.is_finite()).collect();
        a.sort_by(f32::total_cmp);
        let mut r: Vec<f32> = tx.iter().map(|x| x.rf_snr_db).collect();
        r.sort_by(f32::total_cmp);
        println!(
            "SUMMARY: {} transmissions, occupancy {:.0}%, RF S/N median {:.1} dB, audio S/N median {} dB, maximum saturation {:.4}%, AGC pumping in {} of {}",
            tx.len(),
            busy / o.seconds * 100.0,
            r[r.len() / 2],
            a.get(a.len() / 2).map(|v| format!("{v:.1}")).unwrap_or("n/d".into()),
            tx.iter().map(|x| x.clipped_fraction).fold(0.0, f64::max) * 100.0,
            tx.iter().filter(|x| x.pumping).count(),
            tx.len()
        );
    }
    ExitCode::SUCCESS
}

/// Squelch open intervals over [from, to] (s in the recording, or in the
/// stream), from the transitions logged by the DSP thread; the squelch is
/// closed before the first opening.
fn open_intervals(log: &[(f64, bool)], from: f64, to: f64) -> Vec<(f64, f64)> {
    let mut iv = Vec::new();
    let mut start: Option<f64> = None;
    for &(t, open) in log {
        if open {
            start.get_or_insert(t);
        } else if let Some(s) = start.take() {
            iv.push((s, t));
        }
    }
    if let Some(s) = start {
        iv.push((s, to));
    }
    iv.into_iter().filter_map(|(s, e)| (e > from && s < to).then_some((s.max(from), e.min(to)))).collect()
}

fn squelch_summary(log: &[(f64, bool)], from: f64, to: f64) {
    if to.is_nan() || from.is_nan() || to <= from {
        // Live sources: only the transitions (in source time) are known.
        match log.iter().position(|l| l.1) {
            None => println!("squelch: never open (position in the recording not available)"),
            Some(i) => println!(
                "squelch: position in the recording not available; first opening at {:.2} s of the source, {} changes, last state {}",
                log[i].0,
                log.len(),
                if log.last().is_some_and(|l| l.1) { "open" } else { "closed" }
            ),
        }
        return;
    }
    let iv = open_intervals(log, from, to);
    let open: f64 = iv.iter().map(|(s, e)| e - s).sum();
    println!(
        "squelch: open {:.1} % of {:.1} s (from {:.2} to {:.2} s), {} open intervals:",
        open / (to - from) * 100.0,
        to - from,
        from,
        to,
        iv.len()
    );
    for (s, e) in iv.iter().take(50) {
        println!("  open {s:8.3} - {e:8.3} s ({:.3} s)", e - s);
    }
    if iv.len() > 50 {
        println!("  ... {} more intervals", iv.len() - 50);
    }
}

/// `--settle-test <MHz strong> <MHz empty> [--simulate]`: hops the hardware
/// between two centres and measures, block by block, when the spectrum
/// around +1 MHz switches from the strong signal to the empty frequency
/// (and back). Uses the scan settings (20 MS/s, 64 KiB transfers).
pub fn settle_test(strong_hz: f64, empty_hz: f64, simulate: bool, hops: usize) -> ExitCode {
    const OFF: f64 = 1_000_000.0;
    let rate = engine::SCAN_RATE;
    let ca = (strong_hz - OFF).round() as u64;
    let cb = (empty_hz - OFF).round() as u64;
    println!(
        "Settle test: A = {:.3} MHz (strong signal at +1 MHz), B = {:.3} MHz (empty at +1 MHz), {} MS/s, blocks 64 KiB",
        ca as f64 / 1e6,
        cb as f64 / 1e6,
        rate / 1_000_000
    );
    let p = SourceParams { center_hz: ca, rate, lna_db: 16, vga_db: 20, amp: false, bb_filter_hz: 0 };
    let mut src = match Source::open(kind(simulate), &p) {
        Ok((s, d)) => {
            println!("device: {d}");
            s
        }
        Err(e) => {
            println!("ERROR: {e:?}");
            return ExitCode::from(2);
        }
    };
    if let Err(e) = src.set_small_blocks(true) {
        println!("ERROR: {e}");
        return ExitCode::from(2);
    }
    let mut sp = Spectrum::new(2048, Window::BlackmanHarris);
    let mut out = Vec::new();
    let bin = rate as f64 / 2048.0;
    let k0 = 1024 + (OFF / bin).round() as usize;
    // Power around +1 MHz (+-50 kHz) of each block, dBFS.
    let mut level = |iq: &[i8]| -> f32 {
        sp.compute(iq, &mut out);
        let w = (50_000.0 / bin) as usize;
        let p: f64 = out[k0 - w..=k0 + w].iter().map(|&d| 10f64.powf(d as f64 / 10.0)).sum();
        (10.0 * p.log10()) as f32
    };
    // Reference levels after a long settle.
    let mut set_times: Vec<f64> = Vec::new();
    let mut measure = |src: &mut Source, centre: u64, blocks: usize| -> Vec<(u64, f32)> {
        let t = Instant::now();
        src.set_frequency(centre).ok();
        set_times.push(t.elapsed().as_secs_f64() * 1e3);
        let mut v = Vec::new();
        let mut samples = 0u64;
        while v.len() < blocks {
            match src.recv(Duration::from_secs(1)) {
                Ok(b) => {
                    v.push((samples, level(&b)));
                    samples += (b.len() / 2) as u64;
                }
                Err(_) => break,
            }
        }
        v
    };
    let a_ref = measure(&mut src, ca, 60);
    let b_ref = measure(&mut src, cb, 60);
    if a_ref.len() < 4 || b_ref.len() < 4 {
        println!("ERROR: the HackRF sends no samples");
        return ExitCode::from(2);
    }
    let med = |v: &[(u64, f32)]| {
        let mut x: Vec<f32> = v[v.len() / 2..].iter().map(|p| p.1).collect();
        x.sort_by(f32::total_cmp);
        x[x.len() / 2]
    };
    let (la, lb) = (med(&a_ref), med(&b_ref));
    println!("level at +1 MHz: A {la:.1} dBFS, B {lb:.1} dBFS (difference {:.1} dB)", la - lb);
    if (la - lb).abs() < 10.0 {
        println!("ERROR: difference too small to measure; choose a stronger signal");
        return ExitCode::from(1);
    }
    let mid = (la + lb) / 2.0;
    let mut worst = 0u64;
    let mut stale_list = Vec::new();
    for h in 0..hops {
        let (to, target_high) = if h % 2 == 0 { (cb, false) } else { (ca, true) };
        let v = measure(&mut src, to, 30);
        // Samples received before the first block that reads the new level
        // and after which every block does.
        let mut stale = 0u64;
        for (i, &(s, l)) in v.iter().enumerate() {
            let ok = |l: f32| if target_high { l > mid } else { l < mid };
            if ok(l) && v[i..].iter().all(|&(_, l)| ok(l)) {
                stale = s;
                break;
            }
        }
        if h < 4 {
            let lv: Vec<String> = v.iter().take(8).map(|p| format!("{:.0}", p.1)).collect();
            println!("hop {h} towards {}: first blocks (dBFS) {}", if target_high { "A" } else { "B" }, lv.join(" "));
        }
        stale_list.push(stale);
        worst = worst.max(stale);
    }
    stale_list.sort_unstable();
    let ms = |s: u64| s as f64 / rate as f64 * 1e3;
    println!(
        "stale samples after set_frequency over {hops} hops: median {:.1} ms, maximum {:.1} ms (64 KiB block = {:.2} ms)",
        ms(stale_list[stale_list.len() / 2]),
        ms(worst),
        32_768.0 / rate as f64 * 1e3
    );
    println!("values (ms): {:?}", stale_list.iter().map(|&s| (ms(s) * 10.0).round() / 10.0).collect::<Vec<_>>());
    let _ = &mut measure;
    drop(measure);
    let mx = set_times.iter().cloned().fold(0.0, f64::max);
    println!("duration of set_frequency: mean {:.2} ms, maximum {:.2} ms", set_times.iter().sum::<f64>() / set_times.len() as f64, mx);
    ExitCode::SUCCESS
}

/// `--capture-iq <file> (--freq <MHz> | --vfo <MHz>) [--rate] [--lna/--vga] [--seconds]`:
/// raw interleaved i8 IQ at the full rate, plus `<file>.meta` (key=value:
/// centre, rate, gains, VFO, dropped blocks). The RF amplifier stays off.
/// `filter_hz` is the baseband filter (`--filter`, 0 = automatic).
pub fn capture_iq(path: &std::path::Path, centre: u64, vfo_hz: Option<f64>, filter_hz: u32, o: &TestOpts) -> ExitCode {
    use std::io::Write;
    let (lna, vga) = (o.lna.unwrap_or(40), o.vga.unwrap_or(14));
    let p = SourceParams { center_hz: centre, rate: o.rate, lna_db: lna, vga_db: vga, amp: false, bb_filter_hz: filter_hz };
    println!(
        "IQ capture: centre {:.6} MHz, {:.1} MS/s, LNA {lna} VGA {vga}, {} s -> {}",
        centre as f64 / 1e6,
        o.rate as f64 / 1e6,
        o.seconds,
        path.display()
    );
    let mut src = match Source::open(o.kind, &p) {
        Ok((s, d)) => {
            println!("device: {d}");
            s
        }
        Err(e) => {
            println!("ERROR: {e:?}");
            return ExitCode::from(2);
        }
    };
    if let Some(dir) = path.parent() {
        let _ = std::fs::create_dir_all(dir);
    }
    let file = match std::fs::File::create(path) {
        Ok(f) => f,
        Err(e) => {
            println!("ERROR: {e}");
            return ExitCode::from(2);
        }
    };
    // Disk writes happen on their own thread behind a deep queue: a slow
    // write must never hold the receive loop (blocks would be lost).
    let (tx, rx) = std::sync::mpsc::sync_channel::<Vec<u8>>(2048);
    let writer = std::thread::spawn(move || -> Result<(), String> {
        let mut w = std::io::BufWriter::with_capacity(8 << 20, file);
        for buf in rx {
            w.write_all(&buf).map_err(|e| e.to_string())?;
        }
        w.flush().map_err(|e| e.to_string())
    });
    // Let the tuner and gains settle.
    let t = Instant::now();
    while t.elapsed() < Duration::from_millis(400) {
        let _ = src.recv(Duration::from_millis(200));
    }
    let dropped0 = src.dropped();
    let want = (o.seconds * o.rate as f64 * 2.0) as u64;
    let mut written = 0u64;
    // UTC time of the first sample written (ms): arrival of the first block
    // minus its own duration (USB latency of a few ms not removed).
    let mut start_unix_ms: Option<f64> = None;
    while written < want {
        match src.recv(Duration::from_secs(1)) {
            Ok(b) => {
                if start_unix_ms.is_none() {
                    let now = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.as_secs_f64()).unwrap_or(0.0);
                    start_unix_ms = Some((now - b.len() as f64 / 2.0 / o.rate as f64) * 1e3);
                }
                let n = (b.len() as u64).min(want - written) as usize;
                let bytes: Vec<u8> = b[..n].iter().map(|&v| v as u8).collect();
                if tx.send(bytes).is_err() {
                    break;
                }
                written += n as u64;
            }
            Err(e) => {
                println!("ERROR of the source: {e:?}");
                break;
            }
        }
    }
    drop(tx);
    if let Ok(Err(e)) = writer.join() {
        println!("ERROR writing: {e}");
        return ExitCode::from(2);
    }
    let dropped = src.dropped() - dropped0;
    let meta = format!(
        "centre_hz={centre}\nrate={}\nlna={lna}\nvga={vga}\namp=0\nvfo_hz={}\nseconds={:.3}\nbytes={written}\ndropped_blocks={dropped}\nunix_time={}\n",
        o.rate,
        vfo_hz.map(|v| format!("{v:.0}")).unwrap_or_default(),
        written as f64 / 2.0 / o.rate as f64,
        std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.as_secs()).unwrap_or(0)
    );
    let meta = match start_unix_ms {
        Some(ms) => format!("{meta}start_unix_ms={ms:.0}\n"),
        None => meta,
    };
    let meta_path = path.with_extension("meta");
    if let Err(e) = std::fs::write(&meta_path, meta) {
        println!("ERROR: {e}");
        return ExitCode::from(2);
    }
    println!(
        "written {:.1} MB ({:.2} s), lost blocks {dropped}; metadata in {}",
        written as f64 / 1e6,
        written as f64 / 2.0 / o.rate as f64,
        meta_path.display()
    );
    if dropped > 0 {
        println!("WARNING: blocks lost during the capture, the file has gaps");
    }
    ExitCode::SUCCESS
}
