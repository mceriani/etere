//! Test mode `--amp-compare --vfo <MHz> --allow-amp [--rate] [--seconds]`:
//! settles on real stations which receiver setting gives the best audio in
//! the listened channel. Receive only. Repeatedly: Auto's gains, wait for a
//! transmission on the VFO, run the amplifier procedure (safety check,
//! interleaved channel trial; the figures of every look go to the console),
//! then listen in interleaved rounds to each candidate setting (Auto's
//! amplifier-off gains, Auto's amplifier-on gains, the defaults LNA 16 /
//! VGA 20 off and on; amplifier settings only after a passed safety check).
//! The demodulated audio of every segment is measured
//! ([`segment_figure`]) and saved to `listening\` per candidate. The amplifier
//! is off again at the end of every comparison; on any exit the source
//! switches it off.
//!
//! Audio figure: NFM audio is full scale at the reference deviation whatever
//! the RF level (no AGC), so the noise in 300-3000 Hz in the quietest frames
//! of a transmission (pauses of speech, or a bare carrier with its
//! sub-audible tone, which the demodulator's 300 Hz high-pass removes) is the
//! audio signal-to-noise ratio against full deviation: "S/R audio" = minus
//! that noise, in dB.

use std::process::ExitCode;
use std::sync::atomic::Ordering;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use etere_dsp::{Gains, Mode};

use crate::audio::{AudioSink, Capture, AUDIO_RATE};
use crate::bandplan;
use crate::engine::{AutoPhase, AutoRequest, Command, Engine, EngineParams, RunState, FORCE_VERBOSE};
use crate::listen;
use crate::source::{SourceKind, SourceParams};
use crate::tuning::LO_SHIFT_HZ;

pub struct CompareOpts {
    pub simulate: bool,
    pub rate: u32,
    pub seconds: f64,
    pub allow_amp: bool,
    pub centre_hz: Option<f64>,
    pub out_dir: std::path::PathBuf,
    /// `--gain-grid`: the whole amplifier x LNA x VGA grid instead of the
    /// four candidates.
    pub grid: bool,
    /// With `grid`: run Auto first and use its choice as the reference;
    /// the table then shows every point against Auto's choice.
    pub after_auto: bool,
}

fn stamp() -> String {
    let s = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.as_secs()).unwrap_or(0);
    // UTC hh:mm:ss (the report converts to local time).
    format!("{:02}:{:02}:{:02} UTC", (s / 3600) % 24, (s / 60) % 60, s % 60)
}

/// Audio skipped at the start of each segment (setting change, pipeline).
pub const SKIP_S: f64 = 0.5;
/// Analysis frame.
pub const FRAME_S: f64 = 0.02;
/// Quantile of the frame powers taken as the noise (pauses).
pub const NOISE_QUANTILE: f64 = 0.2;
/// A segment counts when the channel S/N read by the receiver was at least
/// this in this fraction of its polls (a transmission throughout).
pub const SEG_MIN_SNR_DB: f32 = 6.0;
pub const SEG_MIN_FRACTION: f64 = 0.8;

/// Figures of one listening segment.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SegFigure {
    /// Noise in 300-3000 Hz in the quietest frames, dB re full deviation.
    pub noise_db: f32,
    /// Loud frames (90th percentile), dB re full deviation.
    pub loud_db: f32,
    /// Median channel S/N read by the receiver (RF figure), dB.
    pub rf_snr_db: f32,
    /// A transmission throughout.
    pub valid: bool,
}

/// Second-order Butterworth low-pass at `fc` (RBJ), applied in place.
fn lowpass(x: &mut [f32], fc: f64, rate: f64) {
    let w = 2.0 * std::f64::consts::PI * fc / rate;
    let (s, c) = w.sin_cos();
    let alpha = s / (2.0 * std::f64::consts::FRAC_1_SQRT_2);
    let a0 = 1.0 + alpha;
    let b0 = (1.0 - c) / 2.0 / a0;
    let b1 = (1.0 - c) / a0;
    let b2 = b0;
    let a1 = -2.0 * c / a0;
    let a2 = (1.0 - alpha) / a0;
    let (mut x1, mut x2, mut y1, mut y2) = (0.0f64, 0.0f64, 0.0f64, 0.0f64);
    for v in x.iter_mut() {
        let x0 = *v as f64;
        let y0 = b0 * x0 + b1 * x1 + b2 * x2 - a1 * y1 - a2 * y2;
        x2 = x1;
        x1 = x0;
        y2 = y1;
        y1 = y0;
        *v = y0 as f32;
    }
}

fn quantile(v: &mut [f32], q: f64) -> f32 {
    if v.is_empty() {
        return f32::NAN;
    }
    v.sort_by(|a, b| a.total_cmp(b));
    v[((v.len() - 1) as f64 * q).round() as usize]
}

/// Figures of one segment: `audio` at `rate` (the demodulator's output,
/// already high-passed at 300 Hz), `snr` the receiver's channel S/N polls.
pub fn segment_figure(audio: &[f32], rate: f64, snr: &[f32]) -> SegFigure {
    let skip = (SKIP_S * rate) as usize;
    let mut x: Vec<f32> = audio.get(skip..).unwrap_or(&[]).to_vec();
    lowpass(&mut x, 3000.0, rate);
    let n = (FRAME_S * rate) as usize;
    // First frame dropped too (filter start).
    let mut p: Vec<f32> = x
        .chunks_exact(n.max(1))
        .skip(1)
        .map(|f| {
            let ms = f.iter().map(|&v| (v as f64) * (v as f64)).sum::<f64>() / f.len() as f64;
            // A full-scale sine reads 0 dB.
            (10.0 * (2.0 * ms).max(1e-20).log10()) as f32
        })
        .collect();
    let noise_db = quantile(&mut p, NOISE_QUANTILE);
    let loud_db = quantile(&mut p, 0.9);
    let mut s: Vec<f32> = snr.iter().copied().filter(|v| v.is_finite()).collect();
    let up = snr.iter().filter(|v| v.is_finite() && **v >= SEG_MIN_SNR_DB).count();
    let valid = !snr.is_empty() && up as f64 >= SEG_MIN_FRACTION * snr.len() as f64 && p.len() >= 10;
    SegFigure { noise_db, loud_db, rf_snr_db: quantile(&mut s, 0.5), valid }
}

/// One listened segment as collected.
struct Segment {
    cand: usize,
    audio: Vec<f32>,
    snr: Vec<f32>,
}

/// Per-candidate summary over the valid rounds (a round counts only when
/// every candidate's segment in it is valid).
pub fn summarize(n_cand: usize, figs: &[(usize, SegFigure)]) -> Vec<Vec<SegFigure>> {
    let mut out = vec![Vec::new(); n_cand];
    if n_cand == 0 {
        return out;
    }
    for round in figs.chunks(n_cand) {
        if round.len() == n_cand && round.iter().all(|(_, f)| f.valid) {
            for &(c, f) in round {
                out[c].push(f);
            }
        }
    }
    out
}

fn median(v: &[f32]) -> f32 {
    let mut w: Vec<f32> = v.iter().copied().filter(|x| x.is_finite()).collect();
    quantile(&mut w, 0.5)
}

fn cand_label(i: usize, g: Gains, amp: bool, n: usize) -> String {
    // Order of the engine's list: Auto off, [Auto on], 16/20 off, [16/20 on].
    let who = match (i, n) {
        (0, _) => "Auto",
        (1, 4) => "Auto",
        _ => "16/20",
    };
    format!("{who} {} (LNA {} VGA {})", if amp { "on" } else { "off" }, g.lna, g.vga)
}

/// Round-by-round audio S/N of each candidate, relative to candidate 0
/// (Auto's amplifier-off gains), and the per-candidate medians.
fn print_table(labels: &[String], per: &[Vec<SegFigure>]) {
    println!("  {:<34} {:>6} {:>10} {:>10} {:>9}  audio S/N per round (dB)", "setting", "rounds", "audio S/N", "loud", "RF S/N");
    for (l, f) in labels.iter().zip(per) {
        let audio: Vec<f32> = f.iter().map(|x| -x.noise_db).collect();
        let loud: Vec<f32> = f.iter().map(|x| x.loud_db).collect();
        let rf: Vec<f32> = f.iter().map(|x| x.rf_snr_db).collect();
        let list: Vec<String> = audio.iter().map(|v| format!("{v:.1}")).collect();
        println!("  {l:<34} {:>6} {:>8.1} dB {:>7.1} dB {:>6.1} dB  {}", f.len(), median(&audio), median(&loud), median(&rf), list.join(" "));
    }
    // Paired differences against candidate 0, round by round (the scatter).
    if let Some(base) = per.first() {
        for (l, f) in labels.iter().zip(per).skip(1) {
            let d: Vec<f32> = base.iter().zip(f).map(|(a, b)| a.noise_db - b.noise_db).collect();
            let r: Vec<f32> = base.iter().zip(f).map(|(a, b)| b.rf_snr_db - a.rf_snr_db).collect();
            let list: Vec<String> = d.iter().map(|v| format!("{v:+.1}")).collect();
            println!("    {l} against {}: audio S/N {:+.1} dB (rounds: {}), RF S/N {:+.1} dB", labels[0], median(&d), list.join(" "), median(&r));
        }
    }
}

pub fn run(vfo_hz: f64, o: &CompareOpts) -> ExitCode {
    if o.grid {
        return run_grid(vfo_hz, o);
    }
    if !o.allow_amp {
        eprintln!("etere: --amp-compare turns the amplifier on (after the safety check): --allow-amp is needed");
        return ExitCode::from(2);
    }
    FORCE_VERBOSE.store(true, Ordering::Relaxed);
    let centre = o.centre_hz.unwrap_or(vfo_hz - LO_SHIFT_HZ).max(0.0).round();
    let hint = bandplan::mode_hint(vfo_hz);
    let mode = hint.unwrap_or(Mode::Nfm);
    let bw = bandplan::lookup(vfo_hz).filter(|b| b.mode == Some(mode)).map_or(mode.default_bandwidth(), |b| b.bw_hz);
    println!(
        "Settings comparison: VFO {:.6} MHz, centre {:.6} MHz, {} MS/s, {:?} {:.1} kHz, {} s, start {}",
        vfo_hz / 1e6,
        centre / 1e6,
        o.rate as f64 / 1e6,
        mode,
        bw / 1e3,
        o.seconds,
        stamp()
    );
    let capture = Arc::new(Mutex::new(Capture::recording(30.0)));
    let params = EngineParams {
        kind: if o.simulate { SourceKind::Simulator } else { SourceKind::HackRf },
        source: SourceParams { center_hz: centre as u64, rate: o.rate, lna_db: 16, vga_db: 20, amp: false, bb_filter_hz: 0 },
        offset: vfo_hz - centre,
        mode,
        bandwidth: bw,
        squelch: None,
        fft_size: 8192,
        fps: 30,
        volume: 1.0,
        digital: crate::engine::digital::DigitalSetting::Off,
        first: [None; crate::engine::FIRST_COMMANDS],
    };
    let e = Engine::start(params, AudioSink::Null(capture.clone()), None);
    let t = Instant::now();
    while e.shared.state() == RunState::Starting && t.elapsed() < Duration::from_secs(15) {
        std::thread::sleep(Duration::from_millis(20));
    }
    if e.shared.state() != RunState::Running {
        println!("ERROR: {}", e.shared.status().failure.map(|f| f.message()).unwrap_or_default());
        e.join();
        return ExitCode::from(2);
    }
    println!("device: {}", e.shared.status().description);
    let t0 = Instant::now();
    let mut id = 0u32;
    let mut done = 0u32;
    let rate = AUDIO_RATE as f64;
    // All comparisons: per role (index in the 4-candidate list), figures.
    let mut all: Vec<Vec<SegFigure>> = vec![Vec::new(); 4];
    let mut all_labels: Vec<String> = vec![String::new(); 4];
    'outer: while t0.elapsed().as_secs_f64() < o.seconds {
        id += 1;
        e.send(Command::AmpCompare(AutoRequest { id, hint, gains: true, try_amp: true }));
        let mut segs: Vec<Segment> = Vec::new();
        let mut seg_seq = 0u32;
        let mut cands: Vec<(Gains, bool)> = Vec::new();
        let mut announced = false;
        let mut printed_text = false;
        loop {
            std::thread::sleep(Duration::from_millis(50));
            if let Some(f) = e.shared.status().failure {
                println!("ERROR of the engine: {}", f.message());
                break 'outer;
            }
            let r = e.shared.lock_auto().clone();
            let snr = e.shared.stats.snr_db.get();
            // Audio: kept only while a candidate is being listened to.
            let taken: Vec<f32> = capture.lock().unwrap_or_else(|p| p.into_inner()).record.as_mut().map(std::mem::take).unwrap_or_default();
            if r.id != id {
                continue;
            }
            if let Some(c) = r.listen_state {
                if cands.is_empty() {
                    cands = r.listen_candidates.clone();
                }
                if r.listen_seq != seg_seq || segs.is_empty() {
                    seg_seq = r.listen_seq;
                    segs.push(Segment { cand: c, audio: Vec::new(), snr: Vec::new() });
                }
                if let Some(s) = segs.last_mut() {
                    s.audio.extend_from_slice(&taken);
                    s.snr.push(snr);
                }
            }
            if !announced && r.outcome.is_some() && r.phase == AutoPhase::Waiting {
                announced = true;
                let (l, v) = r.outcome.map_or((0, 0), |o| (o.gains.lna, o.gains.vga));
                println!("[{:7.1} s] Auto gains LNA {l} VGA {v}; waiting for a transmission on the VFO", t0.elapsed().as_secs_f64());
            }
            if !printed_text {
                if let Some(text) = &r.amp_text {
                    printed_text = true;
                    println!("[{:7.1} s] ({}) RESULT: {text}", t0.elapsed().as_secs_f64(), stamp());
                }
            }
            if r.compare_done || r.phase == AutoPhase::Failed {
                if let Some(m) = &r.message {
                    if r.phase == AutoPhase::Failed {
                        println!("ERROR: {m}");
                    }
                }
                break;
            }
            if t0.elapsed().as_secs_f64() > o.seconds + 60.0 {
                break 'outer;
            }
        }
        if segs.is_empty() || cands.is_empty() {
            continue;
        }
        done += 1;
        let n = cands.len();
        let labels: Vec<String> = cands.iter().enumerate().map(|(i, &(g, a))| cand_label(i, g, a, n)).collect();
        let figs: Vec<(usize, SegFigure)> = segs.iter().map(|s| (s.cand, segment_figure(&s.audio, rate, &s.snr))).collect();
        // Segments come in rounds of n (rotated order): regroup by round.
        let per = summarize(n, &figs);
        let valid_rounds = per.first().map_or(0, |v| v.len());
        println!("  comparison {done}: {} valid rounds of {} (transmission present in all the segments of the round)", valid_rounds, segs.len() / n);
        print_table(&labels, &per);
        // The total pairs rounds across comparisons: only full lists.
        if n == 4 {
            for (i, f) in per.iter().enumerate() {
                all[i].extend_from_slice(f);
                all_labels[i] = labels[i].clone();
            }
        }
        let base = format!("{:.6}_{}_c{done}", vfo_hz / 1e6, std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.as_secs()).unwrap_or(0));
        let _ = std::fs::create_dir_all(&o.out_dir);
        for (i, l) in labels.iter().enumerate() {
            let a: Vec<f32> = segs.iter().filter(|s| s.cand == i).flat_map(|s| s.audio.iter().copied()).collect();
            if a.is_empty() {
                continue;
            }
            let tag = l.split(" (").next().unwrap_or("x").replace(['/', ' '], "_");
            let path = o.out_dir.join(format!("{base}_{tag}.wav"));
            match std::fs::write(&path, listen::wav_bytes(&a, AUDIO_RATE)) {
                Ok(()) => println!("  audio {l}: {} ({:.1} s)", path.display(), a.len() as f64 / rate),
                Err(err) => println!("  audio {l} not written: {err}"),
            }
        }
    }
    println!("comparisons completed: {done}; end {}", stamp());
    if all.iter().any(|v| !v.is_empty()) {
        println!("TOTAL (valid rounds of all the comparisons; Auto gains of the last comparison):");
        print_table(&all_labels, &all);
    }
    e.send(Command::Stop);
    e.join();
    ExitCode::SUCCESS
}

/// One grid point as listened.
struct GridSeg {
    seq: u32,
    gains: Gains,
    amp: bool,
    audio: Vec<f32>,
    /// Channel level the squelch compares (polled), dBFS.
    levels: Vec<f32>,
}

/// The user's squelch threshold (their settings file), dBFS.
const USER_SQUELCH_DBFS: f32 = -55.0;
/// Polls skipped at the start of a segment (0.5 s).
const LEVEL_SKIP: usize = 10;

/// Fraction of the segment's level polls under the squelch threshold
/// (audio muted there), and their median level.
fn squelch_fraction(levels: &[f32]) -> (f32, f32) {
    let l: Vec<f32> = levels.iter().skip(LEVEL_SKIP).copied().filter(|v| v.is_finite()).collect();
    if l.is_empty() {
        return (f32::NAN, f32::NAN);
    }
    let shut = l.iter().filter(|&&v| v < USER_SQUELCH_DBFS).count() as f32 / l.len() as f32;
    (shut, median(&l))
}

/// One raw line per segment (written as soon as the segment ends).
fn grid_csv_line(s: &GridSeg, rf: &[crate::engine::ListenRf], rate: f64) -> String {
    let f = segment_figure(&s.audio, rate, &[99.0]);
    let r = rf.iter().find(|x| x.seq == s.seq);
    let (shut, lvl) = squelch_fraction(&s.levels);
    format!(
        "{},{},{},{},{:.2},{:.2},{:.2},{:.3e},{:.1},{:.1},{:.3},{:.1}\n",
        s.seq,
        u8::from(s.amp),
        s.gains.lna,
        s.gains.vga,
        -f.noise_db,
        r.map_or(f32::NAN, |r| r.snr_db),
        r.map_or(f32::NAN, |r| r.noise_lsb),
        r.map_or(f32::NAN, |r| r.clip_fraction),
        r.map_or(f32::NAN, |r| r.peak_dbfs),
        r.map_or(f32::NAN, |r| r.channel_dbfs),
        shut,
        lvl
    )
}

fn append_csv(path: &std::path::Path, line: &str) {
    use std::io::Write;
    if let Ok(mut f) = std::fs::OpenOptions::new().create(true).append(true).open(path) {
        let _ = f.write_all(line.as_bytes());
    }
}

/// Linear interpolation of the reference readings (order index, value) at
/// position `i`: drift of the station between the reference visits.
pub fn ref_at(refs: &[(usize, f32)], i: usize) -> f32 {
    let before = refs.iter().rev().find(|r| r.0 <= i);
    let after = refs.iter().find(|r| r.0 >= i);
    match (before, after) {
        (Some(a), Some(b)) if b.0 > a.0 => a.1 + (b.1 - a.1) * (i - a.0) as f32 / (b.0 - a.0) as f32,
        (Some(a), _) => a.1,
        (None, Some(b)) => b.1,
        (None, None) => f32::NAN,
    }
}

fn start_engine(vfo_hz: f64, o: &CompareOpts, capture: Arc<Mutex<Capture>>) -> Option<(Engine, Option<Mode>)> {
    let centre = o.centre_hz.unwrap_or(vfo_hz - LO_SHIFT_HZ).max(0.0).round();
    let hint = bandplan::mode_hint(vfo_hz);
    let mode = hint.unwrap_or(Mode::Nfm);
    let bw = bandplan::lookup(vfo_hz).filter(|b| b.mode == Some(mode)).map_or(mode.default_bandwidth(), |b| b.bw_hz);
    println!(
        "VFO {:.6} MHz, centre {:.6} MHz, {} MS/s, {:?} {:.1} kHz, {} s, start {}",
        vfo_hz / 1e6,
        centre / 1e6,
        o.rate as f64 / 1e6,
        mode,
        bw / 1e3,
        o.seconds,
        stamp()
    );
    let params = EngineParams {
        kind: if o.simulate { SourceKind::Simulator } else { SourceKind::HackRf },
        source: SourceParams { center_hz: centre as u64, rate: o.rate, lna_db: 16, vga_db: 20, amp: false, bb_filter_hz: 0 },
        offset: vfo_hz - centre,
        mode,
        bandwidth: bw,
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
        println!("ERROR: {}", e.shared.status().failure.map(|f| f.message()).unwrap_or_default());
        e.join();
        return None;
    }
    println!("device: {}", e.shared.status().description);
    Some((e, hint))
}

/// `--gain-grid`: listens to every point of the grid (see
/// `engine::auto::grid_blocks`) and prints, per point, the audio figure and
/// the channel readings, both corrected for the station's drift with the
/// reference setting revisited between the points.
fn run_grid(vfo_hz: f64, o: &CompareOpts) -> ExitCode {
    if !o.allow_amp {
        eprintln!("etere: --gain-grid turns the amplifier on (after the safety check): --allow-amp is needed");
        return ExitCode::from(2);
    }
    FORCE_VERBOSE.store(true, Ordering::Relaxed);
    println!("Gain grid");
    let capture = Arc::new(Mutex::new(Capture::recording(30.0)));
    let Some((e, hint)) = start_engine(vfo_hz, o, capture.clone()) else { return ExitCode::from(2) };
    let rate = AUDIO_RATE as f64;
    let t0 = Instant::now();
    let mut id = 0u32;
    let mut acc = GridAcc::default();
    let _ = std::fs::create_dir_all(&o.out_dir);
    let csv = o.out_dir.join(format!("grid_{:.4}_{}.csv", vfo_hz / 1e6, std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.as_secs()).unwrap_or(0)));
    append_csv(&csv, "seq,amp,lna,vga,audio_db,channel_snr_db,noise_lsb,saturated,peak_dbfs,channel_dbfs,muted_at_-55,level_dbfs\n");
    println!("raw points: {}", csv.display());
    while t0.elapsed().as_secs_f64() < o.seconds {
        id += 1;
        if o.after_auto {
            // Auto as the user runs it, from the defaults (LNA 16 / VGA 20,
            // amplifier off), then the grid around its choice.
            e.send(Command::Lna(16));
            e.send(Command::Vga(20));
            e.send(Command::Amp(false));
            std::thread::sleep(Duration::from_millis(300));
            e.send(Command::AutoStart(AutoRequest { id, hint, gains: true, try_amp: true }));
            let ta = Instant::now();
            let mut last_prog = None;
            let choice = loop {
                std::thread::sleep(Duration::from_millis(100));
                let r = e.shared.lock_auto().clone();
                if r.id != id {
                    continue;
                }
                if r.search_progress != last_prog {
                    last_prog = r.search_progress;
                    if let Some(p) = last_prog {
                        println!("[{:7.1} s] Auto: {}", t0.elapsed().as_secs_f64(), crate::autologic::search_status(0, Some(p)).replace('\n', " "));
                    }
                }
                if let (Some(o), Some((t, d))) = (r.outcome, &r.search_text) {
                    println!("[{:7.1} s] AUTO ({:.1} s): {}", t0.elapsed().as_secs_f64(), ta.elapsed().as_secs_f64(), t.replace('\n', " | "));
                    println!("  amplifier: {}", r.amp_text.clone().unwrap_or_default());
                    println!("  {}", d.replace('\n', "\n  "));
                    break Some((o.gains, r.amp_on.unwrap_or(false)));
                }
                if r.phase == AutoPhase::Failed || ta.elapsed().as_secs_f64() > 1800.0 {
                    println!("Auto not concluded: {}", r.message.unwrap_or_default());
                    break None;
                }
            };
            e.send(Command::AutoCancel);
            std::thread::sleep(Duration::from_millis(300));
            let Some((g, a)) = choice else { break };
            id += 1;
            acc = GridAcc::default();
            e.send(Command::GainGridFrom(AutoRequest { id, hint, gains: true, try_amp: true }, g, a));
        } else {
            e.send(Command::GainGrid(AutoRequest { id, hint, gains: true, try_amp: true }));
        }
        let mut segs: Vec<GridSeg> = Vec::new();
        let mut rf: Vec<crate::engine::ListenRf> = Vec::new();
        let mut texts = 0usize;
        let mut last_text: Option<String> = None;
        let mut failed = false;
        loop {
            std::thread::sleep(Duration::from_millis(50));
            if let Some(f) = e.shared.status().failure {
                println!("ERROR of the engine: {}", f.message());
                failed = true;
                break;
            }
            let r = e.shared.lock_auto().clone();
            let taken: Vec<f32> = capture.lock().unwrap_or_else(|p| p.into_inner()).record.as_mut().map(std::mem::take).unwrap_or_default();
            if r.id != id {
                continue;
            }
            if r.amp_text != last_text {
                if let Some(t) = &r.amp_text {
                    texts += 1;
                    println!("[{:7.1} s] block {texts}: {t}", t0.elapsed().as_secs_f64());
                }
                last_text = r.amp_text.clone();
            }
            if let Some(c) = r.listen_state {
                if segs.last().is_none_or(|s| s.seq != r.listen_seq) {
                    let (g, a) = r.listen_candidates.get(c).copied().unwrap_or((Gains { lna: 0, vga: 0 }, false));
                    if let Some(prev) = segs.last() {
                        append_csv(&csv, &grid_csv_line(prev, &r.listen_rf, rate));
                    }
                    segs.push(GridSeg { seq: r.listen_seq, gains: g, amp: a, audio: Vec::new(), levels: Vec::new() });
                }
                if let Some(s) = segs.last_mut() {
                    s.audio.extend_from_slice(&taken);
                    s.levels.push(e.shared.stats.level_dbfs.get());
                }
            }
            rf = r.listen_rf.clone();
            if r.compare_done || r.phase == AutoPhase::Failed {
                if r.phase == AutoPhase::Failed {
                    println!("ERROR: {}", r.message.clone().unwrap_or_default());
                    failed = true;
                }
                break;
            }
            if t0.elapsed().as_secs_f64() > o.seconds + 600.0 {
                failed = true;
                break;
            }
        }
        if segs.is_empty() {
            break;
        }
        if let Some(last) = segs.last() {
            append_csv(&csv, &grid_csv_line(last, &rf, rate));
        }
        let before = acc.dropped;
        accumulate_grid(&mut acc, &segs, &rf, rate);
        println!("[{:7.1} s] grid {id} finished: points discarded {} (station absent)", t0.elapsed().as_secs_f64(), acc.dropped - before);
        if o.after_auto {
            println!("TABLE AFTER AUTO (reference = choice of Auto):");
            report_grid(&mut acc);
        }
        if failed {
            break;
        }
    }
    if o.after_auto {
        println!("end {}", stamp());
        e.send(Command::Stop);
        e.join();
        return ExitCode::SUCCESS;
    }
    report_grid(&mut acc);
    println!("end {}", stamp());
    e.send(Command::Stop);
    e.join();
    ExitCode::SUCCESS
}

/// Grid points accumulated over several passes of the grid: per setting,
/// the audio figure and the channel S/N relative to the interpolated
/// reference, and the last converter readings.
/// Per setting: gains, amplifier, audio and channel differences, LSB,
/// clipped fraction, channel level.
/// Setting, fractions under the squelch threshold, levels.
type SquelchPoint = ((Gains, bool), Vec<f32>, Vec<f32>);

type GridPoint = (Gains, bool, Vec<f32>, Vec<f32>, f32, f32, f32);

#[derive(Default)]
struct GridAcc {
    pts: Vec<GridPoint>,
    refs_audio: Vec<f32>,
    refs_snr: Vec<f32>,
    ref_steps_audio: Vec<f32>,
    ref_steps_snr: Vec<f32>,
    reference: Option<(Gains, bool)>,
    dropped: usize,
    /// Per setting (the reference included): fraction of the polls under
    /// the user's squelch threshold, and the level, while the station was
    /// present at the reference visits around it.
    squelch: Vec<SquelchPoint>,
}

/// A reference visit counts as "station present" at this channel S/N.
const GRID_PRESENT_SNR_DB: f32 = 6.0;

fn accumulate_grid(acc: &mut GridAcc, segs: &[GridSeg], rf: &[crate::engine::ListenRf], rate: f64) {
    let reference = (segs[0].gains, segs[0].amp);
    acc.reference = Some(reference);
    let rows: Vec<(f32, f32, f32, f32, f32)> = segs
        .iter()
        .map(|s| {
            let f = segment_figure(&s.audio, rate, &[99.0]);
            let r = rf.iter().find(|x| x.seq == s.seq);
            (-f.noise_db, r.map_or(f32::NAN, |r| r.snr_db), r.map_or(f32::NAN, |r| r.noise_lsb), r.map_or(f32::NAN, |r| r.clip_fraction), r.map_or(f32::NAN, |r| r.channel_dbfs))
        })
        .collect();
    let is_ref = |i: usize| (segs[i].gains, segs[i].amp) == reference;
    let present = |i: usize| rows[i].1.is_finite() && rows[i].1 >= GRID_PRESENT_SNR_DB;
    let refs_a: Vec<(usize, f32)> = (0..segs.len()).filter(|&i| is_ref(i) && present(i)).map(|i| (i, rows[i].0)).collect();
    let refs_s: Vec<(usize, f32)> = (0..segs.len()).filter(|&i| is_ref(i) && present(i)).map(|i| (i, rows[i].1)).collect();
    acc.refs_audio.extend(refs_a.iter().map(|r| r.1));
    acc.refs_snr.extend(refs_s.iter().map(|r| r.1));
    // Scatter: consecutive present reference visits.
    let all_refs: Vec<usize> = (0..segs.len()).filter(|&i| is_ref(i)).collect();
    for w in all_refs.windows(2) {
        if present(w[0]) && present(w[1]) {
            acc.ref_steps_audio.push((rows[w[1]].0 - rows[w[0]].0).abs());
            acc.ref_steps_snr.push((rows[w[1]].1 - rows[w[0]].1).abs());
        }
    }
    for i in 0..segs.len() {
        if is_ref(i) {
            if present(i) {
                let (shut, lvl) = squelch_fraction(&segs[i].levels);
                match acc.squelch.iter_mut().find(|q| q.0 == reference) {
                    Some(q) => {
                        q.1.push(shut);
                        q.2.push(lvl);
                    }
                    None => acc.squelch.push((reference, vec![shut], vec![lvl])),
                }
            }
            continue;
        }
        // Valid only between two reference visits that both saw the station.
        let before = all_refs.iter().rev().find(|&&r| r < i);
        let after = all_refs.iter().find(|&&r| r > i);
        let ok = matches!((before, after), (Some(&a), Some(&b)) if present(a) && present(b));
        if !ok {
            acc.dropped += 1;
            continue;
        }
        let (shut, lvl) = squelch_fraction(&segs[i].levels);
        let key = (segs[i].gains, segs[i].amp);
        match acc.squelch.iter_mut().find(|q| q.0 == key) {
            Some(q) => {
                q.1.push(shut);
                q.2.push(lvl);
            }
            None => acc.squelch.push((key, vec![shut], vec![lvl])),
        }
        let da = rows[i].0 - ref_at(&refs_a, i);
        let ds = rows[i].1 - ref_at(&refs_s, i);
        let (g, amp) = (segs[i].gains, segs[i].amp);
        match acc.pts.iter_mut().find(|p| p.0 == g && p.1 == amp) {
            Some(p) => {
                p.2.push(da);
                p.3.push(ds);
                p.4 = rows[i].2;
                p.5 = rows[i].3;
                p.6 = rows[i].4;
            }
            None => acc.pts.push((g, amp, vec![da], vec![ds], rows[i].2, rows[i].3, rows[i].4)),
        }
    }
}

fn report_grid(acc: &mut GridAcc) {
    let Some(reference) = acc.reference else { return };
    // The settings the user compares by ear, side by side.
    println!("  direct comparison (against the reference; squelch at {USER_SQUELCH_DBFS:.0} dBFS):");
    println!("    setting                   audio S/N  channel S/N muted at -55 level dBFS   saturated");
    let named: [(&str, Gains, bool); 7] = [
        ("earlier Auto 40/0 off", Gains { lna: 40, vga: 0 }, false),
        ("earlier Auto 40/4 off", Gains { lna: 40, vga: 4 }, false),
        ("earlier Auto 40/8 off", Gains { lna: 40, vga: 8 }, false),
        ("defaults 16/20 off", Gains { lna: 16, vga: 20 }, false),
        ("defaults 16/20 on", Gains { lna: 16, vga: 20 }, true),
        ("32/4 on", Gains { lna: 32, vga: 4 }, true),
        ("reference", reference.0, reference.1),
    ];
    for (name, g, a) in named {
        let p = acc.pts.iter().find(|p| p.0 == g && p.1 == a);
        let q = acc.squelch.iter().find(|q| q.0 == (g, a));
        let (da, ds, clip) = if (g, a) == reference { (0.0, 0.0, f32::NAN) } else { p.map_or((f32::NAN, f32::NAN, f32::NAN), |p| (median(&p.2), median(&p.3), p.5)) };
        println!(
            "    {name:<25} {da:>+7.1} dB {ds:>+8.1} dB {:>9.0}% {:>11.1} {clip:>10.1e}",
            q.map_or(f32::NAN, |q| median(&q.1) * 100.0),
            q.map_or(f32::NAN, |q| median(&q.2))
        );
    }
    let (ma, ms) = (median(&acc.refs_audio), median(&acc.refs_snr));
    println!(
        "reference LNA {} VGA {} amp {}: {} visits with the station present, audio S/N median {ma:.1} dB, channel S/N median {ms:.1} dB; points discarded (station absent) {}",
        reference.0.lna,
        reference.0.vga,
        reference.1,
        acc.refs_audio.len(),
        acc.dropped
    );
    println!(
        "  spread between consecutive visits of the reference: audio median {:.2} dB (90%: {:.2}), channel median {:.2} dB (90%: {:.2})",
        median(&acc.ref_steps_audio),
        quantile(&mut acc.ref_steps_audio.clone(), 0.9),
        median(&acc.ref_steps_snr),
        quantile(&mut acc.ref_steps_snr.clone(), 0.9)
    );
    acc.pts.sort_by_key(|p| (p.1, p.0.lna, p.0.vga));
    println!("  amp LNA VGA  meas.   audio S/N  (ref.)  chan. S/N   (ref.)  noise LSB   saturated channel dBFS");
    for p in &acc.pts {
        let (da, ds) = (median(&p.2), median(&p.3));
        println!(
            "  {:>3} {:>3} {:>3}  {:>5}  {:>7.1} dB {:>+6.1}  {:>7.1} dB {:>+6.1}  {:>8.2}  {:>8.1e}  {:>8.1}",
            if p.1 { "on" } else { "off" },
            p.0.lna,
            p.0.vga,
            p.2.len(),
            ma + da,
            da,
            ms + ds,
            ds,
            p.4,
            p.5,
            p.6
        );
    }
    for (what, k) in [("audio S/N against the reference (dB)", 2usize), ("channel S/N against the reference (dB)", 3)] {
        println!("  {what}, rows amp/LNA, columns VGA 0..60:");
        for amp in [false, true] {
            for lna in (0..=40u8).step_by(8) {
                let mut line = format!("    {:>3} {:>2}:", if amp { "on" } else { "off" }, lna);
                for vga in (0..=60u8).step_by(4) {
                    let v = acc.pts.iter().find(|p| p.1 == amp && p.0.lna == lna && p.0.vga == vga).map_or(f32::NAN, |p| median(if k == 2 { &p.2 } else { &p.3 }));
                    line.push_str(&format!(" {v:>5.1}"));
                }
                println!("{line}");
            }
        }
    }
    if let Some(best) = acc.pts.iter().max_by(|a, b| median(&a.2).total_cmp(&median(&b.2))) {
        println!("  best (audio): amp {} LNA {} VGA {}: {:+.1} dB over the reference", best.1, best.0.lna, best.0.vga, median(&best.2));
    }
    if let Some(best) = acc.pts.iter().max_by(|a, b| median(&a.3).total_cmp(&median(&b.3))) {
        println!("  best (channel): amp {} LNA {} VGA {}: {:+.1} dB over the reference", best.1, best.0.lna, best.0.vga, median(&best.3));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tone_plus_noise(rate: f64, secs: f64, noise: f32) -> Vec<f32> {
        let mut s = 12345u32;
        (0..(rate * secs) as usize)
            .map(|i| {
                s = s.wrapping_mul(1_103_515_245).wrapping_add(12345);
                let r = ((s >> 8) as f32 / (1u32 << 24) as f32 - 0.5) * 2.0;
                // A 1 kHz tone on for 0.2 s every 0.5 s (speech-like).
                let t = i as f64 / rate;
                let on = (t % 0.5) < 0.2;
                (if on { 0.5 * (2.0 * std::f64::consts::PI * 1000.0 * t).sin() as f32 } else { 0.0 }) + noise * r
            })
            .collect()
    }

    #[test]
    fn reference_interpolates_drift() {
        let refs = [(0usize, 10.0f32), (4, 14.0)];
        assert_eq!(ref_at(&refs, 2), 12.0);
        assert_eq!(ref_at(&refs, 6), 14.0);
        assert!(ref_at(&[], 1).is_nan());
    }

    #[test]
    fn quieter_noise_reads_as_better_audio() {
        let rate = 48_000.0;
        let snr = vec![20.0; 30];
        let a = segment_figure(&tone_plus_noise(rate, 1.5, 0.01), rate, &snr);
        let b = segment_figure(&tone_plus_noise(rate, 1.5, 0.02), rate, &snr);
        assert!(a.valid && b.valid);
        // Twice the noise amplitude: 6 dB more noise in the pauses.
        assert!((b.noise_db - a.noise_db - 6.0).abs() < 1.0, "{a:?} {b:?}");
        // The loud frames are the tone (about -6 dB re full scale).
        assert!((a.loud_db + 6.0).abs() < 1.5, "{a:?}");
    }

    #[test]
    fn segment_without_transmission_is_not_counted() {
        let rate = 48_000.0;
        let mut snr = vec![20.0; 10];
        snr.extend(vec![2.0; 10]);
        assert!(!segment_figure(&tone_plus_noise(rate, 1.5, 0.01), rate, &snr).valid);
        let f = SegFigure { noise_db: -30.0, loud_db: -6.0, rf_snr_db: 20.0, valid: true };
        let bad = SegFigure { valid: false, ..f };
        // Two rounds of two candidates; the second has an invalid segment.
        let per = summarize(2, &[(0, f), (1, f), (1, f), (0, bad)]);
        assert_eq!(per[0].len(), 1);
        assert_eq!(per[1].len(), 1);
    }
}
