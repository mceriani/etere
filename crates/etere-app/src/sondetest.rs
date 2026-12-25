//! `--sonde-test`: RS41 radiosondes in an IQ recording (phase 1, command
//! line only), the synthetic measurements and the noise check.
//!
//! `etere --sonde-test --iq-file <f.iq> [--vfo MHz] [--seconds N]`
//! `etere --sonde-test --noise <s> --rate <MS/s>`
//! `etere --sonde-test --synth <snr|errors|bad|all> [--rates 2/8/12.5/20] [--frames N]`

use etere_dsp::sonde::calib::{self, CalStatus};
use etere_dsp::sonde::frame::{block_name, Check, RsOutcome};
use etere_dsp::sonde::search::{BandSearch, Candidate};
use etere_dsp::sonde::synth::{air_bits, Flight, Modulator, Rng};
use etere_dsp::sonde::demod::Params;
use etere_dsp::sonde::{Rs41Receiver, SondeFrame};
use etere_dsp::{Complex32, Ddc};
use std::io::Read;
use std::path::PathBuf;
use std::process::ExitCode;
use std::time::Instant;

/// Rate of the narrow slice handed to the receiver.
const SLICE_RATE: f64 = 50_000.0;
/// Window of the band search (s): candidates are collected per window.
const SEARCH_WINDOW_S: f64 = 10.0;
/// Candidates nearer than this (Hz) are one emission.
const MERGE_HZ: f64 = 6_000.0;

#[derive(Default)]
struct Opts {
    iq: Option<PathBuf>,
    vfo_hz: Option<f64>,
    seconds: Option<f64>,
    noise_s: Option<f64>,
    rate: Option<f64>,
    synth: Option<String>,
    rates: Option<Vec<f64>>,
    frames: Option<usize>,
    snr: Option<f64>,
    params: Params,
    debug: bool,
}

fn parse(args: &[String]) -> Result<Opts, String> {
    let mut o = Opts::default();
    let mut it = args.iter();
    let num = |v: &str, name: &str| v.replace(',', ".").parse::<f64>().map_err(|_| format!("{name}: invalid value: {v}"));
    while let Some(a) = it.next() {
        let mut value = |name: &str| it.next().cloned().ok_or_else(|| format!("{name}: missing value"));
        match a.as_str() {
            "--sonde-test" | "--no-log" => {}
            "--iq-file" => o.iq = Some(PathBuf::from(value("--iq-file")?)),
            "--vfo" => o.vfo_hz = Some(num(&value("--vfo")?, "--vfo")? * 1e6),
            "--seconds" => o.seconds = Some(num(&value("--seconds")?, "--seconds")?),
            "--noise" => o.noise_s = Some(num(&value("--noise")?, "--noise")?),
            "--rate" => o.rate = Some(num(&value("--rate")?, "--rate")? * 1e6),
            "--synth" => o.synth = Some(value("--synth")?),
            "--rates" => {
                let v = value("--rates")?;
                o.rates = Some(v.split('/').map(|x| num(x, "--rates").map(|r| r * 1e6)).collect::<Result<_, _>>()?);
            }
            "--frames" => o.frames = Some(num(&value("--frames")?, "--frames")? as usize),
            "--snr" => o.snr = Some(num(&value("--snr")?, "--snr")?),
            "--param" => {
                let v = value("--param")?;
                let (k, x) = v.split_once('=').ok_or_else(|| format!("--param: {v} (name=value)"))?;
                o.params.set(k, num(x, "--param")?)?;
            }
            "--debug" => o.debug = true,
            other => return Err(format!("invalid option with --sonde-test: {other}")),
        }
    }
    if o.iq.is_none() && o.noise_s.is_none() && o.synth.is_none() {
        return Err("--sonde-test wants --iq-file <file.iq>, --noise <s> --rate <MS/s> or --synth <snr|errors|bad|all>".into());
    }
    Ok(o)
}

pub fn run(args: &[String]) -> ExitCode {
    let o = match parse(args) {
        Ok(o) => o,
        Err(e) => {
            eprintln!("etere: {e}");
            return ExitCode::from(2);
        }
    };
    let r = if let Some(c) = o.synth.clone() {
        run_synth(&o, &c)
    } else if let Some(s) = o.noise_s {
        run_noise(&o, s)
    } else {
        run_iq(&o)
    };
    match r {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            println!("ERROR: {e}");
            ExitCode::from(2)
        }
    }
}

fn meta_value(meta: &str, key: &str) -> Option<f64> {
    meta.lines().find_map(|l| l.strip_prefix(key)?.strip_prefix('=')?.trim().parse().ok())
}

/// A source of interleaved i8 IQ, restartable (one pass per call of `open`).
trait Source {
    fn open(&mut self) -> Result<(), String>;
    /// Fills `buf` (even length); 0 at the end.
    fn read(&mut self, buf: &mut [i8]) -> Result<usize, String>;
}

struct FileSource {
    path: PathBuf,
    limit: u64,
    done: u64,
    f: Option<std::fs::File>,
    bytes: Vec<u8>,
}

impl Source for FileSource {
    fn open(&mut self) -> Result<(), String> {
        self.f = Some(std::fs::File::open(&self.path).map_err(|e| format!("{}: {e}", self.path.display()))?);
        self.done = 0;
        Ok(())
    }
    fn read(&mut self, buf: &mut [i8]) -> Result<usize, String> {
        let want = ((self.limit - self.done) as usize).min(buf.len()) & !1;
        if want == 0 {
            return Ok(0);
        }
        self.bytes.resize(want, 0);
        let f = self.f.as_mut().ok_or("file not open")?;
        let mut got = 0;
        while got < want {
            let n = f.read(&mut self.bytes[got..want]).map_err(|e| e.to_string())?;
            if n == 0 {
                break;
            }
            got += n;
        }
        let got = got & !1;
        for (d, &s) in buf.iter_mut().zip(&self.bytes[..got]) {
            *d = s as i8;
        }
        self.done += got as u64;
        Ok(got)
    }
}

/// Gaussian noise, `rms` counts per component.
struct NoiseSource {
    seed: u64,
    rng: Rng,
    total: u64,
    done: u64,
    rms: f64,
}

impl Source for NoiseSource {
    fn open(&mut self) -> Result<(), String> {
        self.rng = Rng(self.seed);
        self.done = 0;
        Ok(())
    }
    fn read(&mut self, buf: &mut [i8]) -> Result<usize, String> {
        let n = ((self.total - self.done) as usize).min(buf.len() / 2);
        for v in buf[..2 * n].as_chunks_mut::<2>().0 {
            let (a, b) = self.rng.gauss();
            v[0] = (a * self.rms).round().clamp(-128.0, 127.0) as i8;
            v[1] = (b * self.rms).round().clamp(-128.0, 127.0) as i8;
        }
        self.done += n as u64;
        Ok(2 * n)
    }
}

/// DDC + receiver for one frequency, with their costs.
struct Chain {
    offset_hz: f64,
    ddc: Ddc,
    rx: Rs41Receiver,
    slice: Vec<Complex32>,
    cpu_ddc: f64,
    cpu_rx: f64,
    wall_ddc: f64,
    wall_rx: f64,
    frames: Vec<SondeFrame>,
}

impl Chain {
    fn new(rate: f64, offset_hz: f64, params: Params, debug: bool) -> Self {
        let ddc = Ddc::new(rate, SLICE_RATE, offset_hz);
        let r = ddc.output_rate();
        let mut rx = Rs41Receiver::with_params(r, params);
        if debug {
            rx.trace = Some(Vec::new());
        }
        Chain { offset_hz, ddc, rx, slice: Vec::with_capacity(1 << 14), cpu_ddc: 0.0, cpu_rx: 0.0, wall_ddc: 0.0, wall_rx: 0.0, frames: Vec::new() }
    }

    fn feed(&mut self, iq: &[i8]) -> usize {
        let c0 = thread_cpu_s();
        let t = Instant::now();
        self.slice.clear();
        self.ddc.process(iq, &mut self.slice);
        self.wall_ddc += t.elapsed().as_secs_f64();
        let c1 = thread_cpu_s();
        let t = Instant::now();
        let before = self.frames.len();
        self.rx.process(&self.slice, &mut self.frames);
        self.wall_rx += t.elapsed().as_secs_f64();
        self.cpu_ddc += c1 - c0;
        self.cpu_rx += thread_cpu_s() - c1;
        self.frames.len() - before
    }

    fn finish(&mut self) -> usize {
        let before = self.frames.len();
        self.rx.flush(&mut self.frames);
        self.frames.len() - before
    }
}

/// Whole-band search: candidates per window, merged.
fn search(src: &mut dyn Source, rate: f64, cost: &mut f64) -> Result<(Vec<Candidate>, f64), String> {
    src.open()?;
    let mut bs = BandSearch::new(rate);
    let mut buf = vec![0i8; 1 << 18];
    let win = (SEARCH_WINDOW_S * rate * 2.0) as u64;
    let (mut in_win, mut total) = (0u64, 0u64);
    let mut all: Vec<Candidate> = Vec::new();
    let merge = |c: Vec<Candidate>, all: &mut Vec<Candidate>| {
        for x in c {
            if let Some(y) = all.iter_mut().find(|y| (y.offset_hz - x.offset_hz).abs() < MERGE_HZ) {
                if x.excess_db > y.excess_db {
                    *y = x;
                }
            } else {
                all.push(x);
            }
        }
    };
    loop {
        let n = src.read(&mut buf)?;
        if n == 0 {
            break;
        }
        let c0 = Instant::now();
        bs.process(&buf[..n]);
        in_win += n as u64;
        total += n as u64;
        if in_win >= win {
            merge(bs.candidates(), &mut all);
            bs.reset();
            in_win = 0;
        }
        *cost += c0.elapsed().as_secs_f64();
    }
    let c0 = Instant::now();
    if bs.ffts() > 0 && in_win as f64 >= 0.25 * win as f64 {
        merge(bs.candidates(), &mut all);
    }
    *cost += c0.elapsed().as_secs_f64();
    all.sort_by(|a, b| a.offset_hz.total_cmp(&b.offset_hz));
    Ok((all, total as f64 / 2.0 / rate))
}

/// Decoding pass over the source with one chain per frequency.
fn decode_pass(src: &mut dyn Source, chains: &mut [Chain], mut on_frame: impl FnMut(usize, &SondeFrame)) -> Result<f64, String> {
    src.open()?;
    let mut buf = vec![0i8; 1 << 18];
    let mut total = 0u64;
    loop {
        let n = src.read(&mut buf)?;
        if n == 0 {
            break;
        }
        total += n as u64;
        for (i, c) in chains.iter_mut().enumerate() {
            let k = c.feed(&buf[..n]);
            for f in &c.frames[c.frames.len() - k..] {
                on_frame(i, f);
            }
        }
    }
    for (i, c) in chains.iter_mut().enumerate() {
        let k = c.finish();
        for f in &c.frames[c.frames.len() - k..] {
            on_frame(i, f);
        }
    }
    Ok(total as f64 / 2.0)
}

fn cal_note(s: &CalStatus) -> String {
    match s {
        CalStatus::Verified => "calibration complete and verified".to_string(),
        CalStatus::Partial { missing } => format!("partial calibration: the pieces used are verified (pieces missing {missing:?})"),
    }
}

pub(crate) fn fmt_frame(f: &SondeFrame, slice_mhz: f64) -> String {
    let d = &f.decoded;
    let mut s = format!("{:8.2} s", f.time_s);
    if let Some(st) = &d.status {
        s += &format!(
            "  frame {}  serial {}  battery {:.1} V  calibration {} ({}/51)",
            st.frame_no, st.serial, st.battery_v, st.calib_index, f.calib_count
        );
    }
    if let Some(p) = &d.position {
        s += &format!(
            "  lat {:.5} lon {:.5}  altitude {:.0} m  climb {:+.1} m/s  horizontal {:.1} km/h towards {:.0}°  satellites {}",
            p.lat_deg, p.lon_deg, p.alt_m, p.climb_ms, p.speed_kmh, p.heading_deg, p.sats
        );
    }
    if let Some(t) = &f.ptu {
        match t.temp_c {
            Some(v) => s += &format!("  temperature {v:.1} °C"),
            None if !t.temp_missing.is_empty() => s += &format!("  temperature not computed (pieces missing {:?})", t.temp_missing),
            None => s += "  temperature not computed (degenerate measurements)",
        }
        match t.humidity_pct {
            Some(v) => s += &format!("  humidity {v:.1} %"),
            None if !t.humidity_missing.is_empty() => s += &format!("  humidity not computed (pieces missing {:?})", t.humidity_missing),
            None => s += "  humidity not computed (degenerate measurements)",
        }
        s += &format!("  [{}]", cal_note(&t.status));
    } else if d.meas.is_some() && f.calib_count == 51 {
        s += "  [calibration 51/51 with wrong CRC: no value]";
    }
    if d.encrypted {
        s += "  encrypted block (not decoded)";
    }
    let checks: Vec<String> = d
        .blocks
        .iter()
        .map(|b| match b.check {
            Some(Check::Crc) => format!("{} CRC valid", block_name(b.id)),
            Some(c) => format!("{} {}", block_name(b.id), c.text()),
            None => format!("{} CRC wrong", block_name(b.id)),
        })
        .collect();
    let rs: Vec<String> = d
        .rs
        .iter()
        .map(|r| match r {
            RsOutcome::Clean => "clean".to_string(),
            RsOutcome::Corrected(n) => format!("{n} bytes corrected"),
            RsOutcome::Failed => "not correctable".to_string(),
        })
        .collect();
    s += &format!("  | {}  | Reed-Solomon: {}  | carrier {:.4} MHz", checks.join(", "), rs.join(" / "), slice_mhz + f.carrier_hz / 1e6);
    s
}

#[derive(Default)]
struct Summary {
    frames: u32,
    all_valid: u32,
    all_valid_raw: u32,
    corrected: u32,
    per_type: std::collections::BTreeMap<u8, (u32, u32)>,
}

fn summarise(frames: &[SondeFrame]) -> Summary {
    let mut s = Summary::default();
    for f in frames {
        let d = &f.decoded;
        s.frames += 1;
        s.all_valid += d.all_valid as u32;
        s.all_valid_raw += d.all_valid_raw as u32;
        let rs_used = d.blocks.iter().any(|b| matches!(b.check, Some(Check::Corrected(_))));
        s.corrected += rs_used as u32;
        for b in &d.blocks {
            if let Some(c) = b.check {
                let e = s.per_type.entry(b.id).or_default();
                e.0 += 1;
                if c == Check::Crc {
                    e.1 += 1;
                }
            }
        }
    }
    s
}

fn report_chain(c: &Chain, secs: f64, centre: f64) {
    let s = summarise(&c.frames);
    let st = c.rx.stats();
    println!("--- sonde at {:.4} MHz (centre of the slice)", (centre + c.offset_hz) / 1e6);
    println!("headers found {}; frames with at least one verified block {}", st.headers, s.frames);
    println!(
        "frames with all blocks valid: {} without Reed-Solomon, {} with Reed-Solomon; frames where Reed-Solomon corrected blocks {}",
        s.all_valid_raw, s.all_valid, s.corrected
    );
    let per: Vec<String> = s.per_type.iter().map(|(id, (n, raw))| format!("{} (0x{id:02X}) {n} (without correction {raw})", block_name(*id))).collect();
    println!("valid blocks per type: {}", if per.is_empty() { "none".into() } else { per.join(", ") });
    let cal = c.rx.calibration();
    let miss = cal.missing();
    if cal.verified() {
        println!(
            "calibration complete 51/51, calibration CRC valid; sonde type {}{}",
            cal.sonde_type().unwrap_or_default(),
            if cal.has_pressure_sensor() { " (pressure sensor: pressure not computed at this stage)" } else { " (without pressure sensor)" }
        );
    } else if cal.complete() {
        println!("calibration 51/51 but calibration CRC wrong: no value computed");
    } else {
        let (pt, ph) = cal.pieces_used();
        println!(
            "calibration {}/51; pieces missing {:?}; pieces used by the temperature {:?}, by the humidity {:?}",
            cal.count(),
            miss,
            pt,
            ph
        );
    }
    if cal.conflicts > 0 {
        println!("calibration pieces received twice with different content: {}", cal.conflicts);
    }
    let series = |name: &str, unit: &str, pick: &dyn Fn(&calib::Ptu) -> Option<f64>| {
        let v: Vec<(f64, f64)> = c.frames.iter().filter_map(|f| f.ptu.as_ref().and_then(pick).map(|x| (f.time_s, x))).collect();
        if v.is_empty() {
            println!("{name}: no value");
            return;
        }
        let n = v.len() as f64;
        let mean = v.iter().map(|p| p.1).sum::<f64>() / n;
        let sd = (v.iter().map(|p| (p.1 - mean).powi(2)).sum::<f64>() / n).sqrt();
        let lo = v.iter().map(|p| p.1).fold(f64::INFINITY, f64::min);
        let hi = v.iter().map(|p| p.1).fold(f64::NEG_INFINITY, f64::max);
        let (first, last) = (v[0], v[v.len() - 1]);
        println!(
            "{name}: {} frames; first {:.2} {unit} at {:.1} s, last {:.2} {unit} at {:.1} s; from {lo:.2} to {hi:.2} {unit}, mean {mean:.2}, standard deviation {sd:.2}",
            v.len(),
            first.1,
            first.0,
            last.1,
            last.0
        );
    };
    series("temperature", "°C", &|p| p.temp_c);
    series("humidity", "%", &|p| p.humidity_pct);
    series("temperature of the humidity sensor", "°C", &|p| p.humidity_sensor_c);
    if let Some(p) = c.frames.iter().rev().find_map(|f| f.ptu.as_ref()) {
        println!("last calibration state: {}", cal_note(&p.status));
    }
    println!(
        "CPU of the narrow receiver (without DDC): {:.3} % of a core (clock; thread time {:.3} %, resolution 15.6 ms); DDC to the slice of {:.0} kHz: {:.2} % (thread time {:.2} %)",
        100.0 * c.wall_rx / secs,
        100.0 * c.cpu_rx / secs,
        c.rx.input_rate() / 1e3,
        100.0 * c.wall_ddc / secs,
        100.0 * c.cpu_ddc / secs
    );
}

fn run_with(src: &mut dyn Source, centre: f64, rate: f64, vfo: Option<f64>, o: &Opts) -> Result<(), String> {
    let load0 = system_times();
    let mut offsets = Vec::new();
    let mut search_cpu = 0.0;
    if let Some(v) = vfo {
        let off = v - centre;
        if off.abs() > 0.45 * rate {
            return Err(format!("{:.4} MHz is outside the recording", v / 1e6));
        }
        println!("receiver on the VFO {:.5} MHz ({:+.1} kHz from the centre)", v / 1e6, off / 1e3);
        offsets.push(off);
    } else {
        let (cands, secs) = search(src, rate, &mut search_cpu)?;
        println!(
            "search over the whole band ({:.1} s, windows of {SEARCH_WINDOW_S:.0} s): {} narrow candidate emissions; search CPU {:.2} % of a core (clock)",
            secs,
            cands.len(),
            100.0 * search_cpu / secs.max(1e-9)
        );
        for c in &cands {
            println!("  candidate {:.4} MHz  +{:.1} dB over the floor  width {:.1} kHz", (centre + c.offset_hz) / 1e6, c.excess_db, c.width_hz / 1e3);
            // The search resolves ~1 kHz: the slice is centred on the
            // nearest kHz (the receiver's AFC follows the carrier).
            offsets.push(((centre + c.offset_hz) / 1e3).round() * 1e3 - centre);
        }
    }
    let mut chains: Vec<Chain> = offsets.iter().map(|&f| Chain::new(rate, f, o.params, o.debug)).collect();
    let t0 = Instant::now();
    let slices: Vec<f64> = offsets.iter().map(|f| (centre + f) / 1e6).collect();
    let multi = chains.len() > 1;
    let samples = decode_pass(src, &mut chains, |i, f| {
        if multi {
            println!("[{i}] {}", fmt_frame(f, slices[i]));
        } else {
            println!("{}", fmt_frame(f, slices[i]));
        }
    })?;
    if o.debug {
        for (i, c) in chains.iter().enumerate() {
            for l in c.rx.trace.iter().flatten() {
                println!("trace [{i}] {l}");
            }
        }
    }
    let secs = samples / rate;
    let wall = t0.elapsed().as_secs_f64();
    let load1 = system_times();
    println!("=== summary: {secs:.1} s read in {wall:.1} s");
    let mut sondes = 0;
    for c in &chains {
        if !c.frames.is_empty() {
            sondes += 1;
            report_chain(c, secs, centre);
        } else if o.debug || vfo.is_some() {
            println!(
                "--- {:.4} MHz: no frame (headers tried {}); receiver CPU {:.3} %, DDC {:.2} % (clock)",
                (centre + c.offset_hz) / 1e6,
                c.rx.stats().headers,
                100.0 * c.wall_rx / secs,
                100.0 * c.wall_ddc / secs
            );
        }
    }
    let ddc_total: f64 = chains.iter().map(|c| c.wall_ddc).sum::<f64>() + 0.0;
    let rx_total: f64 = chains.iter().map(|c| c.wall_rx).sum::<f64>() + 0.0;
    println!(
        "sondes announced: {sondes}; frames: {}; total CPU (clock): search {:.2} %, DDC {:.2} %, receivers {:.3} % of a core",
        chains.iter().map(|c| c.frames.len()).sum::<usize>(),
        100.0 * search_cpu / secs,
        100.0 * ddc_total / secs,
        100.0 * rx_total / secs
    );
    if let (Some(a), Some(b)) = (load0, load1) {
        let busy = 1.0 - (b.0 - a.0) / (b.1 - a.1).max(1e-9);
        println!("PC load during the test: {:.0} % (all cores, this test included)", 100.0 * busy);
    }
    Ok(())
}

fn run_iq(o: &Opts) -> Result<(), String> {
    let path = o.iq.clone().expect("checked");
    let meta_path = path.with_extension("meta");
    let meta = std::fs::read_to_string(&meta_path).map_err(|e| format!("{}: {e}", meta_path.display()))?;
    let centre = meta_value(&meta, "centre_hz").ok_or("metadata without centre_hz")?;
    let rate = meta_value(&meta, "rate").ok_or("metadata without rate")?;
    let len = std::fs::metadata(&path).map_err(|e| e.to_string())?.len();
    let limit = o.seconds.map(|s| ((s * rate) as u64 * 2).min(len)).unwrap_or(len);
    println!("Radiosonde RS41 from {}: centre {:.4} MHz, {:.1} MS/s, {:.1} s", path.display(), centre / 1e6, rate / 1e6, limit as f64 / 2.0 / rate);
    let mut src = FileSource { path, limit, done: 0, f: None, bytes: Vec::new() };
    run_with(&mut src, centre, rate, o.vfo_hz, o)
}

fn run_noise(o: &Opts, secs: f64) -> Result<(), String> {
    let rate = o.rate.ok_or("--noise wants --rate <MS/s>")?;
    println!("Gaussian noise only: {secs:.0} s at {:.1} MS/s, 10 RMS counts per component", rate / 1e6);
    let mut src = NoiseSource { seed: 0x5EED_0001, rng: Rng(1), total: (secs * rate) as u64, done: 0, rms: 10.0 };
    run_with(&mut src, 400e6, rate, o.vfo_hz, o)
}

// ------------------------------------------------------------------ synthetic

/// Synthetic RF stream: segments of frames of one invented flight each,
/// carrier offset per segment, through the same DDC and receiver.
struct SynthSpec {
    rate: f64,
    rf_offset: f64,
    snr_db: f64,
    frames: usize,
    per_segment: usize,
    /// Byte errors per codeword: (min, max) inclusive, 0 = none.
    errors: (usize, usize),
    seed: u64,
}

struct SentFrame {
    time_s: f64,
    bytes: Vec<u8>,
}

#[derive(Default, Debug)]
struct SynthResult {
    sent: usize,
    decoded_all_valid: usize,
    exact_frames: usize,
    blocks_ok: usize,
    blocks_wrong: usize,
    frames_out: usize,
    unmatched: usize,
}

const PERIOD_S: f64 = 0.75;
const LEAD_S: f64 = 0.4;
const NOISE_RMS: f64 = 16.0;
const BB_RATE: f64 = 100_000.0;

fn run_spec(spec: &SynthSpec, params: Params) -> SynthResult {
    let mut rng = Rng(spec.seed | 1);
    let mut res = SynthResult::default();
    let segs = spec.frames.div_ceil(spec.per_segment);
    // Fast Gaussian noise: a fixed table of 65536 Gaussian values picked
    // at random.
    let mut trng = Rng(spec.seed ^ 0x6A09_E667);
    let table: Vec<f32> = (0..65536).map(|_| (trng.gauss().0 * NOISE_RMS) as f32).collect();
    let amp = (10f64.powf(spec.snr_db / 10.0) * 2.0 * NOISE_RMS * NOISE_RMS * 1e4 / spec.rate).sqrt();
    let mut chain_frames: Vec<(f64, SondeFrame)> = Vec::new();
    let mut sent: Vec<SentFrame> = Vec::new();
    let mut t_base = 0.0;
    for seg in 0..segs {
        let nf = spec.per_segment.min(spec.frames - seg * spec.per_segment);
        let carrier = (rng.uniform() * 2.0 - 1.0) * 2000.0;
        let flight = Flight::invented(spec.seed.wrapping_add(seg as u64 * 7919));
        let mut m = Modulator::new(BB_RATE, carrier);
        let mut bb: Vec<Complex32> = Vec::new();
        m.modulate(&[], LEAD_S, &mut bb);
        let mut bits = Vec::new();
        let mut seg_sent = Vec::new();
        for i in 0..nf {
            let mut fr = flight.frame(i as u32);
            let clean = fr.clone();
            if spec.errors.1 > 0 {
                for k in 0..2 {
                    let pos = etere_dsp::sonde::frame::codeword_positions(etere_dsp::sonde::frame::FRAME_LEN, k);
                    let ne = spec.errors.0 + rng.below(spec.errors.1 - spec.errors.0 + 1);
                    let mut chosen: Vec<usize> = Vec::new();
                    while chosen.len() < ne {
                        let p = pos[rng.below(pos.len())];
                        if !chosen.contains(&p) {
                            chosen.push(p);
                        }
                    }
                    for p in chosen {
                        fr[p] ^= 1 + rng.below(255) as u8;
                    }
                }
            }
            let start = bb.len() as f64 / BB_RATE + etere_dsp::sonde::synth::PREAMBLE_BITS as f64 / 4800.0;
            air_bits(&fr, &mut bits);
            let air_s = bits.len() as f64 / 4800.0;
            m.modulate(&bits, PERIOD_S - air_s, &mut bb);
            seg_sent.push(SentFrame { time_s: start, bytes: clean });
        }
        // RF stream.
        let mut chain = Chain::new(spec.rate, spec.rf_offset, params, false);
        let n_rf = (bb.len() as f64 / BB_RATE * spec.rate) as usize;
        let mut buf: Vec<i8> = vec![0; 1 << 18];
        let mut done = 0usize;
        let w = 2.0 * std::f64::consts::PI * spec.rf_offset / spec.rate;
        let (sw, cw) = w.sin_cos();
        let mut rot = (1.0f64, 0.0f64);
        let step = BB_RATE / spec.rate;
        let mut frames = Vec::new();
        while done < n_rf {
            let n = (n_rf - done).min(buf.len() / 2);
            for j in 0..n {
                let m_ = done + j;
                let x = m_ as f64 * step;
                let i0 = x as usize;
                let fr_ = (x - i0 as f64) as f32;
                let a = bb[i0.min(bb.len() - 1)];
                let b = bb[(i0 + 1).min(bb.len() - 1)];
                let s = a * (1.0 - fr_) + b * fr_;
                let (cr, ci) = rot;
                let re = s.re as f64 * cr - s.im as f64 * ci;
                let im = s.re as f64 * ci + s.im as f64 * cr;
                rot = (cr * cw - ci * sw, cr * sw + ci * cw);
                if m_.is_multiple_of(4096) {
                    let mg = (rot.0 * rot.0 + rot.1 * rot.1).sqrt();
                    rot = (rot.0 / mg, rot.1 / mg);
                }
                let r = rng.next_u64();
                let n1 = table[(r & 0xFFFF) as usize] as f64;
                let n2 = table[((r >> 16) & 0xFFFF) as usize] as f64;
                buf[2 * j] = (amp * re + n1).round().clamp(-128.0, 127.0) as i8;
                buf[2 * j + 1] = (amp * im + n2).round().clamp(-128.0, 127.0) as i8;
            }
            chain.feed(&buf[..2 * n]);
            done += n;
        }
        chain.finish();
        frames.append(&mut chain.frames);
        for f in frames {
            chain_frames.push((t_base, f));
        }
        for s in seg_sent {
            sent.push(SentFrame { time_s: t_base + s.time_s, bytes: s.bytes });
        }
        t_base += bb.len() as f64 / BB_RATE;
    }
    res.sent = sent.len();
    for (tb, f) in &chain_frames {
        let t = tb + f.time_s;
        res.frames_out += 1;
        let Some(s) = sent.iter().find(|s| (s.time_s - t).abs() < 0.05) else {
            res.unmatched += 1;
            // Any block of an unmatched frame is wrong content.
            res.blocks_wrong += f.decoded.valid_blocks();
            continue;
        };
        let d = &f.decoded;
        let mut exact = d.all_valid;
        for b in &d.blocks {
            if b.check.is_some() {
                if d.bytes[b.pos - 2..b.pos + b.len + 2] == s.bytes[b.pos - 2..b.pos + b.len + 2] {
                    res.blocks_ok += 1;
                } else {
                    res.blocks_wrong += 1;
                    exact = false;
                }
            }
        }
        if d.all_valid {
            res.decoded_all_valid += 1;
        }
        if exact && d.bytes[57..] == s.bytes[57..] {
            res.exact_frames += 1;
        }
    }
    res
}

fn run_synth(o: &Opts, case: &str) -> Result<(), String> {
    let rates = o.rates.clone().unwrap_or(vec![2e6, 8e6, 12.5e6, 20e6]);
    let cases: Vec<&str> = if case == "all" { vec!["snr", "errors", "bad"] } else { vec![case] };
    for c in cases {
        if !["snr", "errors", "bad"].contains(&c) {
            return Err(format!("--synth: {c} (snr, errors, bad, all)"));
        }
        let mut specs: Vec<(String, SynthSpec)> = Vec::new();
        for (ri, &rate) in rates.iter().enumerate() {
            let base = |snr: f64, frames: usize, errors: (usize, usize), seed: u64| SynthSpec {
                rate,
                rf_offset: 0.137 * rate,
                snr_db: snr,
                frames,
                per_segment: 20,
                errors,
                seed: seed + ri as u64 * 1000,
            };
            match c {
                "snr" => {
                    let snr = o.snr.unwrap_or(12.0);
                    specs.push((format!("{:4.1} MS/s, S/N {snr:.0} dB in 10 kHz, carrier ±2 kHz", rate / 1e6), base(snr, o.frames.unwrap_or(200), (0, 0), 11)))
                }
                "errors" => specs.push((format!("{:4.1} MS/s, 10 wrong bytes per code word, S/N 30 dB", rate / 1e6), base(30.0, o.frames.unwrap_or(200), (10, 10), 22))),
                _ => {
                    let n = o.frames.unwrap_or(1000);
                    specs.push((format!("{:4.1} MS/s, 13-20 wrong bytes per code word, S/N 30 dB", rate / 1e6), base(30.0, n, (13, 20), 33)));
                    specs.push((format!("{:4.1} MS/s, S/N 0 dB in 10 kHz", rate / 1e6), base(0.0, n, (0, 0), 44)));
                }
            }
        }
        let th = o.params;
        let results: Vec<(String, SynthResult, f64)> = std::thread::scope(|s| {
            let hs: Vec<_> = specs
                .into_iter()
                .map(|(name, spec)| {
                    s.spawn(move || {
                        let t = Instant::now();
                        let r = run_spec(&spec, th);
                        (name, r, t.elapsed().as_secs_f64())
                    })
                })
                .collect();
            hs.into_iter().map(|h| h.join().expect("thread")).collect()
        });
        for (name, r, t) in results {
            println!(
                "{name}: sent {}, with all blocks valid {} ({:.1} %), identical {}; accepted blocks right {}, WRONG {}; frames output {}, not matching {} ({t:.0} s)",
                r.sent,
                r.decoded_all_valid,
                100.0 * r.decoded_all_valid as f64 / r.sent.max(1) as f64,
                r.exact_frames,
                r.blocks_ok,
                r.blocks_wrong,
                r.frames_out,
                r.unmatched
            );
        }
    }
    Ok(())
}

/// (idle, kernel + user) of all processors, in seconds.
#[cfg(windows)]
fn system_times() -> Option<(f64, f64)> {
    use windows_sys::Win32::Foundation::FILETIME;
    use windows_sys::Win32::System::Threading::GetSystemTimes;
    let z = FILETIME { dwLowDateTime: 0, dwHighDateTime: 0 };
    let (mut i, mut k, mut u) = (z, z, z);
    // SAFETY: three valid out pointers to FILETIME.
    let ok = unsafe { GetSystemTimes(&mut i, &mut k, &mut u) };
    if ok == 0 {
        return None;
    }
    let t = |f: FILETIME| ((f.dwHighDateTime as u64) << 32 | f.dwLowDateTime as u64) as f64 * 1e-7;
    // Kernel time includes the idle time.
    Some((t(i), t(k) + t(u)))
}

#[cfg(not(windows))]
fn system_times() -> Option<(f64, f64)> {
    None
}

/// CPU time (user + kernel) of the calling thread, in seconds.
#[cfg(windows)]
fn thread_cpu_s() -> f64 {
    use windows_sys::Win32::Foundation::FILETIME;
    use windows_sys::Win32::System::Threading::{GetCurrentThread, GetThreadTimes};
    let z = FILETIME { dwLowDateTime: 0, dwHighDateTime: 0 };
    let (mut c, mut e, mut k, mut u) = (z, z, z, z);
    // SAFETY: four valid out pointers to FILETIME; pseudo-handle of this thread.
    let ok = unsafe { GetThreadTimes(GetCurrentThread(), &mut c, &mut e, &mut k, &mut u) };
    if ok == 0 {
        return 0.0;
    }
    let t = |f: FILETIME| ((f.dwHighDateTime as u64) << 32 | f.dwLowDateTime as u64) as f64 * 1e-7;
    t(k) + t(u)
}

#[cfg(not(windows))]
fn thread_cpu_s() -> f64 {
    0.0
}
