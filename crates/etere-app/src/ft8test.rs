//! `--ft8-test`: FT8 messages in an IQ recording (phase 1, command line
//! only), the synthetic table and the noise check.
//!
//! `etere --ft8-test --iq-file <f.iq> --dial MHz [--start-utc T] [--seconds N] [--ppm x]`
//! `etere --ft8-test --synth [--rates 2/12.5] [--per-row N] [--snr-from dB] [--snr-to dB] [--drift]`
//! `etere --ft8-test --noise <slots> [--rate MS/s]`

use etere_dsp::ft8::decode::{Params, SlotStats, WINDOW_S};
use etere_dsp::ft8::message::{self, pack_free_text, pack_nonstandard, pack_standard, pack_telemetry};
use etere_dsp::ft8::synth::{Modulator, Transmission};
use etere_dsp::ft8::{self, Ft8Decode, Ft8Receiver};
use etere_dsp::sonde::synth::Rng;
use etere_dsp::{Complex32, Ddc};
use std::io::Read;
use std::path::PathBuf;
use std::process::ExitCode;
use std::time::Instant;

/// Target rate of the narrow slice (the DDC gives exactly 5 kHz from 2,
/// 10, 12.5 and 20 MS/s).
const SLICE_RATE: f64 = 5_000.0;
/// Audio frequency (above the dial) at the centre of the slice: the slice
/// keeps about -500..3500 Hz.
const SLICE_CENTRE_AUDIO: f64 = 1_500.0;
/// Synthetic signals per slot (spread over the audio band).
const SYNTH_PER_SLOT: usize = 10;

#[derive(Default)]
struct Opts {
    iq: Option<PathBuf>,
    dial_hz: Option<f64>,
    start_utc: Option<f64>,
    seconds: Option<f64>,
    ppm: f64,
    synth: bool,
    rates: Option<Vec<f64>>,
    per_row: Option<usize>,
    snr_from: Option<f64>,
    snr_to: Option<f64>,
    drift: bool,
    noise_slots: Option<usize>,
    rate: Option<f64>,
    seed: Option<u64>,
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
            "--ft8-test" | "--no-log" => {}
            "--iq-file" => o.iq = Some(PathBuf::from(value("--iq-file")?)),
            "--dial" => o.dial_hz = Some(num(&value("--dial")?, "--dial")? * 1e6),
            "--start-utc" => o.start_utc = Some(parse_utc(&value("--start-utc")?)?),
            "--seconds" => o.seconds = Some(num(&value("--seconds")?, "--seconds")?),
            "--ppm" => o.ppm = num(&value("--ppm")?, "--ppm")?,
            "--synth" => o.synth = true,
            "--rates" => {
                let v = value("--rates")?;
                o.rates = Some(v.split('/').map(|x| num(x, "--rates").map(|r| r * 1e6)).collect::<Result<_, _>>()?);
            }
            "--per-row" => o.per_row = Some(num(&value("--per-row")?, "--per-row")? as usize),
            "--snr-from" => o.snr_from = Some(num(&value("--snr-from")?, "--snr-from")?),
            "--snr-to" => o.snr_to = Some(num(&value("--snr-to")?, "--snr-to")?),
            "--drift" => o.drift = true,
            "--noise" => o.noise_slots = Some(num(&value("--noise")?, "--noise")? as usize),
            "--rate" => o.rate = Some(num(&value("--rate")?, "--rate")? * 1e6),
            "--seed" => o.seed = Some(num(&value("--seed")?, "--seed")? as u64),
            "--param" => {
                let v = value("--param")?;
                let (k, x) = v.split_once('=').ok_or_else(|| format!("--param: {v} (name=value)"))?;
                o.params.set(k, num(x, "--param")?)?;
            }
            "--debug" => o.debug = true,
            other => return Err(format!("invalid option with --ft8-test: {other}")),
        }
    }
    if o.iq.is_some() && o.dial_hz.is_none() {
        return Err("--ft8-test --iq-file also wants --dial <MHz> (conventional FT8 frequency, e.g. 14.074)".into());
    }
    if o.iq.is_none() && !o.synth && o.noise_slots.is_none() {
        return Err("--ft8-test wants --iq-file <file.iq> --dial <MHz>, --synth or --noise <slot>".into());
    }
    Ok(o)
}

/// Unix seconds, or `YYYY-MM-DDTHH:MM:SS[.fff]` (UTC).
fn parse_utc(v: &str) -> Result<f64, String> {
    if let Ok(x) = v.parse::<f64>() {
        return Ok(x);
    }
    let bad = || format!("--start-utc: invalid value: {v} (unix seconds or YYYY-MM-DDTHH:MM:SS)");
    let (d, t) = v.split_once(['T', ' ']).ok_or_else(bad)?;
    let dp: Vec<i64> = d.split('-').map(|x| x.parse().map_err(|_| bad())).collect::<Result<_, _>>()?;
    let tp: Vec<&str> = t.trim_end_matches('Z').split(':').collect();
    if dp.len() != 3 || tp.len() != 3 {
        return Err(bad());
    }
    let (y, m, day) = (dp[0], dp[1], dp[2]);
    // Days from the civil date (proleptic Gregorian).
    let y2 = if m <= 2 { y - 1 } else { y };
    let era = y2.div_euclid(400);
    let yoe = y2 - era * 400;
    let mp = (m + 9) % 12;
    let doy = (153 * mp + 2) / 5 + day - 1;
    let doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;
    let days = era * 146_097 + doe - 719_468;
    let h: f64 = tp[0].parse().map_err(|_| bad())?;
    let mi: f64 = tp[1].parse().map_err(|_| bad())?;
    let s: f64 = tp[2].parse().map_err(|_| bad())?;
    Ok(days as f64 * 86_400.0 + h * 3600.0 + mi * 60.0 + s)
}

fn hhmmss(unix: i64) -> String {
    let s = unix.rem_euclid(86_400);
    format!("{:02}{:02}{:02}", s / 3600, (s / 60) % 60, s % 60)
}

pub fn run(args: &[String]) -> ExitCode {
    let o = match parse(args) {
        Ok(o) => o,
        Err(e) => {
            eprintln!("etere: {e}");
            return ExitCode::from(2);
        }
    };
    let r = if o.synth {
        run_synth(&o)
    } else if let Some(n) = o.noise_slots {
        run_noise(&o, n)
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

pub(crate) fn fmt_decode(d: &Ft8Decode) -> String {
    format!("{}  {:+5.1} dB  {:+5.2} s  {:6.1} Hz  {}", hhmmss(d.slot_unix), d.snr_db, d.dt_s, d.freq_hz, d.message.text)
}

/// Costs of one run: DDC, buffering, slot decodes.
#[derive(Default)]
struct Costs {
    ddc_cpu: f64,
    ddc_wall: f64,
    between_cpu: f64,
    between_wall: f64,
    slot_wall: Vec<f64>,
    slot_cpu: Vec<f64>,
}

/// DDC + receiver.
struct Chain {
    ddc: Ddc,
    rx: Ft8Receiver,
    slice: Vec<Complex32>,
    costs: Costs,
    decodes: Vec<Ft8Decode>,
    stats: Vec<SlotStats>,
}

impl Chain {
    fn new(rate: f64, offset_hz: f64, first_unix: f64, params: Params) -> Self {
        let ddc = Ddc::new(rate, SLICE_RATE, offset_hz);
        let rx = Ft8Receiver::with_params(ddc.output_rate(), first_unix, SLICE_CENTRE_AUDIO, params);
        Chain { ddc, rx, slice: Vec::with_capacity(1 << 15), costs: Costs::default(), decodes: Vec::new(), stats: Vec::new() }
    }

    fn feed(&mut self, iq: &[i8]) {
        let c0 = thread_cpu_s();
        let t0 = Instant::now();
        self.slice.clear();
        self.ddc.process(iq, &mut self.slice);
        self.costs.ddc_wall += t0.elapsed().as_secs_f64();
        let c1 = thread_cpu_s();
        self.costs.ddc_cpu += c1 - c0;
        self.run_rx(c1, false);
    }

    fn run_rx(&mut self, c1: f64, flush: bool) {
        let t1 = Instant::now();
        let before = self.rx.slots_done();
        if flush {
            self.rx.flush(&mut self.decodes);
        } else {
            self.rx.process(&self.slice, &mut self.decodes);
        }
        let w = t1.elapsed().as_secs_f64();
        let c = thread_cpu_s() - c1;
        let slots = self.rx.slots_done() - before;
        if slots > 0 {
            for _ in 0..slots {
                self.costs.slot_wall.push(w / slots as f64);
                self.costs.slot_cpu.push(c / slots as f64);
            }
            self.stats.push(self.rx.last_slot());
        } else {
            self.costs.between_wall += w;
            self.costs.between_cpu += c;
        }
    }

    fn finish(&mut self) {
        let c1 = thread_cpu_s();
        self.run_rx(c1, true);
    }
}

fn read_file_into(chain: &mut Chain, path: &PathBuf, limit: u64) -> Result<f64, String> {
    let mut f = std::fs::File::open(path).map_err(|e| format!("{}: {e}", path.display()))?;
    let mut bytes = vec![0u8; 1 << 18];
    let mut iq = vec![0i8; 1 << 18];
    let mut done = 0u64;
    while done < limit {
        let want = ((limit - done) as usize).min(bytes.len()) & !1;
        if want == 0 {
            break;
        }
        let mut got = 0;
        while got < want {
            let n = f.read(&mut bytes[got..want]).map_err(|e| e.to_string())?;
            if n == 0 {
                break;
            }
            got += n;
        }
        let got = got & !1;
        if got == 0 {
            break;
        }
        for (d, &s) in iq.iter_mut().zip(&bytes[..got]) {
            *d = s as i8;
        }
        chain.feed(&iq[..got]);
        done += got as u64;
    }
    Ok(done as f64)
}

fn run_iq(o: &Opts) -> Result<(), String> {
    let path = o.iq.clone().ok_or("--iq-file missing")?;
    let meta_path = path.with_extension("meta");
    let meta = std::fs::read_to_string(&meta_path).map_err(|e| format!("{}: {e}", meta_path.display()))?;
    let centre = meta_value(&meta, "centre_hz").ok_or("centre_hz missing from the .meta")?;
    let rate = meta_value(&meta, "rate").ok_or("rate missing from the .meta")?;
    let dial = o.dial_hz.ok_or("--dial missing")?;
    let file_len = std::fs::metadata(&path).map_err(|e| e.to_string())?.len();
    let rec_s = file_len as f64 / 2.0 / rate;
    let (start, how) = if let Some(s) = o.start_utc {
        (s, "from --start-utc".to_string())
    } else if let Some(ms) = meta_value(&meta, "start_unix_ms") {
        (ms / 1000.0, "from start_unix_ms of the .meta".to_string())
    } else {
        let end = meta_value(&meta, "unix_time").ok_or("unix_time missing from the .meta (use --start-utc)")?;
        let secs = meta_value(&meta, "seconds").unwrap_or(rec_s);
        (end - secs, format!("unix_time of the .meta (end, truncated to the second) - {secs:.3} s: uncertain by about +-1 s"))
    };
    // The board error moves every frequency by ppm * f: correct the dial.
    let k = 1.0 + o.ppm * 1e-6;
    let slice_centre_rf = (dial + SLICE_CENTRE_AUDIO) / k;
    let offset = slice_centre_rf - centre;
    if offset.abs() + 4_000.0 > rate / 2.0 {
        return Err(format!("the frequency {:.6} MHz is not in the recording ({:.3} MHz +- {:.3} MHz)", dial / 1e6, centre / 1e6, rate / 2e6));
    }
    let limit = o.seconds.map(|s| ((s * rate) as u64 * 2).min(file_len)).unwrap_or(file_len);
    let mut chain = Chain::new(rate, offset, start, o.params.clone());
    println!("FT8: {}", path.display());
    println!(
        "  centre {:.6} MHz, {:.3} MS/s, {:.1} s; dial {:.6} MHz (correction {:+.2} ppm); slice {:.0} Hz centred {:.0} Hz above the dial",
        centre / 1e6,
        rate / 1e6,
        limit as f64 / 2.0 / rate,
        dial / 1e6,
        o.ppm,
        chain.ddc.output_rate(),
        SLICE_CENTRE_AUDIO
    );
    println!("  first sample {:.3} (unix, UTC {}), {}", start, hhmmss(start.floor() as i64), how);
    println!("  columns: UTC time of the slot, S/N in 2500 Hz, time offset dt (against slot + 0.5 s), audio frequency above the dial, text");
    let t_all = Instant::now();
    let samples = read_file_into(&mut chain, &path, limit)? / 2.0;
    chain.finish();
    let wall_all = t_all.elapsed().as_secs_f64();
    // Measured audio a -> true audio: the slice centre was moved to the
    // true (dial + 1500 Hz), offsets inside the slice scale by k.
    let audio_scale = |f: f64| SLICE_CENTRE_AUDIO + (f - SLICE_CENTRE_AUDIO) * k;
    let mut by_slot: Vec<&Ft8Decode> = chain.decodes.iter().collect();
    by_slot.sort_by(|a, b| a.slot_unix.cmp(&b.slot_unix).then(a.freq_hz.total_cmp(&b.freq_hz)));
    for d in &by_slot {
        let mut d2 = (*d).clone();
        d2.freq_hz = audio_scale(d.freq_hz);
        println!("{}", fmt_decode(&d2));
        if o.debug {
            println!("    [sync {:.2}, right sync symbols {}/21, iterations {}, metric {} symbols, bits {}]", d.sync, d.hard_sync, d.iterations, d.metric, message::hex77(d.payload));
        }
    }
    let slots = chain.costs.slot_wall.len();
    let decoded = chain.decodes.len();
    let valid_text = chain.decodes.iter().filter(|d| d.message.decoded).count();
    println!("SUMMARY: {decoded} messages with valid CRC ({valid_text} decoded to text, {} types not decoded) in {slots} slots", decoded - valid_text);
    if decoded > 0 {
        let mut dts: Vec<f64> = chain.decodes.iter().map(|d| d.dt_s).collect();
        dts.sort_by(f64::total_cmp);
        println!("CLOCK: median dt of the messages {:+.2} s (offset of the recording clock against the stations)", dts[dts.len() / 2]);
    }
    print_costs(&chain, samples / rate, wall_all);
    Ok(())
}

fn print_costs(chain: &Chain, signal_s: f64, wall_all: f64) {
    let c = &chain.costs;
    let slots = c.slot_wall.len().max(1) as f64;
    let mean_w = c.slot_wall.iter().sum::<f64>() / slots;
    let max_w = c.slot_wall.iter().cloned().fold(0.0, f64::max);
    let mean_c = c.slot_cpu.iter().sum::<f64>() / slots;
    let max_c = c.slot_cpu.iter().cloned().fold(0.0, f64::max);
    let pct = |s: f64| 100.0 * s / signal_s.max(1e-9);
    println!(
        "COST (single thread, {:.1} s of signal): decoding per slot mean {:.1} ms, worst {:.1} ms (clock); thread time mean {:.1} ms, worst {:.1} ms",
        signal_s,
        mean_w * 1e3,
        max_w * 1e3,
        mean_c * 1e3,
        max_c * 1e3
    );
    let slot_pct = pct(c.slot_wall.iter().sum::<f64>());
    println!(
        "COST: DDC to the slice {:.3} % of a core (thread {:.3} %), narrow receiver between the slots {:.4} % (thread {:.4} %), decoding {:.3} %; total {:.3} % of a core",
        pct(c.ddc_wall),
        pct(c.ddc_cpu),
        pct(c.between_wall),
        pct(c.between_cpu),
        slot_pct,
        pct(c.ddc_wall + c.between_wall) + slot_pct
    );
    if !chain.stats.is_empty() {
        let n = chain.stats.len() as f64;
        let m = |i: usize| chain.stats.iter().map(|s| s.ms[i]).sum::<f64>() / n;
        println!(
            "TIMES mean per slot: spectrogram {:.1} ms, candidate search {:.1} ms, window FFT {:.1} ms, slicing and refinement {:.1} ms, metrics and LDPC {:.1} ms; candidates {:.0}, to the decoder {:.1}",
            m(0),
            m(1),
            m(2),
            m(3),
            m(4),
            chain.stats.iter().map(|s| s.candidates).sum::<usize>() as f64 / n,
            chain.stats.iter().map(|s| s.tried).sum::<usize>() as f64 / n
        );
    }
    println!("MEMORY of the FT8 receiver: {:.2} MB (buffers, spectrogram, FFT); run {:.1} s", chain.rx.memory_bytes() as f64 / 1048576.0, wall_all);
}

// ---------------------------------------------------------------- synthetic

/// Gaussian i8 noise and FT8 composites at any input rate.
struct StreamGen {
    rate: f64,
    rms: f64,
    table: Vec<f32>,
    rng: Rng,
    /// Offset of the slice centre from the centre (Hz) and its carrier table.
    carrier: Vec<Complex32>,
    mod_mid: Modulator,
}

/// Rate of the composite before interpolation to the input rate.
const MID_RATE: f64 = 50_000.0;
/// Offset of the slice centre in the synthetic recordings (Hz).
const SYNTH_OFFSET: f64 = 200_000.0;

impl StreamGen {
    fn new(rate: f64, rms: f64, seed: u64) -> Self {
        let mut rng = Rng(seed | 1);
        let table: Vec<f32> = (0..65_536).map(|_| rng.gauss().0 as f32).collect();
        // The carrier repeats exactly after `period` samples.
        let mut period = 1usize;
        while ((SYNTH_OFFSET * period as f64 / rate).fract()).abs() > 1e-9 && period < 100_000 {
            period += 1;
        }
        let carrier = (0..period)
            .map(|n| {
                let p = 2.0 * std::f64::consts::PI * SYNTH_OFFSET * n as f64 / rate;
                Complex32::new(p.cos() as f32, p.sin() as f32)
            })
            .collect();
        StreamGen { rate, rms, table, rng, carrier, mod_mid: Modulator::new(MID_RATE) }
    }

    /// Noise power per complex input sample (counts^2), quantisation included.
    fn noise_power(&self) -> f64 {
        2.0 * self.rms * self.rms + 2.0 / 12.0
    }

    /// The composite of `txs` over `seconds` of stream at `MID_RATE`
    /// (generated in one piece so that every transmission keeps its phase).
    fn composite(&self, txs: &[Transmission], seconds: f64) -> Vec<Complex32> {
        let mut comp = vec![Complex32::new(0.0, 0.0); (seconds * MID_RATE) as usize + 2];
        for tx in txs {
            self.mod_mid.add(&mut comp, 0.0, tx);
        }
        comp
    }

    /// Writes input samples [n0, n0 + n) of the stream (stream time = n /
    /// rate): noise plus the composite (empty = noise only), linearly
    /// interpolated to the input rate and moved to the slice offset.
    fn fill(&mut self, n0: u64, out: &mut [i8], comp: &[Complex32]) {
        let period = self.carrier.len() as u64;
        let rms = self.rms as f32;
        let ratio = MID_RATE / self.rate;
        for (i, v) in out.as_chunks_mut::<2>().0.iter_mut().enumerate() {
            let r = self.rng.next_u64();
            let mut re = self.table[(r & 0xFFFF) as usize] * rms;
            let mut im = self.table[((r >> 16) & 0xFFFF) as usize] * rms;
            let g = n0 + i as u64;
            let u = g as f64 * ratio;
            let k = u as usize;
            if k + 1 < comp.len() {
                let f = (u - k as f64) as f32;
                let s = comp[k] * (1.0 - f) + comp[k + 1] * f;
                let x = s * self.carrier[(g % period) as usize];
                re += x.re;
                im += x.im;
            }
            v[0] = re.round().clamp(-128.0, 127.0) as i8;
            v[1] = im.round().clamp(-128.0, 127.0) as i8;
        }
    }
}

/// An invented call sign: Q, a digit, 1-3 letters (Q-prefixes are not
/// issued to stations; a letter after Q would mean 3X in the protocol).
fn invented_call(rng: &mut Rng) -> String {
    let mut s = format!("Q{}", rng.below(10));
    for _ in 0..1 + rng.below(3) {
        s.push((b'A' + rng.below(26) as u8) as char);
    }
    s
}

fn invented_grid(rng: &mut Rng) -> String {
    format!("{}{}{}{}", (b'A' + rng.below(18) as u8) as char, (b'A' + rng.below(18) as u8) as char, rng.below(10), rng.below(10))
}

/// A random invented message of one of the supported types: (payload, text).
fn invented_message(rng: &mut Rng) -> (u128, String) {
    let a = invented_call(rng);
    let b = invented_call(rng);
    let text = match rng.below(20) {
        0..=5 => format!("CQ {a} {}", invented_grid(rng)),
        6..=8 => format!("{a} {b} {}", invented_grid(rng)),
        9..=11 => {
            let r = rng.below(50) as i32 - 24;
            format!("{a} {b} {}{}{:02}", if rng.below(2) == 0 { "R" } else { "" }, if r < 0 { '-' } else { '+' }, r.abs())
        }
        12 => format!("{a} {b} RR73"),
        13 => format!("{a} {b} 73"),
        14 => format!("{a}/P {b} RRR"),
        15 => format!("CQ DX {a}/R {}", invented_grid(rng)),
        16 => {
            let words = ["TNX QSO 73", "HELLO TEST", "QRP 5W", "GL ES 73", "ANT DIPOLE"];
            words[rng.below(words.len())].to_string()
        }
        17 => {
            let plain = format!("QX{}/{}", rng.below(10), a);
            let p = pack_nonstandard("", &plain, false, 0, true).expect("type 4 cq");
            return (p, format!("CQ {plain}"));
        }
        18 => {
            let plain = format!("{a}/QRP");
            let p = pack_nonstandard(&b, &plain, true, 1 + rng.below(3) as u8, false).expect("type 4");
            return (p, format!("{plain} <...> ..."));
        }
        _ => {
            let hex = format!("{:018X}", ((rng.next_u64() as u128) << 7 | rng.below(128) as u128) & ((1u128 << 71) - 1));
            let p = pack_telemetry(&hex).expect("telemetry");
            return (p, format!("telemetry {hex}"));
        }
    };
    let p = pack_standard(&text).or_else(|| pack_free_text(&text)).unwrap_or_else(|| panic!("invented message not packable: {text}"));
    (p, text)
}

/// One synthetic run: `slots` slots with `SYNTH_PER_SLOT` signals each at
/// `snr_db` (2500 Hz). Returns (sent, decoded right, decoded wrong); the
/// estimated signal-to-noise ratios of the right ones go to `snr_out`.
#[allow(clippy::too_many_arguments)]
fn synth_row(rate: f64, snr_db: f64, slots: usize, drift: bool, seed: u64, params: &Params, costs_out: &mut Vec<f64>, wrong_examples: &mut Vec<String>, snr_out: &mut Vec<(f64, usize)>) -> (usize, usize, usize) {
    let mut rng = Rng(seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1);
    let mut gen = StreamGen::new(rate, 12.0, seed ^ 0x5DEE_CE66);
    let amp = (10f64.powf(snr_db / 10.0) * gen.noise_power() * 2500.0 / rate).sqrt();
    // Stream time 0 = 2.5 s before the first slot.
    let base_unix = 1_797_000_000.0;
    let first_unix = base_unix - 2.5;
    let mut txs = Vec::new();
    let mut sent: Vec<(i64, u128, f64)> = Vec::new();
    for s in 0..slots {
        for i in 0..SYNTH_PER_SLOT {
            // One message is reported once per slot: no repeated text
            // within a slot (the short list of free texts can repeat).
            let mut payload = invented_message(&mut rng).0;
            while sent.iter().any(|&(slot, p, _)| slot == base_unix as i64 + 15 * s as i64 && p == payload) {
                payload = invented_message(&mut rng).0;
            }
            let audio = 300.0 + 250.0 * i as f64 + (rng.uniform() - 0.5) * 80.0;
            let dt = if drift { (rng.uniform() - 0.5) * 4.0 } else { (rng.uniform() - 0.5) * 1.0 };
            let drift_hz = if drift { if rng.below(2) == 0 { 1.0 } else { -1.0 } } else { 0.0 };
            let start = 2.5 + 15.0 * s as f64 + ft8::START_S + dt;
            txs.push(Transmission { tones: ft8::tones(payload), freq_hz: audio - SLICE_CENTRE_AUDIO, start_s: start, amp, drift_hz, phase: rng.uniform() * std::f64::consts::TAU });
            sent.push((base_unix as i64 + 15 * s as i64, payload, audio));
        }
    }
    let mut chain = Chain::new(rate, SYNTH_OFFSET, first_unix, params.clone());
    let seconds = 2.5 + 15.0 * slots as f64 + 3.0;
    let comp = gen.composite(&txs, seconds);
    let total = (seconds * rate) as u64;
    let block = (rate * 0.1) as usize;
    let mut buf = vec![0i8; 2 * block];
    let mut n0 = 0u64;
    while n0 < total {
        gen.fill(n0, &mut buf, &comp);
        chain.feed(&buf);
        n0 += block as u64;
    }
    chain.finish();
    costs_out.extend_from_slice(&chain.costs.slot_wall);
    let mut right = 0;
    let mut wrong = 0;
    for d in &chain.decodes {
        let ok = sent.iter().any(|&(slot, p, f)| slot == d.slot_unix && p == d.payload && (f - d.freq_hz).abs() < 6.0);
        if ok {
            right += 1;
            snr_out.push((d.snr_db, d.hard_sync));
        } else {
            wrong += 1;
            if wrong_examples.len() < 5 {
                wrong_examples.push(fmt_decode(d));
            }
        }
    }
    (sent.len(), right, wrong)
}

fn run_synth(o: &Opts) -> Result<(), String> {
    let rates = o.rates.clone().unwrap_or(vec![2e6, 12.5e6]);
    let per_row = o.per_row.unwrap_or(100);
    let slots = per_row.div_ceil(SYNTH_PER_SLOT);
    let from = o.snr_from.unwrap_or(-24.0);
    let to = o.snr_to.unwrap_or(-10.0);
    let seed = o.seed.unwrap_or(1);
    println!(
        "synthetic FT8: {} signals per slot (300-2800 Hz), {} slots per row ({} transmissions), white noise, S/N in 2500 Hz; {}",
        SYNTH_PER_SLOT,
        slots,
        slots * SYNTH_PER_SLOT,
        if o.drift { "random dt within +-2 s, random frequency, linear drift of 1 Hz over the transmission" } else { "random dt within +-0.5 s, random frequency" }
    );
    println!("  i8 input at the given frequency, same DDC as a recording, slice at {SLICE_RATE:.0} Hz");
    let mut total_wrong = 0;
    for &rate in &rates {
        println!("== {:.1} MS/s", rate / 1e6);
        println!("  S/N dB      sent       decoded      %  different text   decoding per slot mean/worst ms         mean estimated S/N");
        let mut snr = from;
        let mut row = 0u64;
        while snr <= to + 1e-9 {
            let mut costs = Vec::new();
            let mut wrong_ex = Vec::new();
            let mut snrs = Vec::new();
            let (n, ok, bad) = synth_row(rate, snr, slots, o.drift, seed * 1000 + row + (rate / 1e5) as u64 * 7919, &o.params, &mut costs, &mut wrong_ex, &mut snrs);
            let est = if snrs.is_empty() {
                "-".to_string()
            } else {
                let min_hard = snrs.iter().map(|x| x.1).min().unwrap_or(0);
                format!("{:+.1} dB (minimum right sync {min_hard}/21)", snrs.iter().map(|x| x.0).sum::<f64>() / snrs.len() as f64)
            };
            total_wrong += bad;
            let mean = costs.iter().sum::<f64>() / costs.len().max(1) as f64;
            let max = costs.iter().cloned().fold(0.0, f64::max);
            println!("  {:+6.1}   {:7}  {:12}  {:5.1}   {:13}   {:7.1} / {:<7.1}                    {est}", snr, n, ok, 100.0 * ok as f64 / n as f64, bad, mean * 1e3, max * 1e3);
            for w in wrong_ex {
                println!("      different text: {w}");
            }
            snr += 1.0;
            row += 1;
        }
    }
    println!("SUMMARY: messages with text different from the one sent: {total_wrong}");
    Ok(())
}

fn run_noise(o: &Opts, slots: usize) -> Result<(), String> {
    let rate = o.rate.unwrap_or(2e6);
    let seed = o.seed.unwrap_or(7);
    let mut gen = StreamGen::new(rate, 12.0, seed);
    let first_unix = 1_797_000_000.0 - 2.5;
    let mut chain = Chain::new(rate, SYNTH_OFFSET, first_unix, o.params.clone());
    let total = ((2.5 + 15.0 * slots as f64 + WINDOW_S - 15.0) * rate) as u64;
    let block = (rate * 0.1) as usize;
    let mut buf = vec![0i8; 2 * block];
    let mut n0 = 0u64;
    let t = Instant::now();
    while n0 < total {
        gen.fill(n0, &mut buf, &[]);
        chain.feed(&buf);
        n0 += block as u64;
    }
    chain.finish();
    let cands: usize = chain.stats.iter().map(|s| s.candidates).sum();
    println!("FT8 in noise: {:.1} MS/s, {} slots decoded, {} candidates tried", rate / 1e6, chain.costs.slot_wall.len(), cands);
    for d in &chain.decodes {
        println!("{}", fmt_decode(d));
    }
    println!("SUMMARY: {} messages with valid CRC in noise ({:.0} s)", chain.decodes.len(), t.elapsed().as_secs_f64());
    Ok(())
}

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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn utc_parsing() {
        assert_eq!(parse_utc("1797157782").unwrap(), 1_797_157_782.0);
        assert_eq!(parse_utc("1970-01-01T00:00:00").unwrap(), 0.0);
        assert_eq!(parse_utc("2026-12-13T10:29:42Z").unwrap(), 1_797_157_782.0);
        assert_eq!(hhmmss(1_797_157_800), "103000");
    }

    #[test]
    fn invented_messages_pack() {
        let mut rng = Rng(3);
        for _ in 0..500 {
            let _ = invented_message(&mut rng);
        }
    }
}
