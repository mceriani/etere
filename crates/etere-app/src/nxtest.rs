//! `--nx-test`: NXDN decoding of an IQ recording or of synthetic signals, in
//! Italian. dPMR is not decoded yet (its sync words are only counted with
//! `--analyse`).
//!
//! `etere --nx-test --iq-file <file.iq> --vfo <MHz> [--start s] [--seconds N] [--analyse] [--frames] [--wav <file>]`
//! `etere --nx-test --synth <chiaro|cifrato1|cifrato2|cifrato3|tardi|riposo> [--snr dB] [--offset Hz] [--wav <file>]`
//! `etere --nx-test --synth <tipo> --write-iq <file.iq> [--centre MHz] [--iq-offset kHz] [--snr dB] [--offset Hz]`
//! (the synthetic transmission as a 2 MS/s recording with its `.meta`, 3 s of
//! noise before and after, for `--listen-test --iq-file` and the window)
//! `etere --nx-test --synth-table` (frames decoded vs S/N)
//! `etere --nx-test --noise <s>` (false detections on white noise)
//!
//! `--analyse` adds, per transmission, the measurements of the signal (level,
//! symbol rate, deviation, carrier offset, sync words and their symbol
//! errors, eye) and counts the dPMR sync words in the same stretch.

use etere_dsp::dmr::AmbeFrame;
use etere_dsp::nx::nxdn::{AcqStats, CallInfo, CallType, Channel, Cipher, EndReason, Event, Message, Nxdn, NxdnEvent, RfChannel, Withheld};
use etere_dsp::nx::synth::{self, CallSpec, ModSpec, Rng};
use etere_dsp::nx::{self, fit, NxFrontEnd, SymbolStream};
use etere_dsp::{Complex32, Ddc};
use std::collections::BTreeMap;
use std::io::{Read, Seek, SeekFrom};
use std::path::PathBuf;
use std::process::ExitCode;
use std::time::Instant;

struct Opts {
    iq: Option<PathBuf>,
    vfo_hz: Option<f64>,
    start: f64,
    seconds: Option<f64>,
    analyse: bool,
    frames: bool,
    wav: Option<PathBuf>,
    synth: Option<String>,
    snr: f64,
    offset: f64,
    table: bool,
    noise: Option<f64>,
    write_iq: Option<PathBuf>,
    centre_hz: f64,
    iq_offset_hz: f64,
}

fn parse(args: &[String]) -> Result<Opts, String> {
    let mut o = Opts { iq: None, vfo_hz: None, start: 0.0, seconds: None, analyse: false, frames: false, wav: None, synth: None, snr: 15.0, offset: 1_200.0, table: false, noise: None, write_iq: None, centre_hz: 172.5e6, iq_offset_hz: 250_000.0 };
    let mut it = args.iter();
    while let Some(a) = it.next() {
        let mut value = |name: &str| it.next().cloned().ok_or_else(|| format!("{name}: missing value"));
        let num = |v: String, name: &str| v.replace(',', ".").parse::<f64>().map_err(|_| format!("{name}: invalid value"));
        match a.as_str() {
            "--nx-test" | "--no-log" => {}
            "--iq-file" => o.iq = Some(PathBuf::from(value("--iq-file")?)),
            "--vfo" => o.vfo_hz = Some(num(value("--vfo")?, "--vfo")? * 1e6),
            "--start" => o.start = num(value("--start")?, "--start")?,
            "--seconds" => o.seconds = Some(num(value("--seconds")?, "--seconds")?),
            "--analyse" | "--analisi" => o.analyse = true,
            "--frames" => o.frames = true,
            "--wav" => o.wav = Some(PathBuf::from(value("--wav")?)),
            "--synth" => o.synth = Some(value("--synth")?),
            "--snr" => o.snr = num(value("--snr")?, "--snr")?,
            "--offset" => o.offset = num(value("--offset")?, "--offset")?,
            "--synth-table" => o.table = true,
            "--noise" => o.noise = Some(num(value("--noise")?, "--noise")?),
            "--write-iq" => o.write_iq = Some(PathBuf::from(value("--write-iq")?)),
            "--centre" | "--centro" => o.centre_hz = num(value("--centre")?, "--centre")? * 1e6,
            "--iq-offset" => o.iq_offset_hz = num(value("--iq-offset")?, "--iq-offset")? * 1e3,
            other => return Err(format!("invalid option with --nx-test: {other}")),
        }
    }
    let modes = [o.iq.is_some(), o.synth.is_some(), o.table, o.noise.is_some()].iter().filter(|&&b| b).count();
    if modes != 1 {
        return Err("--nx-test wants one of --iq-file <file> --vfo <MHz>, --synth <kind>, --synth-table, --noise <s>".into());
    }
    if o.iq.is_some() && o.vfo_hz.is_none() {
        return Err("--nx-test with --iq-file wants --vfo <MHz>".into());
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
    println!("NXDN 4800 bps (6.25 kHz). dPMR: not decoded yet.");
    let res = if o.iq.is_some() {
        run_iq(&o)
    } else if let Some(k) = &o.synth {
        run_synth(&o, k)
    } else if o.table {
        run_table();
        Ok(())
    } else {
        run_noise(&o);
        Ok(())
    };
    match res {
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

/// Rate the channel is brought to (2400 symbols/s: ~10 samples per symbol).
const CHANNEL_RATE: f64 = 25_000.0;
/// Power blocks for the level measurement, seconds.
const POWER_BLOCK_S: f64 = 0.01;

// ------------------------------------------------------------------ processing chain

/// DDC, channel filter, discriminator, decoder (and the analysis counters).
struct Chain {
    ddc: Ddc,
    fe: NxFrontEnd,
    dec: Nxdn,
    dpmr: Option<DpmrCounter>,
    x: Vec<Complex32>,
    fm: Vec<f32>,
    pw: Vec<f32>,
    ev: Vec<NxdnEvent>,
    dsp_time: f64,
    ddc_time: f64,
    block: usize,
    acc: (f64, usize),
}

impl Chain {
    fn new(rate: f64, offset_hz: f64, analyse: bool) -> Self {
        let ddc = Ddc::new(rate, CHANNEL_RATE, offset_hz);
        let fe = NxFrontEnd::new(ddc.output_rate());
        let fs = fe.rate();
        Chain {
            ddc,
            fe,
            dec: Nxdn::new(fs),
            dpmr: analyse.then(|| DpmrCounter::new(fs)),
            x: Vec::new(),
            fm: Vec::new(),
            pw: Vec::new(),
            ev: Vec::new(),
            dsp_time: 0.0,
            ddc_time: 0.0,
            block: (POWER_BLOCK_S * fs).round() as usize,
            acc: (0.0, 0),
        }
    }

    fn rate(&self) -> f64 {
        self.fe.rate()
    }

    fn feed(&mut self, iq: &[i8], rep: &mut Report) {
        let t1 = Instant::now();
        self.x.clear();
        self.ddc.process(iq, &mut self.x);
        self.ddc_time += t1.elapsed().as_secs_f64();
        self.fm.clear();
        self.pw.clear();
        let analyse = self.dpmr.is_some();
        self.fe.process(&self.x, &mut self.fm, if analyse { Some(&mut self.pw) } else { None });
        self.dec.process(&self.fm, &mut self.ev);
        if let Some(d) = self.dpmr.as_mut() {
            d.process(&self.fm);
        }
        self.dsp_time += t1.elapsed().as_secs_f64();
        for &p in &self.pw {
            self.acc.0 += p as f64;
            self.acc.1 += 1;
            if self.acc.1 == self.block {
                rep.power.push((self.acc.0 / self.block as f64) as f32);
                self.acc = (0.0, 0);
            }
        }
        rep.events(&mut self.ev);
    }

    fn finish(&mut self, rep: &mut Report) {
        self.dec.finish(&mut self.ev);
        rep.events(&mut self.ev);
        if let Some(d) = self.dpmr.as_mut() {
            rep.dpmr = std::mem::take(&mut d.hits);
        }
    }
}

fn cpu_line(seconds: f64, wall: f64, c: &Chain, cpu: f64, what: &str) {
    println!(
        "time: {:.2} s of signal in {:.2} s; channel path (DDC, filter, decoding{}) {:.3} s of clock = {:.2}% (of which DDC {:.2}%); thread CPU ({}) {:.3} s = {:.2}% of a core",
        seconds,
        wall,
        if c.dpmr.is_some() { ", analysis" } else { "" },
        c.dsp_time,
        100.0 * c.dsp_time / seconds.max(1e-9),
        100.0 * c.ddc_time / seconds.max(1e-9),
        what,
        cpu,
        100.0 * cpu / seconds.max(1e-9)
    );
}

fn run_iq(o: &Opts) -> Result<(), String> {
    let path = o.iq.as_ref().expect("checked");
    let vfo = o.vfo_hz.expect("checked");
    let meta_path = path.with_extension("meta");
    let meta = std::fs::read_to_string(&meta_path).map_err(|e| format!("{}: {e}", meta_path.display()))?;
    let centre = meta_value(&meta, "centre_hz").ok_or("metadata without centre_hz")?;
    let rate = meta_value(&meta, "rate").ok_or("metadata without rate")?;
    if (vfo - centre).abs() > 0.45 * rate {
        return Err(format!("{:.4} MHz is outside the recording (centre {:.4} MHz, {:.1} MS/s)", vfo / 1e6, centre / 1e6, rate / 1e6));
    }
    let mut c = Chain::new(rate, vfo - centre, o.analyse);
    println!("from {}: {:.5} MHz (centre {:.4} MHz, {:.1} MS/s, channel at {:.0} Hz)", path.display(), vfo / 1e6, centre / 1e6, rate / 1e6, c.rate());
    let mut f = std::fs::File::open(path).map_err(|e| format!("{}: {e}", path.display()))?;
    f.seek(SeekFrom::Start(((o.start * rate) as u64) * 2)).map_err(|e| e.to_string())?;
    let limit = o.seconds.map(|s| (s * rate * 2.0) as u64).unwrap_or(u64::MAX);
    let mut buf = vec![0u8; 1 << 20];
    let mut ib = Vec::<i8>::new();
    let mut rep = Report::new(o.analyse, o.frames, vfo, c.rate());
    let (t0, cpu0, mut done) = (Instant::now(), thread_cpu_s(), 0u64);
    while done < limit {
        let want = ((limit - done) as usize).min(buf.len()) & !1;
        let n = f.read(&mut buf[..want]).map_err(|e| e.to_string())?;
        if n == 0 {
            break;
        }
        done += n as u64;
        ib.clear();
        ib.extend(buf[..n].iter().map(|&v| v as i8));
        c.feed(&ib, &mut rep);
    }
    c.finish(&mut rep);
    let cpu = thread_cpu_s() - cpu0;
    let seconds = done as f64 / 2.0 / rate;
    rep.summary(o.start);
    println!("acquisition: {}", stats_text(&c.dec.stats));
    rep.write_audio(o.wav.as_ref());
    cpu_line(seconds, t0.elapsed().as_secs_f64(), &c, cpu, "file reading included");
    Ok(())
}

fn stats_text(s: &AcqStats) -> String {
    format!(
        "FSW candidates {}, discarded for deviation/eye {} (right deviation and eye 0.7-0.8 / 0.8-0.9 / 0.9-1.0 / beyond: {}/{}/{}/{}), for LICH {}, channels with right CRC but too many errors {}, locks on CRC {}, on two FSW {}",
        s.candidates, s.implausible, s.eye_rejected[0], s.eye_rejected[1], s.eye_rejected[2], s.eye_rejected[3], s.bad_lich, s.capped, s.acquired_crc, s.acquired_two_fsw
    )
}

// ------------------------------------------------------------------ synthetic

/// Sample rate of the synthetic recordings (as the HackRF at 2 MS/s).
const SYNTH_RATE: f64 = 2_000_000.0;
/// Seconds cut from the start of the call for the late-entry case.
const LATE_ENTRY_S: f64 = 1.0;

fn run_synth(o: &Opts, kind: &str) -> Result<(), String> {
    let mut spec = CallSpec::default();
    let mut late = false;
    let mut idle = false;
    match kind {
        "chiaro" | "clear" => {}
        "cifrato1" | "cifrato2" | "cifrato3" | "encrypted1" | "encrypted2" | "encrypted3" => spec.cipher = kind[kind.len() - 1..].parse::<u8>().unwrap_or(1),
        "tardi" | "late" => late = true,
        "riposo" | "idle" => idle = true,
        other => return Err(format!("--synth: unknown kind {other} (clear, encrypted1, encrypted2, encrypted3, late, idle)")),
    }
    spec.key_id = if spec.cipher != 0 { 5 } else { 0 };
    let frames = if idle { synth::idle_frames(spec.ran, 21) } else { synth::call_frames(&spec) };
    let levels = synth::levels(&frames);
    let mut m = ModSpec::new(SYNTH_RATE);
    m.offset_hz = o.offset;
    m.snr_db = Some(o.snr);
    m.seed = 7;
    if let Some(path) = &o.write_iq {
        return write_iq(o, path, kind, &levels, m, late);
    }
    let mut x = synth::modulate(&levels, &m);
    let cut = if late { ((m.lead_s + LATE_ENTRY_S) * SYNTH_RATE) as usize } else { 0 };
    x.drain(..cut.min(x.len()));
    let sigma = synth::noise_sigma(SYNTH_RATE, m.amplitude, o.snr);
    let scale = (127.0 / (4.0 * (m.amplitude * m.amplitude + 2.0 * sigma * sigma).sqrt())) as f32;
    let iq = synth::to_i8(&x, scale);
    let voice_frames = 16 * spec.superframes;
    println!(
        "synthetic \"{kind}\": RAN {}, {} from {} to {}, cipher {} key {}, {} header frames, {} superframes ({} voice frames: EHR test tone), release; S/N {:.1} dB in 6.25 kHz, offset {:+.0} Hz, {:.1} MS/s{}",
        spec.ran,
        if spec.call_type == 4 { "individual" } else { "group" },
        spec.source,
        spec.destination,
        spec.cipher,
        spec.key_id,
        spec.header_frames,
        spec.superframes,
        voice_frames,
        o.snr,
        o.offset,
        SYNTH_RATE / 1e6,
        if late { format!(", entry at {LATE_ENTRY_S:.1} s from the start of the call") } else { String::new() }
    );
    let mut c = Chain::new(SYNTH_RATE, 0.0, false);
    let mut rep = Report::new(false, o.frames, 0.0, c.rate());
    let (t0, cpu0) = (Instant::now(), thread_cpu_s());
    for chunk in iq.chunks(1 << 19) {
        c.feed(chunk, &mut rep);
    }
    c.finish(&mut rep);
    let cpu = thread_cpu_s() - cpu0;
    let seconds = iq.len() as f64 / 2.0 / SYNTH_RATE;
    rep.summary(0.0);
    let audio = rep.write_audio(o.wav.as_ref());
    // Checks against what was sent.
    let starts: Vec<&CallInfo> = rep.calls.iter().map(|c| &c.0).collect();
    let ids_ok = !starts.is_empty() && starts.iter().all(|i| i.call.source == spec.source && i.call.destination == spec.destination && i.key_id == spec.key_id && i.cipher == Cipher::from_bits(spec.cipher));
    let ends = rep.ends.len();
    let (delivered, undeclared, encrypted, total) = rep.ends.iter().fold((0, 0, 0, 0), |a, e| (a.0 + e.voice.delivered, a.1 + e.voice.undeclared, a.2 + e.voice.encrypted, a.3 + e.voice.frames));
    let first_voice = rep.first_voice;
    println!(
        "RESULT synth={kind} starts={} ends={} right_ids={} voice_frames={} expected_from_tx={} to_vocoder={} waiting={} encrypted={} vocoder_accepted={} wav_s={:.3} expected_wav_s={:.3} first_voice_s={} cpu_channel={:.2}% cpu_vocoder_per_voice_s={:.2}%",
        starts.len(),
        ends,
        ids_ok,
        total,
        if late { "-".to_string() } else { voice_frames.to_string() },
        delivered,
        undeclared,
        encrypted,
        audio.accepted,
        audio.seconds,
        total as f64 * 0.02,
        first_voice.map(|t| format!("{t:.3}")).unwrap_or_else(|| "-".into()),
        100.0 * cpu / seconds.max(1e-9),
        100.0 * audio.cpu / (audio.frames as f64 * 0.02).max(1e-9)
    );
    if late {
        // The first VCALL of the stream: stream time of the first voice
        // frame passed on vs. the first voice frame present.
        println!(
            "late entry: first voice frame received at {} s, first passed to the vocoder at {} s (delay {} s)",
            rep.first_any_voice.map(|t| format!("{t:.3}")).unwrap_or_else(|| "-".into()),
            first_voice.map(|t| format!("{t:.3}")).unwrap_or_else(|| "-".into()),
            match (rep.first_any_voice, first_voice) {
                (Some(a), Some(b)) => format!("{:.3}", b - a),
                _ => "-".into(),
            }
        );
    }
    cpu_line(seconds, t0.elapsed().as_secs_f64(), &c, cpu, "generation excluded");
    Ok(())
}

/// Noise before and after a transmission written with `--write-iq`, s.
const WRITE_LEAD_S: f64 = 3.0;

/// The synthetic transmission as a HackRF-like recording: `.iq` (i8 pairs
/// at 2 MS/s) and `.meta`, the emission `--iq-offset` from the centre (plus
/// the carrier error `--offset`).
fn write_iq(o: &Opts, path: &PathBuf, kind: &str, levels: &[i8], mut m: ModSpec, late: bool) -> Result<(), String> {
    m.lead_s = WRITE_LEAD_S;
    m.tail_s = WRITE_LEAD_S;
    m.offset_hz = o.iq_offset_hz + o.offset;
    let mut x = synth::modulate(levels, &m);
    if late {
        // The first second of the call is cut: the recording enters it.
        let a = (WRITE_LEAD_S * SYNTH_RATE) as usize;
        let b = (a + (LATE_ENTRY_S * SYNTH_RATE) as usize).min(x.len());
        x.drain(a.min(b)..b);
    }
    let sigma = synth::noise_sigma(SYNTH_RATE, m.amplitude, o.snr);
    let scale = (127.0 / (4.0 * (m.amplitude * m.amplitude + 2.0 * sigma * sigma).sqrt())) as f32;
    let iq = synth::to_i8(&x, scale);
    let bytes: Vec<u8> = iq.iter().map(|&v| v as u8).collect();
    std::fs::write(path, &bytes).map_err(|e| format!("{}: {e}", path.display()))?;
    let seconds = x.len() as f64 / SYNTH_RATE;
    let vfo = o.centre_hz + o.iq_offset_hz;
    let meta = format!(
        "centre_hz={:.0}\nrate={:.0}\nlna=0\nvga=0\namp=0\nvfo_hz={:.0}\nseconds={seconds:.3}\nbytes={}\ndropped_blocks=0\nunix_time=0\nsynthetic=nxdn {kind}, S/N {:.1} dB in 6.25 kHz, carrier error {:+.0} Hz\n",
        o.centre_hz,
        SYNTH_RATE,
        vfo,
        bytes.len(),
        o.snr,
        o.offset
    );
    let mp = path.with_extension("meta");
    std::fs::write(&mp, meta).map_err(|e| format!("{}: {e}", mp.display()))?;
    println!(
        "IQ written: {} ({seconds:.2} s, {:.1} MS/s, centre {:.4} MHz); transmission from {:.2} s{}, tune --vfo {:.6} (carrier error {:+.0} Hz)",
        path.display(),
        SYNTH_RATE / 1e6,
        o.centre_hz / 1e6,
        WRITE_LEAD_S,
        if late { format!(", entry {LATE_ENTRY_S:.1} s after the start of the call") } else { String::new() },
        vfo / 1e6,
        o.offset
    );
    Ok(())
}

/// Channel-rate chain for the S/N table (no DDC).
fn decode_channel(x: &[Complex32]) -> (Vec<NxdnEvent>, AcqStats) {
    let mut fe = NxFrontEnd::new(CHANNEL_RATE);
    let mut dec = Nxdn::new(CHANNEL_RATE);
    let (mut fm, mut ev) = (Vec::new(), Vec::new());
    for chunk in x.chunks(1 << 14) {
        fm.clear();
        fe.process(chunk, &mut fm, None);
        dec.process(&fm, &mut ev);
    }
    dec.finish(&mut ev);
    (ev, dec.stats)
}

fn percentile(v: &mut [f32], p: f64) -> f32 {
    if v.is_empty() {
        return f32::NAN;
    }
    v.sort_by(|a, b| a.total_cmp(b));
    v[((v.len() - 1) as f64 * p).round() as usize]
}

fn run_table() {
    println!("Synthetic table: 200 voice frames (50 superframes, SACCH) and 200 frames with two FACCH1 (400 blocks) per S/N; offset +1200 Hz, outer deviation 1050 Hz, channel at 25 kHz");
    println!(" S/N dB | frames FSW+LICH+SACCH | blocks FACCH1 CRC | eye of the frames sent median / 95% / 99% | bits corrected SACCH median / max | right CRC but over the limit");
    let mut worst12 = (f64::NAN, f64::NAN);
    for (k, snr) in [6.0, 9.0, 12.0, 15.0, 20.0].into_iter().enumerate() {
        let spec = CallSpec { header_frames: 1, superframes: 50, ..CallSpec::default() };
        let mut m = ModSpec::new(CHANNEL_RATE);
        m.offset_hz = 1_200.0;
        m.snr_db = Some(snr);
        m.seed = 100 + k as u64;
        let (ev, st1) = decode_channel(&synth::modulate(&synth::levels(&synth::call_frames(&spec)), &m));
        let mut eyes = Vec::new();
        let mut corr = Vec::new();
        let mut sacch_ok = 0u32;
        // Eye over the frames of the transmission only (the decoder keeps
        // predicting up to three frames after the end).
        let sent = spec.header_frames + 4 * spec.superframes + 1;
        for r in ev.iter().filter_map(|e| if let Event::Frame(r) = &e.event { Some(r) } else { None }).take(sent) {
            eyes.push(r.eye_rms);
            if r.lich.is_some_and(|l| l == synth::LICH_VOICE) && r.plausible && r.crc_ok == 1 {
                sacch_ok += 1;
                corr.push(r.corrected as f32);
            }
        }
        m.seed = 200 + k as u64;
        let (ev2, st2) = decode_channel(&synth::modulate(&synth::levels(&synth::idle_frames(7, 200)), &m));
        let facch = ev2.iter().filter(|e| matches!(&e.event, Event::Message { channel: Channel::Facch1, .. })).count();
        let max_corr = corr.iter().copied().fold(0.0f32, f32::max);
        let share = 100.0 * sacch_ok as f64 / 200.0;
        let fshare = 100.0 * facch as f64 / 400.0;
        if snr == 12.0 {
            worst12 = (share, fshare);
        }
        println!(
            " {:6.1} | {:4}/200 = {:5.1}% | {:4}/400 = {:5.1}% | {:.2} / {:.2} / {:.2} | {:.0} / {:.0} | {}",
            snr,
            sacch_ok,
            share,
            facch,
            fshare,
            percentile(&mut eyes.clone(), 0.5),
            percentile(&mut eyes.clone(), 0.95),
            percentile(&mut eyes, 0.99),
            percentile(&mut corr, 0.5),
            max_corr,
            st1.capped + st2.capped
        );
    }
    println!("RESULT table sacch_12dB={:.1}% facch1_12dB={:.1}%", worst12.0, worst12.1);
}

fn run_noise(o: &Opts) {
    let seconds = o.noise.unwrap_or(120.0);
    let mut c = Chain::new(SYNTH_RATE, 0.0, false);
    let mut rep = Report::new(false, o.frames, 0.0, c.rate());
    let mut rng = Rng(12345);
    let n = (seconds * SYNTH_RATE) as usize;
    let mut buf = Vec::with_capacity(1 << 20);
    let mut done = 0usize;
    let mut cpu = 0.0;
    while done < n {
        let k = (n - done).min(1 << 19);
        buf.clear();
        for _ in 0..k {
            let (a, b) = rng.gauss();
            buf.push((a * 20.0).round().clamp(-127.0, 127.0) as i8);
            buf.push((b * 20.0).round().clamp(-127.0, 127.0) as i8);
        }
        let c0 = thread_cpu_s();
        c.feed(&buf, &mut rep);
        cpu += thread_cpu_s() - c0;
        done += k;
    }
    c.finish(&mut rep);
    let frames = rep.frames_seen;
    let msgs = rep.messages;
    println!("white Gaussian noise, {seconds:.0} s at {:.1} MS/s (sigma 20 counts)", SYNTH_RATE / 1e6);
    println!("acquisition: {}", stats_text(&c.dec.stats));
    println!("RESULT noise frames={} messages={} transmissions={} cpu_channel={:.2}%", frames, msgs, rep.txs.len(), 100.0 * cpu / seconds);
}

// ------------------------------------------------------------------ dPMR sync count

/// Counts dPMR frame sync words (FS1-FS4) in the stream (analysis only).
struct DpmrCounter {
    s: SymbolStream,
    pats: Vec<(&'static str, Vec<f32>)>,
    next: usize,
    hits: Vec<(f64, &'static str, f32, u32)>,
}

impl DpmrCounter {
    fn new(fs: f64) -> Self {
        use etere_dsp::fsk4::{sync_word, SyncKind};
        let p = |k| {
            let (b, n) = sync_word(k);
            nx::pattern(b, n)
        };
        DpmrCounter { s: SymbolStream::new(fs), pats: vec![("FS1/FS4", p(SyncKind::Fs1)), ("FS2", p(SyncKind::Fs2)), ("FS3", p(SyncKind::Fs3))], next: 1, hits: Vec::new() }
    }

    fn process(&mut self, fm: &[f32]) {
        self.s.push(fm);
        let sps = self.s.sps();
        let span = (25.0 * sps) as usize + 2;
        while self.next + span < self.s.end() {
            let i = self.next;
            self.next += 1;
            for (name, p) in &self.pats {
                let Some(f) = fit(&self.s, i as f64, sps, p) else { continue };
                let thr = if p.len() >= 24 { 0.9 } else { 0.93 };
                let dev = 3.0 * f.a.abs();
                if f.r.abs() < thr || !(500.0..1600.0).contains(&dev) || f.b.abs() > 2500.0 {
                    continue;
                }
                // Local maximum within one symbol.
                let better = (1..sps.ceil() as usize).any(|d| fit(&self.s, (i + d) as f64, sps, p).is_some_and(|g| g.r.abs() > f.r.abs()));
                if better {
                    continue;
                }
                let errs = p.iter().enumerate().filter(|(k, l)| self.s.at(i as f64 + *k as f64 * sps).map(|v| nx::nearest_level((v - f.b) / f.a) as f32 != **l).unwrap_or(true)).count() as u32;
                let t = (i as f64 + self.s.delay()) / self.s.rate();
                self.hits.push((t, name, f.r, errs));
                self.next = i + (p.len() as f64 * sps) as usize;
            }
        }
        let keep = self.next.saturating_sub(4);
        self.s.discard_before(keep);
    }
}

// ------------------------------------------------------------------ report

#[derive(Default)]
struct Tx {
    start: f64,
    end: f64,
    frames: u32,
    found: u32,
    fsw_err: [u32; 4],
    eye: Vec<f32>,
    dev: Vec<f32>,
    off: Vec<f32>,
    sps: Vec<f64>,
    lich: BTreeMap<u8, u32>,
    crc_tried: u32,
    crc_ok: u32,
    corrected: u32,
    vch: u32,
    vch_clean: u32,
    rans: BTreeMap<u8, u32>,
    msgs: BTreeMap<String, u32>,
}

struct End {
    voice: etere_dsp::nx::nxdn::VoiceCount,
}

/// What the vocoder did with the voice frames.
#[derive(Default)]
struct Audio {
    frames: u32,
    accepted: u32,
    seconds: f64,
    cpu: f64,
}

struct Report {
    analyse: bool,
    frames: bool,
    vfo: f64,
    fs: f64,
    txs: Vec<Tx>,
    last_frame: Option<f64>,
    power: Vec<f32>,
    dpmr: Vec<(f64, &'static str, f32, u32)>,
    rejected: u32,
    frames_seen: u32,
    messages: u32,
    calls: Vec<(CallInfo, f64)>,
    ends: Vec<End>,
    idles: u32,
    /// Voice timeline: `Some` frame passed on, `None` withheld (silence).
    voice: Vec<Option<AmbeFrame>>,
    first_voice: Option<f64>,
    first_any_voice: Option<f64>,
    withheld_encrypted: u32,
}

fn median<T: Copy + PartialOrd>(v: &[T]) -> Option<T> {
    if v.is_empty() {
        return None;
    }
    let mut s = v.to_vec();
    s.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    Some(s[s.len() / 2])
}

fn rf_name(r: RfChannel) -> &'static str {
    match r {
        RfChannel::Rcch => "RCCH (control, trunking)",
        RfChannel::Rtch => "RTCH (traffic, trunking)",
        RfChannel::Rdch => "RDCH (conventional)",
        RfChannel::RtchC => "RTCH_C (composite control)",
    }
}

fn channel_name(c: Channel) -> &'static str {
    match c {
        Channel::Sacch => "SACCH",
        Channel::SacchSuperframe => "SACCH superframe",
        Channel::Facch1 => "FACCH1",
        Channel::Udch => "UDCH",
        Channel::Facch2 => "FACCH2",
        Channel::Cac => "CAC",
    }
}

fn call_type_name(t: CallType) -> String {
    match t {
        CallType::Broadcast => "group (broadcast)".into(),
        CallType::Conference => "group".into(),
        CallType::Unspecified => "unspecified".into(),
        CallType::Individual => "individual".into(),
        CallType::Interconnect => "telephone".into(),
        CallType::SpeedDial => "telephone (speed dial)".into(),
        CallType::Reserved(v) => format!("reserved ({v})"),
    }
}

fn cipher_text(c: Cipher, key: u8) -> String {
    match c {
        Cipher::None => "clear".into(),
        Cipher::Scramble => format!("encrypted (declared: scramble, key {key})"),
        Cipher::Des => format!("encrypted (declared: DES, key {key})"),
        Cipher::Aes => format!("encrypted (declared: AES, key {key})"),
    }
}

fn describe(m: &Message) -> String {
    match m {
        Message::Vcall { call, voice_option, cipher, key_id } => format!(
            "VCALL {} from {} to {}, voice option {:02X}, {}",
            call_type_name(call.call_type),
            call.source,
            call.destination,
            voice_option,
            cipher_text(*cipher, *key_id)
        ),
        Message::TxRel { call } | Message::TxRelEx { call } => {
            format!("{} {} from {} to {}", m.name(), call_type_name(call.call_type), call.source, call.destination)
        }
        Message::VcallIv => "VCALL_IV (initialisation vector of an encrypted call: not read)".into(),
        Message::Other { msg_type, octets } => {
            let kind = match msg_type {
                0x09 | 0x0B => " (data call: not decoded)",
                0x0C => " (data acknowledgement: not decoded)",
                0x38..=0x3B => " (short data: not decoded)",
                0x30..=0x35 => " (status / command: not decoded)",
                _ => "",
            };
            format!("{}{} [{}]", m.name(), kind, octets.iter().map(|o| format!("{o:02X}")).collect::<Vec<_>>().join(" "))
        }
        _ => m.name(),
    }
}

fn reason_text(r: EndReason) -> &'static str {
    match r {
        EndReason::Released => "release (TX_REL)",
        EndReason::SyncLost => "sync lost for 240 ms",
        EndReason::NewCall => "new call",
    }
}

impl Report {
    fn new(analyse: bool, frames: bool, vfo: f64, fs: f64) -> Self {
        Report {
            analyse,
            frames,
            vfo,
            fs,
            txs: Vec::new(),
            last_frame: None,
            power: Vec::new(),
            dpmr: Vec::new(),
            rejected: 0,
            frames_seen: 0,
            messages: 0,
            calls: Vec::new(),
            ends: Vec::new(),
            idles: 0,
            voice: Vec::new(),
            first_voice: None,
            first_any_voice: None,
            withheld_encrypted: 0,
        }
    }

    fn tx(&mut self, t: f64) -> &mut Tx {
        let new = self.last_frame.is_none_or(|l| t - l > 0.3) || self.txs.is_empty();
        if new {
            self.txs.push(Tx { start: t, ..Default::default() });
        }
        self.last_frame = Some(t);
        self.txs.last_mut().expect("pushed")
    }

    fn events(&mut self, ev: &mut Vec<NxdnEvent>) {
        let fs = self.fs;
        for e in ev.drain(..) {
            match &e.event {
                Event::Frame(r) => {
                    self.frames_seen += 1;
                    let frames = self.frames;
                    if !(r.plausible && r.lich.is_some()) {
                        // Flywheel frames after the end, or frames that do
                        // not look like this signal: not part of a transmission.
                        if frames {
                            println!("{:8.3} s frame discarded (dev {:.0} Hz, eye {:.2}, LICH {:02X}{})", e.time, r.deviation_hz, r.eye_rms, r.lich_bits, if r.lich.is_some() { "" } else { " wrong parity" });
                        }
                        self.rejected += 1;
                        continue;
                    }
                    let tx = self.tx(e.time);
                    tx.end = e.time + 0.08;
                    tx.frames += 1;
                    if r.found {
                        tx.found += 1;
                        tx.fsw_err[(r.fsw_errors as usize).min(3)] += 1;
                        tx.sps.push(r.sps);
                    }
                    tx.eye.push(r.eye_rms);
                    tx.dev.push(r.deviation_hz);
                    tx.off.push(r.offset_hz);
                    if let Some(l) = r.lich {
                        *tx.lich.entry(l.raw).or_default() += 1;
                    }
                    tx.crc_tried += r.crc_tried as u32;
                    tx.crc_ok += r.crc_ok as u32;
                    tx.corrected += r.corrected;
                    tx.vch += r.vch as u32;
                    tx.vch_clean += r.vch_clean as u32;
                    if frames {
                        println!(
                            "{:8.3} s frame {} r={:+.2} FSW errors {} dev {:.0} Hz offset {:+.0} Hz eye {:.2} LICH {} CRC {}/{} corrected {} VCH {} ({} clean) {:.2} symbols/s",
                            e.time,
                            if r.found { "found   " } else { "expected" },
                            r.r,
                            r.fsw_errors,
                            r.deviation_hz,
                            r.offset_hz,
                            r.eye_rms,
                            r.lich.map(|l| format!("{:02X}", l.raw)).unwrap_or_else(|| format!("{:02X}?", r.lich_bits)),
                            r.crc_ok,
                            r.crc_tried,
                            r.corrected,
                            r.vch,
                            r.vch_clean,
                            fs / r.sps
                        );
                    }
                }
                Event::Message { channel, ran, msg } => {
                    self.messages += 1;
                    let d = describe(msg);
                    if let Some(tx) = self.txs.last_mut() {
                        if let Some(r) = ran {
                            *tx.rans.entry(*r).or_default() += 1;
                        }
                        *tx.msgs.entry(format!("{}: {}", channel_name(*channel), d)).or_default() += 1;
                    }
                    if self.frames {
                        println!("{:8.3} s {} {}{}", e.time, channel_name(*channel), ran.map(|r| format!("RAN {r} ")).unwrap_or_default(), d);
                    }
                }
                Event::Voice { frame, .. } => {
                    self.first_voice.get_or_insert(e.time);
                    self.first_any_voice.get_or_insert(e.time);
                    self.voice.push(Some(*frame));
                }
                Event::VoiceWithheld { reason, .. } => {
                    self.first_any_voice.get_or_insert(e.time);
                    if *reason == Withheld::Encrypted {
                        self.withheld_encrypted += 1;
                    }
                    self.voice.push(None);
                }
                Event::CallStart { ran, info } => {
                    println!(
                        "{:8.3} s call start {} from {} to {}{}, {}",
                        e.time,
                        call_type_name(info.call.call_type),
                        info.call.source,
                        info.call.destination,
                        ran.map(|r| format!(", RAN {r}")).unwrap_or_default(),
                        cipher_text(info.cipher, info.key_id)
                    );
                    self.calls.push((*info, e.time));
                }
                Event::CallEnd { ran, info, reason, duration, voice, iv } => {
                    let who = info.map(|i| format!("{} from {} to {}", call_type_name(i.call.call_type), i.call.source, i.call.destination)).unwrap_or_else(|| "not declared (no valid VCALL)".into());
                    let state = match info {
                        Some(i) if i.cipher.is_encrypted() => cipher_text(i.cipher, i.key_id),
                        Some(_) => "clear".into(),
                        None => "waiting for the declaration".into(),
                    };
                    println!(
                        "{:8.3} s call end {}{}: {}, {:.2} s; voice {} frames: to the vocoder {}, waiting for the declaration {}, encrypted {}{} [{}]",
                        e.time,
                        who,
                        ran.map(|r| format!(", RAN {r}")).unwrap_or_default(),
                        reason_text(*reason),
                        duration,
                        voice.frames,
                        voice.delivered,
                        voice.undeclared,
                        voice.encrypted,
                        if *iv { ", VCALL_IV received" } else { "" },
                        state
                    );
                    self.ends.push(End { voice: *voice });
                }
                Event::Idle { ran, frames, duration, reason, released_ids } => {
                    self.idles += 1;
                    println!(
                        "{:8.3} s repeater idle{}: {} frames, {:.2} s, {}{}",
                        e.time,
                        ran.map(|r| format!(", RAN {r}")).unwrap_or_default(),
                        frames,
                        duration,
                        reason_text(*reason),
                        released_ids.map(|(s, d)| format!(" (ID {s} -> {d})")).unwrap_or_default()
                    );
                }
                Event::Lost => {
                    if self.frames {
                        println!("{:8.3} s sync lost", e.time);
                    }
                    self.last_frame = None;
                }
            }
        }
    }

    fn summary(&self, start: f64) {
        let noise = {
            let mut p = self.power.clone();
            p.sort_by(|a, b| a.total_cmp(b));
            p.get(p.len() / 10).copied().unwrap_or(0.0)
        };
        println!(
            "NXDN transmissions: {} (calls {}, idle {}); frames discarded outside the transmissions or not plausible: {}",
            self.txs.len(),
            self.ends.len(),
            self.idles,
            self.rejected
        );
        for (k, tx) in self.txs.iter().enumerate() {
            let dur = tx.end - tx.start;
            let expected = (dur / 0.08).round() as u32;
            println!(
                "#{} {:.2}-{:.2} s ({:.2} s, in the file {:.2} s): frames {} (expected from the duration {}), FSW found {} with 0/1/2/3+ symbol errors {}/{}/{}/{}",
                k + 1,
                tx.start,
                tx.end,
                dur,
                tx.start + start,
                tx.frames,
                expected,
                tx.found,
                tx.fsw_err[0],
                tx.fsw_err[1],
                tx.fsw_err[2],
                tx.fsw_err[3]
            );
            let lich: Vec<String> = tx
                .lich
                .iter()
                .map(|(l, n)| {
                    let li = etere_dsp::nx::nxdn::Lich { raw: *l };
                    format!("{l:02X} x{n} [{} FCT {} option {} {}]", rf_name(li.rf()), li.fct(), li.option(), if li.outbound() { "outbound" } else { "inbound" })
                })
                .collect();
            println!("   LICH (valid parity): {}", lich.join(", "));
            println!("   channels with valid CRC {}/{}, bits corrected by the Viterbi {}; RAN {:?}; VCH {} (without Golay errors {})", tx.crc_ok, tx.crc_tried, tx.corrected, tx.rans, tx.vch, tx.vch_clean);
            for (m, n) in &tx.msgs {
                println!("   {m} x{n}");
            }
            if self.analyse {
                let i0 = (tx.start / POWER_BLOCK_S) as usize;
                let i1 = ((tx.end / POWER_BLOCK_S) as usize).min(self.power.len());
                let lvl = if i1 > i0 && noise > 0.0 {
                    let m = self.power[i0..i1].iter().map(|&v| v as f64).sum::<f64>() / (i1 - i0) as f64;
                    format!("{:+.1} dB", 10.0 * (m / noise as f64).log10())
                } else {
                    "-".into()
                };
                let sps = median(&tx.sps).unwrap_or(0.0);
                let off = median(&tx.off).unwrap_or(0.0);
                let eye = tx.eye.iter().sum::<f32>() / tx.eye.len().max(1) as f32;
                let mut dc: BTreeMap<&str, (u32, u32)> = BTreeMap::new();
                for h in self.dpmr.iter().filter(|h| h.0 >= tx.start - 0.1 && h.0 <= tx.end + 0.1) {
                    let e = dc.entry(h.1).or_default();
                    e.0 += 1;
                    e.1 += h.3;
                }
                println!(
                    "   level {} over the channel noise; {:.2} symbols/s; outer deviation {:.0} Hz (median); offset {:+.0} Hz -> {:.5} MHz; eye (rms from the levels, levels 2 units apart) {:.3}",
                    lvl,
                    if sps > 0.0 { self.fs / sps } else { 0.0 },
                    median(&tx.dev).unwrap_or(0.0),
                    off,
                    (self.vfo + off as f64) / 1e6,
                    eye
                );
                println!(
                    "   dPMR words in the same stretch: {}",
                    if dc.is_empty() { "none".to_string() } else { dc.iter().map(|(k, (n, e))| format!("{k} x{n} (mean errors {:.1})", *e as f64 / *n as f64)).collect::<Vec<_>>().join(", ") }
                );
            }
        }
        if self.analyse {
            let outside = self.dpmr.iter().filter(|h| !self.txs.iter().any(|t| h.0 >= t.start - 0.1 && h.0 <= t.end + 0.1)).count();
            println!("dPMR words outside the NXDN transmissions (count only, no check): {outside}");
        }
        let total_vch: u32 = self.txs.iter().map(|t| t.vch).sum();
        if total_vch == 0 {
            println!("voice: no VCH frame received (no voice in the recording)");
        }
    }

    /// Writes the voice to `path` (if given) and reports what the vocoder
    /// accepted. Withheld frames are silence; nothing is written without a
    /// frame passed on.
    fn write_audio(&self, path: Option<&PathBuf>) -> Audio {
        let mut a = Audio::default();
        let Some(path) = path else { return a };
        if !self.voice.iter().any(|v| v.is_some()) {
            let why = if self.voice.is_empty() {
                "no voice frame"
            } else if self.withheld_encrypted > 0 {
                "encrypted call (declared): no frame to the vocoder"
            } else {
                "call never declared clear: voice held back"
            };
            println!("WAV not written: {why}");
            return a;
        }
        let pcm = self.synthesise(&mut a);
        match std::fs::write(path, crate::listen::wav_bytes(&pcm, 8_000)) {
            Ok(()) => {
                let rms = (pcm.iter().map(|v| (*v as f64).powi(2)).sum::<f64>() / pcm.len().max(1) as f64).sqrt();
                println!(
                    "WAV written: {} (8000 Hz, {:.3} s, RMS level {:.1} dBFS); frames to the vocoder {}, accepted {} ({:.1}%), silence for {} frames held back",
                    path.display(),
                    a.seconds,
                    20.0 * rms.max(1e-9).log10(),
                    a.frames,
                    a.accepted,
                    100.0 * a.accepted as f64 / a.frames.max(1) as f64,
                    self.voice.iter().filter(|v| v.is_none()).count()
                );
            }
            Err(e) => println!("WAV not written: {e}"),
        }
        a
    }

    #[cfg(feature = "vocoder")]
    fn synthesise(&self, a: &mut Audio) -> Vec<f32> {
        use blip25_vocoder::vocoder::{FrameStatus, Rate, Vocoder};
        let mut voc = Vocoder::new(Rate::HalfRate3600x2450);
        let mut pcm: Vec<f32> = Vec::with_capacity(self.voice.len() * 160);
        // Wall time: the thread CPU clock ticks too coarsely for this.
        let c0 = Instant::now();
        for f in &self.voice {
            match f {
                Some(f) => {
                    a.frames += 1;
                    match voc.decode_info(&f.vectors(), FrameStatus::new(f.errors(), false)) {
                        Ok(s) => {
                            a.accepted += 1;
                            pcm.extend(s.iter().map(|&x| x as f32 / 32768.0));
                        }
                        Err(_) => pcm.extend(std::iter::repeat_n(0.0, 160)),
                    }
                }
                None => pcm.extend(std::iter::repeat_n(0.0, 160)),
            }
        }
        a.cpu = c0.elapsed().as_secs_f64();
        a.seconds = pcm.len() as f64 / 8000.0;
        pcm
    }

    #[cfg(not(feature = "vocoder"))]
    fn synthesise(&self, a: &mut Audio) -> Vec<f32> {
        println!("voice not synthesised: this version is built without the AMBE+2 voice decoder (feature \"vocoder\"); the WAV contains silence");
        a.frames = self.voice.iter().filter(|v| v.is_some()).count() as u32;
        let pcm = vec![0.0; self.voice.len() * 160];
        a.seconds = pcm.len() as f64 / 8000.0;
        pcm
    }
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
