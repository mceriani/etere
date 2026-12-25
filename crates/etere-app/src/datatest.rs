//! `--data-test`: decoding of a data system (APRS, VDL2, ACARS, POCSAG, FLEX,
//! telemetry at 300 Bd, AIS, AX.25 9600, DSC) in an IQ recording, one event per line, in
//! Italian, then a summary.
//!
//! `etere --data-test --iq-file <file.iq> --vfo <MHz> --system <aprs|vdl2|acars|pocsag|flex|tlm|ais|packet9600|dsc> [--seconds N]`
//! `etere --data-test --system ais --make-iq <file.iq> [--vfo MHz] [--ebn0 dB] [--offset Hz] [--count N] [--first K] [--gap s] [--seconds s]`
//! (synthetic AIS recording, 2 MS/s 8 bit, centre 162 MHz, with the
//! messages sent in `<file>.ais`; decoding such a file compares with it)
//! `etere --data-test --system tlm --synth [--trials N]` (synthetic table)
//! `etere --data-test --system tlm --noise <s>` (noise only; with dsc too)
//!
//! With `dsc` the VFO is the USB dial: every published channel around it is
//! read, and each call also gives `#dsc;<t>;<channel kHz>;<symbols>`.

use etere_dsp::data::{self, DataDecoder, DataEvent, DataSystem};
use etere_dsp::dsc::{self, DscReceiver};
use etere_dsp::flex::FlexDecoder;
use etere_dsp::tlm300::synth::{frame, Burst, Gen};
use etere_dsp::tlm300::{self, Pair, Tlm300, TlmDecoder, TlmEvent};
use etere_dsp::{Complex32, Ddc};
use std::io::Read;
use std::path::PathBuf;
use std::process::ExitCode;
use std::time::Instant;

struct Opts {
    iq: Option<PathBuf>,
    vfo_hz: Option<f64>,
    system: DataSystem,
    seconds: Option<f64>,
    synth: bool,
    trials: usize,
    noise_s: Option<f64>,
    debug: bool,
    make_iq: Option<PathBuf>,
    ebn0: f64,
    offset_hz: f64,
    count: u32,
    first: u32,
    gap_s: f64,
}

fn parse(args: &[String]) -> Result<Opts, String> {
    let (mut iq, mut vfo, mut system, mut seconds) = (None, None, None, None);
    let (mut synth, mut trials, mut noise_s, mut debug) = (false, 200usize, None, false);
    let (mut make_iq, mut ebn0, mut offset_hz, mut count, mut first, mut gap_s) = (None, 30.0, 0.0, 200u32, 0u32, 0.08);
    let mut it = args.iter();
    while let Some(a) = it.next() {
        let mut value = |name: &str| it.next().cloned().ok_or_else(|| format!("{name}: missing value"));
        let num = |v: String, name: &str| v.replace(',', ".").parse::<f64>().map_err(|_| format!("{name}: invalid value"));
        match a.as_str() {
            "--data-test" | "--no-log" => {}
            "--iq-file" => iq = Some(PathBuf::from(value("--iq-file")?)),
            "--vfo" => vfo = Some(num(value("--vfo")?, "--vfo")? * 1e6),
            "--seconds" => seconds = Some(num(value("--seconds")?, "--seconds")?),
            "--synth" => synth = true,
            "--debug" => debug = true,
            "--trials" => trials = num(value("--trials")?, "--trials")?.max(1.0) as usize,
            "--noise" => noise_s = Some(num(value("--noise")?, "--noise")?),
            "--make-iq" => make_iq = Some(PathBuf::from(value("--make-iq")?)),
            "--ebn0" => ebn0 = num(value("--ebn0")?, "--ebn0")?,
            "--offset" => offset_hz = num(value("--offset")?, "--offset")?,
            "--count" => count = num(value("--count")?, "--count")?.max(0.0) as u32,
            "--first" => first = num(value("--first")?, "--first")?.max(0.0) as u32,
            "--gap" => gap_s = num(value("--gap")?, "--gap")?.max(0.03),
            "--system" => {
                let v = value("--system")?;
                system = Some(DataSystem::parse(&v).ok_or_else(|| format!("--system: unknown system {v} (aprs, vdl2, acars, pocsag, flex, tlm, ais, packet9600, dsc)"))?);
            }
            other => return Err(format!("invalid option with --data-test: {other}")),
        }
    }
    let system = system.ok_or("--data-test wants --system <aprs|vdl2|acars|pocsag|flex|tlm|ais|packet9600|dsc>")?;
    if make_iq.is_some() && system != DataSystem::Ais {
        return Err("--make-iq exists only with --system ais".into());
    }
    if synth && system != DataSystem::Tlm {
        return Err("--synth exists only with --system tlm".into());
    }
    if noise_s.is_some() && !matches!(system, DataSystem::Tlm | DataSystem::Dsc) {
        return Err("--noise exists only with --system tlm and dsc".into());
    }
    if !synth && noise_s.is_none() && make_iq.is_none() {
        if iq.is_none() {
            return Err("--data-test wants --iq-file <file.iq>".into());
        }
        if vfo.is_none() {
            return Err("--data-test wants --vfo <MHz>".into());
        }
    }
    Ok(Opts { iq, vfo_hz: vfo, system, seconds, synth, trials, noise_s, debug, make_iq, ebn0, offset_hz, count, first, gap_s })
}

fn meta_value(meta: &str, key: &str) -> Option<f64> {
    meta.lines().find_map(|l| l.strip_prefix(key)?.strip_prefix('=')?.trim().parse().ok())
}

pub fn run(args: &[String]) -> ExitCode {
    let o = match parse(args) {
        Ok(o) => o,
        Err(e) => {
            eprintln!("etere: {e}");
            return ExitCode::from(2);
        }
    };
    let r = if o.make_iq.is_some() {
        make_ais_iq(&o)
    } else if o.synth {
        run_synth(&o)
    } else if let Some(s) = o.noise_s {
        if o.system == DataSystem::Dsc {
            dsc_noise(s, o.vfo_hz.unwrap_or(6_310_300.0))
        } else {
            run_noise(s)
        }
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

fn print(ev: &mut Vec<DataEvent>) {
    print_keep(ev, &mut Vec::new());
}

/// Prints the events (and `#p96;time;hex` for a 9600 bit/s frame); the AIS
/// messages' bytes are also kept in `ais`.
fn print_keep(ev: &mut Vec<DataEvent>, ais: &mut Vec<Vec<u8>>) {
    for e in ev.drain(..) {
        let tag = if e.is_valid() { "" } else { "  " };
        println!("[{:8.3}] {tag}{}", e.time, e.text);
        if let data::Message::Ais(m) = &e.message {
            println!("#ais;{:.3};{};{}", e.time, m.msg_type, data::hex(&m.raw));
            ais.push(m.raw.clone());
        }
        if let (DataSystem::Packet9600, data::Message::Ax25(f)) = (e.system, &e.message) {
            println!("#p96;{:.3};{}", e.time, data::hex(&f.raw));
        }
        if let data::Message::Dsc(c) = &e.message {
            println!("{}", dsc::machine_line(e.time, c));
        }
        if let data::Message::Tlm(m) = &e.message {
            // The whole frame, for the scripts (checksum recomputed there).
            println!("#msg;{:.3};{};{}", e.time, m.copies, data::hex(&m.octets));
        }
    }
}

/// The telemetry decoder's final lines: frames per pair, the machine line.
fn tlm_summary(core: &Tlm300) {
    let s = core.stats();
    println!(
        "telemetry: frames with valid checksum {} (1070/1270 Hz {}, 2025/2225 Hz {}), messages {} (of which heard in both pairs {}), not decoded {}, discarded for wrong checksum {}; characters {}, bursts {}, demodulators on {:.1} s; memory {:.1} kB",
        s.frames[0] + s.frames[1],
        s.frames[0],
        s.frames[1],
        s.messages,
        s.merged,
        s.undecoded,
        s.dropped,
        s.chars,
        s.bursts,
        s.demod_s,
        core.heap_bytes() as f64 / 1024.0
    );
    println!("#tlmframes;{};{};{}", s.frames[0] + s.frames[1], s.frames[0], s.frames[1]);
    println!("#tlm;{};{};{}", s.messages, s.undecoded, s.dropped);
}

/// The decoder built: the telemetry's or FLEX's own type (they have lines
/// for the scripts), or any other system's.
enum Decoder {
    Tlm(TlmDecoder),
    Flex(FlexDecoder),
    Other(Box<dyn DataDecoder>),
}

impl Decoder {
    fn get(&mut self) -> &mut dyn DataDecoder {
        match self {
            Decoder::Tlm(t) => t,
            Decoder::Flex(f) => f,
            Decoder::Other(d) => d.as_mut(),
        }
    }

    /// `#flexf;t;speed;cycle;frame`, `#flexb;t;phase;type;value`,
    /// `#flexm;t;phase;number;kind;C;F;N;content`.
    fn print_lines(&mut self) {
        if let Decoder::Flex(f) = self {
            f.take_lines().iter().for_each(|l| println!("{l}"));
        }
    }
}

fn run_iq(o: &Opts) -> Result<(), String> {
    let path = o.iq.as_ref().ok_or("--iq-file missing")?;
    let meta_path = path.with_extension("meta");
    let meta = std::fs::read_to_string(&meta_path).map_err(|e| format!("{}: {e}", meta_path.display()))?;
    let centre = meta_value(&meta, "centre_hz").ok_or("metadata without centre_hz")?;
    let rate = meta_value(&meta, "rate").ok_or("metadata without rate")?;
    let vfo = o.vfo_hz.ok_or("--vfo missing")?;
    if (vfo - centre).abs() > 0.45 * rate {
        return Err(format!("{:.4} MHz is outside the recording (centre {:.4} MHz, {:.1} MS/s)", vfo / 1e6, centre / 1e6, rate / 1e6));
    }
    let mut ddc = Ddc::new(rate, o.system.channel_rate(), vfo - centre);
    let mut dec = match o.system {
        DataSystem::Tlm => {
            let mut t = TlmDecoder::new(ddc.output_rate());
            t.core_mut().set_trace(o.debug);
            Decoder::Tlm(t)
        }
        DataSystem::Flex => {
            let mut f = FlexDecoder::new(ddc.output_rate());
            f.set_lines();
            Decoder::Flex(f)
        }
        DataSystem::Dsc => {
            let d = DscReceiver::new(ddc.output_rate(), vfo, false);
            println!("DSC channels: {}", d.channels().map(dsc::call::khz_text).collect::<Vec<_>>().join(", "));
            Decoder::Other(Box::new(d))
        }
        s => Decoder::Other(data::decoder(s, ddc.output_rate())),
    };
    println!(
        "{} from {}: {:.4} MHz (centre {:.4} MHz, {:.1} MS/s, channel at {:.0} Hz)",
        o.system.name(),
        path.display(),
        vfo / 1e6,
        centre / 1e6,
        rate / 1e6,
        ddc.output_rate()
    );
    let mut f = std::fs::File::open(path).map_err(|e| format!("{}: {e}", path.display()))?;
    let limit = o.seconds.map(|s| (s * rate * 2.0) as u64).unwrap_or(u64::MAX);
    let mut buf = vec![0u8; 1 << 20];
    let (mut done, mut x, mut ev, mut ib) = (0u64, Vec::<Complex32>::new(), Vec::new(), Vec::<i8>::new());
    let mut t_ddc = 0.0f64;
    let mut t_dec = 0.0f64;
    let mut ais = Vec::new();
    while done < limit {
        let want = ((limit - done) as usize).min(buf.len()) & !1;
        let n = f.read(&mut buf[..want]).map_err(|e| e.to_string())?;
        if n == 0 {
            break;
        }
        done += n as u64;
        ib.clear();
        ib.extend(buf[..n].iter().map(|&v| v as i8));
        x.clear();
        let t0 = Instant::now();
        ddc.process(&ib, &mut x);
        let t1 = Instant::now();
        dec.get().process(&x, &mut ev);
        t_dec += t1.elapsed().as_secs_f64();
        t_ddc += (t1 - t0).as_secs_f64();
        print_keep(&mut ev, &mut ais);
        dec.print_lines();
        if o.debug {
            if let Decoder::Tlm(t) = &mut dec {
                for l in t.core_mut().take_trace() {
                    println!("#dbg {l}");
                }
            }
        }
    }
    let t1 = Instant::now();
    dec.get().finish(&mut ev);
    t_dec += t1.elapsed().as_secs_f64();
    print_keep(&mut ev, &mut ais);
    dec.print_lines();
    let secs = done as f64 / 2.0 / rate;
    let st = dec.get().stats();
    println!(
        "summary: {:.1} s of signal; bursts detected (energy) {}; messages with valid checksum {}; not decoded {}",
        secs, st.bursts, st.valid, st.failed
    );
    println!(
        "speed: decoder {:.0}x real time ({:.2} s for {:.1} s of channel); with the conversion from {:.1} MS/s {:.0}x",
        secs / t_dec.max(1e-9),
        t_dec,
        secs,
        rate / 1e6,
        secs / (t_dec + t_ddc).max(1e-9)
    );
    if o.system == DataSystem::Ais {
        ais_compare(path, &ais)?;
        println!(
            "CPU (clock, single thread): DDC from {:.1} MS/s to the channel {:.3} % of a core, decoder {:.3} % ({:.1} s of recording)",
            rate / 1e6,
            100.0 * t_ddc / secs.max(1e-9),
            100.0 * t_dec / secs.max(1e-9),
            secs
        );
    }
    if let Decoder::Tlm(t) = &dec {
        tlm_summary(t.core());
        println!(
            "CPU (clock, single thread): DDC from {:.1} MS/s to the channel {:.3} % of a core, decoder {:.3} % ({:.1} s of recording)",
            rate / 1e6,
            100.0 * t_ddc / secs.max(1e-9),
            100.0 * t_dec / secs.max(1e-9),
            secs
        );
        println!("#cpu;{:.4};{:.4}", 100.0 * t_ddc / secs.max(1e-9), 100.0 * t_dec / secs.max(1e-9));
    }
    Ok(())
}

/// Noise only through the whole complex path: nothing may be reported.
fn run_noise(seconds: f64) -> Result<(), String> {
    let fs = tlm300::CHANNEL_RATE;
    let mut dec = TlmDecoder::new(fs);
    let mut rng = etere_dsp::nx::synth::Rng(0x7e1e_3001);
    let (mut buf, mut ev) = (Vec::with_capacity(4096), Vec::new());
    let total = (seconds * fs) as u64;
    let mut done = 0u64;
    while done < total {
        buf.clear();
        let n = (total - done).min(4096) as usize;
        for _ in 0..n {
            let (a, b) = rng.gauss();
            buf.push(Complex32::new((a * 0.01) as f32, (b * 0.01) as f32));
        }
        DataDecoder::process(&mut dec, &buf, &mut ev);
        done += n as u64;
    }
    DataDecoder::finish(&mut dec, &mut ev);
    print(&mut ev);
    println!("noise: {seconds:.0} s at {fs:.0} Hz");
    tlm_summary(dec.core());
    Ok(())
}

/// Noise only on every channel around the dial: no call may come out.
fn dsc_noise(seconds: f64, dial_hz: f64) -> Result<(), String> {
    let fs = dsc::CHANNEL_RATE;
    let mut dec = DscReceiver::new(fs, dial_hz, false);
    let channels = dec.channels().count();
    let mut rng = etere_dsp::nx::synth::Rng(0xD5C_3001);
    let (mut buf, mut ev) = (Vec::with_capacity(4096), Vec::new());
    let (mut left, mut busy) = ((seconds * fs) as u64, 0.0);
    while left > 0 {
        let n = left.min(4096);
        buf.clear();
        buf.extend((0..n).map(|_| {
            let (a, b) = rng.gauss();
            Complex32::new(a as f32, b as f32)
        }));
        let t0 = Instant::now();
        dec.process(&buf, &mut ev);
        busy += t0.elapsed().as_secs_f64();
        left -= n;
    }
    dec.finish(&mut ev);
    print(&mut ev);
    let st = dec.stats();
    println!("noise: {seconds:.0} s on {channels} channels: calls {}, not decoded {}; decoder {:.3} % of a core, memory {:.2} MB", st.valid, st.failed, 100.0 * busy / seconds, dec.heap_bytes() as f64 / 1048576.0);
    Ok(())
}

/// Synthetic table: made-up frames at audio S/N levels (in 300 Hz).
fn run_synth(o: &Opts) -> Result<(), String> {
    let rate = 12_000.0;
    let n = o.trials;
    println!("telemetry 300 Bd, synthetic signal: {n} frames per row, audio at {rate:.0} Hz, audio S/N in 300 Hz");
    println!("{:>8} {:>8} {:>10} {:>9} {:>10} {:>9}", "S/N dB", "frames", "read %", "wrong", "not dec.", "dropped");
    let t0 = Instant::now();
    let mut audio_s = 0.0f64;
    for snr in [0.0, 3.0, 6.0, 9.0, 12.0, 15.0, 20.0, 30.0] {
        let (mut read, mut wrong, mut undec, mut dropped) = (0usize, 0usize, 0u64, 0u64);
        for k in 0..n {
            let seed = 1000 + k as u64 * 7919 + (snr as u64) * 104_729;
            let mut rng = etere_dsp::nx::synth::Rng(seed);
            let mut byte = || (rng.next_u64() >> 24) as u8;
            let start = if byte() & 1 == 0 { 0x16 } else { 0x01 };
            let addr = [byte(), byte()];
            let cmd = byte();
            let nd = (byte() % 5) as usize;
            let data: Vec<u8> = (0..nd).map(|_| byte()).collect();
            let f = frame(start, addr, cmd, &data);
            let pair = if k % 2 == 0 { Pair::Low } else { Pair::High };
            let mut g = Gen::new(rate, seed);
            g.silence(0.5);
            g.burst(&Burst::new(pair, f.clone()));
            g.silence(3.0);
            let audio = g.audio(Some(snr));
            audio_s += audio.len() as f64 / rate;
            let mut d = Tlm300::new(rate);
            let mut ev = Vec::new();
            for c in audio.chunks(1024) {
                d.process(c, &mut ev);
            }
            d.finish(&mut ev);
            let mut got = false;
            for e in &ev {
                if let TlmEvent::Message(m) = e {
                    if m.octets == f && !got {
                        got = true;
                    } else {
                        wrong += 1;
                    }
                }
            }
            read += got as usize;
            let st = d.stats();
            undec += st.undecoded;
            dropped += st.dropped;
        }
        let frac = read as f64 / n as f64;
        println!("{snr:>8.0} {n:>8} {:>9.1}% {wrong:>9} {undec:>10} {dropped:>9}", 100.0 * frac);
        println!("#synth;{snr:.0};{n};{read};{wrong};{undec}");
    }
    let el = t0.elapsed().as_secs_f64();
    println!("time: {el:.1} s for {audio_s:.0} s of audio ({:.3} % of a core)", 100.0 * el / audio_s.max(1e-9));
    Ok(())
}

/// A synthetic recording compared with the messages it holds
/// (`<file>.ais`, written by `--make-iq`): sent, found, found but not sent.
fn ais_compare(path: &std::path::Path, got: &[Vec<u8>]) -> Result<(), String> {
    let Ok(list) = std::fs::read_to_string(path.with_extension("ais")) else { return Ok(()) };
    let sent: Vec<String> = list.lines().filter_map(|l| l.split(';').nth(1)).map(str::to_string).collect();
    let got: Vec<String> = got.iter().map(|b| data::hex(b)).collect();
    let found = sent.iter().filter(|s| got.contains(s)).count();
    let extra = got.iter().filter(|g| !sent.contains(g)).count();
    println!("synthetic AIS: sent {}, received {found} ({:.1} %), received but not sent {extra}", sent.len(), 100.0 * found as f64 / sent.len().max(1) as f64);
    println!("#aiscmp;{};{found};{extra}", sent.len());
    Ok(())
}

/// A synthetic AIS recording: HackRF format (8-bit IQ, 2 MS/s, centre
/// 162 MHz), white noise of 20 counts per component, `count` invented
/// messages of mixed types at `ebn0` dB, `gap_s` apart, on the channel
/// `--vfo` (161.975 MHz by default) plus `--offset` Hz; at least
/// `--seconds` long. Also `<file>.meta` and `<file>.ais` (time;hex per
/// message).
fn make_ais_iq(o: &Opts) -> Result<(), String> {
    use etere_dsp::ais::synth::{amplitude_for, burst_bits, mixed, with_fcs, Gmsk};
    use std::io::Write;
    let path = o.make_iq.as_ref().ok_or("--make-iq missing")?;
    let (rate, centre, sigma) = (2_000_000.0, 162_000_000.0, 20.0);
    let vfo = o.vfo_hz.unwrap_or(161_975_000.0);
    let amp = amplitude_for(rate, sigma, o.ebn0);
    let mut g = Gmsk::new(rate, vfo - centre + o.offset_hz, amp);
    let mut rng = etere_dsp::nx::synth::Rng(0xA15_0000 + o.first as u64 * 7919 + (o.ebn0 * 10.0) as u64 * 31 + o.offset_hz.abs() as u64);
    let mut f = std::io::BufWriter::new(std::fs::File::create(path).map_err(|e| format!("{}: {e}", path.display()))?);
    let mut list = String::new();
    let (mut x, mut bytes, mut n) = (Vec::<Complex32>::new(), Vec::<u8>::new(), 0u64);
    let mut flush = |x: &mut Vec<Complex32>, rng: &mut etere_dsp::nx::synth::Rng, n: &mut u64| -> Result<(), String> {
        bytes.clear();
        for c in x.drain(..) {
            let (a, b) = rng.gauss();
            let q = |v: f64| v.round().clamp(-127.0, 127.0) as i8 as u8;
            bytes.push(q(c.re as f64 + sigma * a));
            bytes.push(q(c.im as f64 + sigma * b));
            *n += 1;
        }
        f.write_all(&bytes).map_err(|e| e.to_string())
    };
    g.silence(0.1, &mut x);
    for k in o.first..o.first + o.count {
        let m = mixed(k);
        list.push_str(&format!("{:.4};{}\n", (n as usize + x.len()) as f64 / rate, data::hex(&m)));
        g.burst(&burst_bits(&with_fcs(&m)), &mut x);
        g.silence(o.gap_s, &mut x);
        flush(&mut x, &mut rng, &mut n)?;
    }
    let min_n = (o.seconds.unwrap_or(0.0) * rate) as u64;
    while n < min_n {
        g.silence(((min_n - n) as f64 / rate).min(0.5), &mut x);
        if x.is_empty() {
            break;
        }
        flush(&mut x, &mut rng, &mut n)?;
    }
    drop(flush);
    f.flush().map_err(|e| e.to_string())?;
    let secs = n as f64 / rate;
    let meta = format!(
        "centre_hz={centre:.0}\nrate={rate:.0}\nlna=0\nvga=0\namp=0\nvfo_hz={vfo:.0}\nseconds={secs:.3}\nbytes={}\ndropped_blocks=0\nunix_time=0\nsynthetic=ais ebn0 {} dB, offset {} Hz, {} messages\n",
        2 * n,
        o.ebn0,
        o.offset_hz,
        o.count
    );
    std::fs::write(path.with_extension("meta"), meta).map_err(|e| e.to_string())?;
    std::fs::write(path.with_extension("ais"), list).map_err(|e| e.to_string())?;
    println!(
        "synthetic AIS: {} messages in {} ({secs:.1} s, 2 MS/s, centre 162 MHz, channel {:.4} MHz {:+.0} Hz, Eb/N0 {} dB, amplitude {amp:.2} counts, noise {sigma} counts)",
        o.count,
        path.display(),
        vfo / 1e6,
        o.offset_hz,
        o.ebn0
    );
    Ok(())
}
