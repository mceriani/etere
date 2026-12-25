//! `--dstar-test`: D-STAR (amateur digital voice) of an IQ recording, in
//! Italian: one line per event (start of a transmission with its header,
//! identity from the slow data, text message, end), counts and CPU. With a
//! `<file>.dstar` beside the recording (written by `--make-iq`) the
//! transmissions found are compared with the ones sent.
//!
//! `etere --dstar-test --iq-file <file.iq> --vfo <MHz> [--start s] [--seconds N]`
//! `etere --dstar-test --make-iq <file.iq> [--count N] [--ebn0 dB] [--offset Hz]
//!  [--seconds-each s] [--gap s] [--late] [--first K] [--seconds s] [--centre MHz] [--vfo MHz]`
//! (synthetic recording, 2 MS/s 8 bit, centre 438.25 MHz, invented call
//! signs; `--late` cuts every transmission after its header, at a random
//! point of the first superframe; `--count 0 --seconds 60` is noise alone)

use etere_dsp::digital::WORK_RATE;
use etere_dsp::dstar::synth::{self, TxSpec};
use etere_dsp::dstar::{DstarDecoder, DstarEvent, EndReason, Header};
use etere_dsp::nx::synth::Rng;
use etere_dsp::{Complex32, Ddc};
use std::io::{Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::time::Instant;

struct Opts {
    iq: Option<PathBuf>,
    vfo_hz: Option<f64>,
    start: f64,
    seconds: Option<f64>,
    make_iq: Option<PathBuf>,
    count: u32,
    ebn0: f64,
    offset_hz: f64,
    each_s: f64,
    gap_s: f64,
    late: bool,
    first: u32,
    centre_hz: f64,
}

fn parse(args: &[String]) -> Result<Opts, String> {
    let mut o = Opts { iq: None, vfo_hz: None, start: 0.0, seconds: None, make_iq: None, count: 5, ebn0: 30.0, offset_hz: 0.0, each_s: 3.0, gap_s: 0.5, late: false, first: 0, centre_hz: 438.25e6 };
    let mut it = args.iter();
    while let Some(a) = it.next() {
        let mut value = |name: &str| it.next().cloned().ok_or_else(|| format!("{name}: missing value"));
        let num = |v: String, name: &str| v.replace(',', ".").parse::<f64>().map_err(|_| format!("{name}: invalid value"));
        match a.as_str() {
            "--dstar-test" | "--no-log" => {}
            "--iq-file" => o.iq = Some(PathBuf::from(value("--iq-file")?)),
            "--vfo" => o.vfo_hz = Some(num(value("--vfo")?, "--vfo")? * 1e6),
            "--start" => o.start = num(value("--start")?, "--start")?,
            "--seconds" => o.seconds = Some(num(value("--seconds")?, "--seconds")?),
            "--make-iq" => o.make_iq = Some(PathBuf::from(value("--make-iq")?)),
            "--count" => o.count = num(value("--count")?, "--count")? as u32,
            "--ebn0" => o.ebn0 = num(value("--ebn0")?, "--ebn0")?,
            "--offset" => o.offset_hz = num(value("--offset")?, "--offset")?,
            "--seconds-each" => o.each_s = num(value("--seconds-each")?, "--seconds-each")?,
            "--gap" => o.gap_s = num(value("--gap")?, "--gap")?,
            "--late" | "--tardi" => o.late = true,
            "--first" => o.first = num(value("--first")?, "--first")? as u32,
            "--centre" | "--centro" => o.centre_hz = num(value("--centre")?, "--centre")? * 1e6,
            other => return Err(format!("invalid option with --dstar-test: {other}")),
        }
    }
    if o.iq.is_some() == o.make_iq.is_some() {
        return Err("--dstar-test wants --iq-file <file> --vfo <MHz> or --make-iq <file>".into());
    }
    if o.iq.is_some() && o.vfo_hz.is_none() {
        return Err("--dstar-test with --iq-file wants --vfo <MHz>".into());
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
    let res = if o.make_iq.is_some() { make_iq(&o) } else { run_iq(&o) };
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

fn hex(b: &[u8]) -> String {
    b.iter().map(|v| format!("{v:02x}")).collect()
}

/// One event as text.
pub fn event_text(e: &DstarEvent) -> String {
    match e {
        DstarEvent::Start { header: Some(h), .. } => format!("D-STAR · transmission start: {}", h.text()),
        DstarEvent::Start { header: None, .. } => "D-STAR · transmission joined midway (header not received): identity waiting for the slow data".to_string(),
        DstarEvent::Identity { header, .. } => format!("D-STAR · identity from the slow data: {}", header.text()),
        DstarEvent::Text { text, .. } => format!("D-STAR · message: \"{text}\""),
        DstarEvent::End { reason, duration, frames, header, .. } => format!(
            "D-STAR · transmission end{}: {:.1} s, {frames} voice frames (voice not played) · {}",
            header.map(|h| format!(" {}", h.call_text())).unwrap_or_default(),
            duration,
            match reason {
                EndReason::Terminator => "regular end",
                EndReason::SyncLost => "signal lost",
                EndReason::NewHeader => "new header",
                EndReason::EndOfInput => "end of the recording",
            }
        ),
    }
}

fn print_event(e: &DstarEvent, t_off: f64, got: &mut Vec<(f64, Header, bool)>) {
    let t = e.time() + t_off;
    println!("{t:9.3} s  {}", event_text(e));
    match e {
        DstarEvent::Start { header: Some(h), .. } => {
            got.push((t, *h, true));
            println!("#dshdr;{t:.3};air;{}", hex(&h.bytes));
        }
        DstarEvent::Identity { header, .. } => {
            got.push((t, *header, false));
            println!("#dshdr;{t:.3};data;{}", hex(&header.bytes));
        }
        DstarEvent::Text { text, .. } => println!("#dstxt;{t:.3};{text}"),
        DstarEvent::End { duration, frames, .. } => println!("#dsend;{t:.3};{duration:.3};{frames}"),
        DstarEvent::Start { header: None, .. } => println!("#dslate;{t:.3}"),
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
    let mut ddc = Ddc::new(rate, WORK_RATE, vfo - centre);
    let mut dec = DstarDecoder::new(ddc.output_rate());
    println!("D-STAR from {}: {:.4} MHz (centre {:.4} MHz, {:.1} MS/s, channel at {:.0} Hz); AMBE voice not decoded", path.display(), vfo / 1e6, centre / 1e6, rate / 1e6, ddc.output_rate());
    let mut f = std::fs::File::open(path).map_err(|e| format!("{}: {e}", path.display()))?;
    let skip = ((o.start * rate) as u64) * 2;
    f.seek(SeekFrom::Start(skip)).map_err(|e| e.to_string())?;
    let limit = o.seconds.map(|s| (s * rate * 2.0) as u64).unwrap_or(u64::MAX);
    let mut buf = vec![0u8; 1 << 20];
    let (mut done, mut x, mut ev, mut ib) = (0u64, Vec::<Complex32>::new(), Vec::new(), Vec::<i8>::new());
    let (mut t_ddc, mut t_dec) = (0.0f64, 0.0f64);
    let mut got = Vec::new();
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
        dec.process(&x, &mut ev);
        t_dec += t1.elapsed().as_secs_f64();
        t_ddc += (t1 - t0).as_secs_f64();
        for e in ev.drain(..) {
            print_event(&e, o.start, &mut got);
        }
    }
    dec.finish(&mut ev);
    for e in ev.drain(..) {
        print_event(&e, o.start, &mut got);
    }
    let secs = done as f64 / 2.0 / rate;
    let st = dec.stats();
    println!(
        "summary: {secs:.1} s; transmissions {} (joined midway {}); frame syncs {}, valid headers {}, not valid {}; superframe syncs {}, missed {}; frames {}",
        st.transmissions, st.late, st.frame_syncs, st.headers_ok, st.headers_bad, st.syncs, st.sync_missed, st.frames
    );
    println!("#dsstat;{};{};{};{};{}", st.transmissions, st.late, st.headers_ok, st.headers_bad, st.frames);
    println!(
        "CPU (clock, single thread): DDC from {:.1} MS/s to the channel {:.3} % of a core, D-STAR decoder {:.3} % ({secs:.1} s); decoder memory {} kB",
        rate / 1e6,
        100.0 * t_ddc / secs.max(1e-9),
        100.0 * t_dec / secs.max(1e-9),
        dec.heap_bytes() / 1024
    );
    println!("#cpu;{:.4};{:.4}", 100.0 * t_ddc / secs.max(1e-9), 100.0 * t_dec / secs.max(1e-9));
    compare(path, &got)
}

/// The transmissions sent (`<file>.dstar`: start;end;late;header hex;text)
/// against the headers found.
fn compare(path: &Path, got: &[(f64, Header, bool)]) -> Result<(), String> {
    let Ok(list) = std::fs::read_to_string(path.with_extension("dstar")) else { return Ok(()) };
    let (mut sent, mut air_ok, mut id3, mut used) = (0u32, 0u32, 0u32, vec![false; got.len()]);
    for l in list.lines() {
        let p: Vec<&str> = l.split(';').collect();
        if p.len() < 4 {
            continue;
        }
        let (Ok(ts), Ok(te)) = (p[0].parse::<f64>(), p[1].parse::<f64>()) else { continue };
        sent += 1;
        let mut a = false;
        let mut i3 = false;
        for (k, (t, h, air)) in got.iter().enumerate() {
            if hex(&h.bytes) != p[3] || *t < ts - 0.3 || *t > te + 0.5 {
                continue;
            }
            used[k] = true;
            a |= *air;
            i3 |= *t <= ts + 3.0;
        }
        air_ok += a as u32;
        id3 += i3 as u32;
    }
    let extra = used.iter().filter(|u| !**u).count();
    println!(
        "synthetic D-STAR: sent {sent}; header read on air {air_ok} ({:.1} %); identity within 3 s from the start {id3} ({:.1} %); identities not sent or out of place {extra}",
        100.0 * air_ok as f64 / sent.max(1) as f64,
        100.0 * id3 as f64 / sent.max(1) as f64
    );
    println!("#dscmp;{sent};{air_ok};{id3};{extra}");
    Ok(())
}

/// A synthetic recording: HackRF format (8-bit IQ, 2 MS/s), white noise of
/// 20 counts per component, `count` transmissions of about `each_s` s at
/// `ebn0` dB, `gap_s` apart, on `--vfo` (438.5125 MHz by default) plus
/// `--offset` Hz. Also `<file>.meta` and `<file>.dstar`.
fn make_iq(o: &Opts) -> Result<(), String> {
    let path = o.make_iq.as_ref().ok_or("--make-iq missing")?;
    let (rate, sigma) = (2_000_000.0, 20.0);
    let centre = o.centre_hz;
    let vfo = o.vfo_hz.unwrap_or(centre + 262_500.0);
    if (vfo - centre).abs() > 0.45 * rate {
        return Err("--vfo outside the recording".into());
    }
    let amp = synth::amplitude_for(rate, sigma, o.ebn0);
    let mut g = synth::modulator(rate, vfo - centre + o.offset_hz, amp);
    let mut rng = Rng(0xD57A_0000 + o.first as u64 * 7919 + (o.ebn0 * 10.0) as u64 * 31 + (o.offset_hz + 10_000.0) as u64 + o.late as u64 * 13);
    let mut f = std::io::BufWriter::new(std::fs::File::create(path).map_err(|e| format!("{}: {e}", path.display()))?);
    let mut list = String::new();
    let (mut x, mut bytes, mut n) = (Vec::<Complex32>::new(), Vec::<u8>::new(), 0u64);
    let mut noise = Rng(0x5EED_0000 + o.first as u64);
    let mut flush = |x: &mut Vec<Complex32>, n: &mut u64| -> Result<(), String> {
        bytes.clear();
        for c in x.drain(..) {
            let (a, b) = noise.gauss();
            let q = |v: f64| v.round().clamp(-127.0, 127.0) as i8 as u8;
            bytes.push(q(c.re as f64 + sigma * a));
            bytes.push(q(c.im as f64 + sigma * b));
            *n += 1;
        }
        f.write_all(&bytes).map_err(|e| e.to_string())
    };
    g.silence(0.3, &mut x);
    let header_s = synth::header_end_bits() as f64 / etere_dsp::dstar::BAUD;
    for k in o.first..o.first + o.count {
        let (h, text) = synth::invented(k);
        let (frames, cut) = if o.late {
            // The header and a random part of the first superframe left out;
            // about `each_s` left.
            let r = (rng.next_u64() % etere_dsp::dstar::SUPERFRAME_BITS as u64) as usize;
            (((o.each_s + r as f64 / 4800.0) / 0.02).round() as usize, synth::header_end_bits() + r)
        } else {
            (((o.each_s - header_s) / 0.02).round().max(1.0) as usize, 0)
        };
        let spec = TxSpec { header: h, text: Some(text), frames, cut_bits: cut };
        let bits = synth::tx_bits(&spec, &mut rng);
        let ts = (n as usize + x.len()) as f64 / rate;
        let te = ts + bits.len() as f64 / 4800.0;
        list.push_str(&format!("{ts:.4};{te:.4};{};{};{}\n", o.late as u8, hex(&h.bytes), String::from_utf8_lossy(&text).trim_end()));
        g.burst(&bits, &mut x);
        g.silence(o.gap_s, &mut x);
        flush(&mut x, &mut n)?;
    }
    let min_n = (o.seconds.unwrap_or(0.0) * rate) as u64;
    while n < min_n {
        g.silence(((min_n - n) as f64 / rate).min(0.5), &mut x);
        if x.is_empty() {
            break;
        }
        flush(&mut x, &mut n)?;
    }
    drop(flush);
    f.flush().map_err(|e| e.to_string())?;
    let secs = n as f64 / rate;
    let meta = format!(
        "centre_hz={centre:.0}\nrate={rate:.0}\nlna=0\nvga=0\namp=0\nvfo_hz={vfo:.0}\nseconds={secs:.3}\nbytes={}\ndropped_blocks=0\nunix_time=0\nsynthetic=dstar ebn0 {} dB, offset {} Hz, {} transmissions{}\n",
        2 * n,
        o.ebn0,
        o.offset_hz,
        o.count,
        if o.late { ", late entry" } else { "" }
    );
    std::fs::write(path.with_extension("meta"), meta).map_err(|e| e.to_string())?;
    std::fs::write(path.with_extension("dstar"), list).map_err(|e| e.to_string())?;
    println!(
        "synthetic D-STAR: {} transmissions in {} ({secs:.1} s, 2 MS/s, centre {:.4} MHz, channel {:.4} MHz {:+.0} Hz, Eb/N0 {} dB, amplitude {amp:.2} counts, noise {sigma} counts{})",
        o.count,
        path.display(),
        centre / 1e6,
        vfo / 1e6,
        o.offset_hz,
        o.ebn0,
        if o.late { ", joined midway" } else { "" }
    );
    Ok(())
}
