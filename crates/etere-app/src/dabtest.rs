//! `--dab-test`: the DAB+ multiplex of a recording (station list, one
//! station's audio units, text and sound), and `--dab-synth`: the synthetic
//! transmitter (a recording of the invented scene).
//!
//! `etere --dab-test --iq-file F [--vfo MHz] [--seconds N] [--dab-station <sub-channel id>]
//!  [--aus out.bin] [--wav out.wav] [--pictures <dir>] [--chunk N] --no-log`
//! `etere --dab-synth <out.iq> --rate <S/s> --seconds <n> [--centre-mhz 227.360] [--offset-hz <n>]
//!  [--snr-db <x>] [--rs-errors <k>] [--noise-only]`

use etere_dsp::dab::fig::Kind;
use etere_dsp::dab::{self, synth, DabDecoder, DabEvent};
use std::io::{Read, Write};
use std::path::PathBuf;
use std::process::ExitCode;

#[derive(Default)]
struct Opts {
    iq: Option<PathBuf>,
    vfo_hz: Option<f64>,
    seconds: Option<f64>,
    station: Option<u8>,
    aus: Option<PathBuf>,
    wav: Option<PathBuf>,
    pictures: Option<PathBuf>,
    chunk: usize,
}

fn num(v: &str, name: &str) -> Result<f64, String> {
    v.replace(',', ".").parse::<f64>().map_err(|_| format!("{name}: invalid value: {v}"))
}

fn parse(args: &[String]) -> Result<Opts, String> {
    let mut o = Opts { chunk: 262_144, ..Default::default() };
    let mut it = args.iter();
    while let Some(a) = it.next() {
        let mut value = |name: &str| it.next().cloned().ok_or_else(|| format!("{name}: missing value"));
        match a.as_str() {
            "--dab-test" | "--no-log" => {}
            "--iq-file" => o.iq = Some(PathBuf::from(value("--iq-file")?)),
            "--vfo" => o.vfo_hz = Some(num(&value("--vfo")?, "--vfo")? * 1e6),
            "--seconds" => o.seconds = Some(num(&value("--seconds")?, "--seconds")?),
            "--dab-station" => o.station = Some(num(&value("--dab-station")?, "--dab-station")? as u8),
            "--aus" => o.aus = Some(PathBuf::from(value("--aus")?)),
            "--wav" => o.wav = Some(PathBuf::from(value("--wav")?)),
            "--pictures" => o.pictures = Some(PathBuf::from(value("--pictures")?)),
            "--chunk" => o.chunk = (num(&value("--chunk")?, "--chunk")? as usize).clamp(1, 100_000_000),
            other => return Err(format!("invalid option with --dab-test: {other}")),
        }
    }
    if o.iq.is_none() {
        return Err("--dab-test wants --iq-file <file.iq>".into());
    }
    Ok(o)
}

fn meta_value(meta: &str, key: &str) -> Option<f64> {
    meta.lines().find_map(|l| l.strip_prefix(key)?.strip_prefix('=')?.trim().parse().ok())
}

pub fn run(args: &[String]) -> ExitCode {
    let r = if args.iter().any(|a| a == "--dab-synth") { run_synth(args) } else { parse(args).and_then(|o| run_inner(&o)) };
    match r {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            println!("ERROR: {e}");
            ExitCode::from(2)
        }
    }
}

const RATES: [f64; 7] = [2e6, 4e6, 8e6, 10e6, 12.5e6, 16e6, 20e6];

fn run_inner(o: &Opts) -> Result<(), String> {
    let path = o.iq.as_ref().ok_or("no file")?;
    let meta_path = path.with_extension("meta");
    let meta = std::fs::read_to_string(&meta_path).map_err(|e| format!("{}: {e}", meta_path.display()))?;
    let centre = meta_value(&meta, "centre_hz").ok_or("metadata without centre_hz")?;
    let rate = meta_value(&meta, "rate").ok_or("metadata without rate")?;
    if !RATES.iter().any(|&r| (r - rate).abs() < 1.0) {
        return Err(format!("sample rate {rate} not expected"));
    }
    let block = match o.vfo_hz {
        Some(v) => dab::block_at(v).ok_or_else(|| format!("{:.3} MHz is not within a band III block", v / 1e6))?,
        None => dab::nearest_block(centre).ok_or("no block")?,
    };
    println!("dab block: {} {} MHz", block.name, block.mhz());
    if !dab::block_inside(block.hz, centre, rate) {
        return Err(format!("block {} is not wholly inside the recording (centre {:.3} MHz, {:.1} MS/s)", block.name, centre / 1e6, rate / 1e6));
    }
    let mut f = std::fs::File::open(path).map_err(|e| format!("{}: {e}", path.display()))?;
    let mut left = o.seconds.map(|s| (s * rate) as u64 * 2).unwrap_or(u64::MAX);
    let mut dec = DabDecoder::new(rate, centre, block);
    dec.report_units = o.aus.is_some();
    // The station: by sub-channel id (whatever the row; not decoded rows say so).
    if let Some(id) = o.station {
        dec.select(Some(id), None);
    }
    let mut buf = vec![0u8; 2 * o.chunk];
    let mut ib: Vec<i8> = Vec::with_capacity(2 * o.chunk);
    let mut ev = Vec::new();
    let mut audio: Vec<f32> = Vec::new();
    let mut aus: Vec<u8> = Vec::new();
    let mut aus_head = false;
    let mut cpu = 0.0f64;
    let mut seen: Vec<std::sync::Arc<Vec<u8>>> = Vec::new();
    if let Some(d) = &o.pictures {
        std::fs::create_dir_all(d).map_err(|e| format!("{}: {e}", d.display()))?;
    }
    loop {
        let want = (left.min(buf.len() as u64) as usize) & !1;
        if want == 0 {
            break;
        }
        let mut got = 0;
        while got < want {
            let n = f.read(&mut buf[got..want]).map_err(|e| e.to_string())?;
            if n == 0 {
                break;
            }
            got += n;
        }
        let got = got & !1;
        if got == 0 {
            break;
        }
        left -= got as u64;
        ib.clear();
        ib.extend(buf[..got].iter().map(|&v| v as i8));
        let c0 = thread_cpu_s();
        dec.process_iq(&ib, &mut ev);
        dec.take_audio(&mut audio);
        cpu += thread_cpu_s() - c0;
        for e in ev.drain(..) {
            match e {
                DabEvent::Text { time, text } => println!("dab text: {time:.2} s \"{text}\""),
                DabEvent::Unit { params, data } => {
                    if !aus_head {
                        aus_head = true;
                        aus.extend_from_slice(&[params.dac48 as u8, params.sbr as u8, params.stereo as u8, params.ps as u8]);
                    }
                    aus.extend_from_slice(&(data.len() as u16).to_be_bytes());
                    aus.extend_from_slice(&data);
                }
                DabEvent::Tags { time, running, tags } => {
                    for (code, text) in tags {
                        println!("#dabtag;{time:.2};{};{code};{text}", running as u8);
                    }
                }
                // A picture sent again is not a new one.
                DabEvent::Picture { time, picture: p } if !seen.contains(&p.data) => {
                    seen.push(p.data.clone());
                    let size = match etere_dsp::picture::decode(&p.data) {
                        Ok(i) => format!("{}x{}", i.width, i.height),
                        Err(e) => {
                            println!("dab picture not decoded: {e}");
                            "0x0".into()
                        }
                    };
                    let file = format!("{:03}.{}", seen.len(), p.kind);
                    if let Some(d) = &o.pictures {
                        let f = d.join(&file);
                        std::fs::write(&f, &*p.data).map_err(|e| format!("{}: {e}", f.display()))?;
                    }
                    println!("#dabpic;{time:.2};{};{};{};{size};{file}", p.name.replace(';', ","), p.kind, p.data.len());
                }
                DabEvent::Picture { .. } |
                DabEvent::Locked { .. } | DabEvent::Lost { .. } | DabEvent::NoSignal { .. } => {}
            }
        }
        if got < want {
            break;
        }
    }
    dec.flush();
    dec.take_audio(&mut audio);
    let st = dec.stats();
    let pct = if st.fibs > 0 { 100.0 * st.fib_valid as f64 / st.fibs as f64 } else { 0.0 };
    println!("dab sync: frames {}, FIB valid {} of {} ({:.1} %), frequency error {:.0} Hz", st.frames, st.fib_valid, st.fibs, pct, st.freq_hz);
    let ens = dec.ensemble();
    if let Some(eid) = ens.eid {
        println!("dab ensemble: id={eid:04X} label=\"{}\"", ens.label.clone().unwrap_or_default());
    }
    let rows = dec.rows();
    for r in rows.iter().filter(|r| r.subch.is_some()) {
        let sc = r.subch.unwrap_or_else(|| unreachable!());
        let (sound, coding) = match r.kind {
            Kind::DabPlus => dec.sounds().get(&sc.id).map_or(("unknown", "unknown"), |p| (p.sound(), p.coding())),
            _ => ("unknown", "unknown"),
        };
        println!(
            "dab service: sid={} label=\"{}\" kind={} subch={} start={} size={} kbps={} prot=\"{}\" pty={} sound={} coding=\"{}\"",
            r.sid_hex(),
            r.label.clone().unwrap_or_default(),
            r.kind.word(),
            sc.id,
            sc.start,
            sc.size,
            sc.kbps.map_or("unknown".to_string(), |k| k.to_string()),
            sc.prot.label(),
            r.pty.map_or("none".to_string(), |p| p.to_string()),
            sound,
            coding
        );
    }
    if let Some(id) = o.station {
        let row = rows.iter().find(|r| r.subch_id == Some(id));
        match row.map(|r| r.kind) {
            Some(Kind::DabPlus) | None => {
                let a = st.audio;
                let p = a.params.unwrap_or_default();
                println!(
                    "dab audio: subch={id} superframes {}, units valid {} of {}, corrected by RS {} bytes, sbr={} ps={} channels={} rate={}",
                    a.superframes,
                    a.units_valid,
                    a.units,
                    a.rs_bytes,
                    p.sbr as u8,
                    p.ps as u8,
                    if p.stereo { 2 } else { 1 },
                    p.rate()
                );
                println!("dab decoder restarts: {}", a.restarts);
                let m = dec.mot_stats();
                println!("dab pictures: {}, data groups {} valid, {} not, of directory mode {}", seen.len(), m.groups, m.bad_groups, m.directory);
                let air = dec.on_air();
                println!("dab on air: title \"{}\", artist \"{}\"", air.title, air.artist);
                if row.is_none() {
                    println!("dab station: sub-channel {id} is not in the list");
                }
            }
            Some(k) => {
                let what = if k == Kind::Dab { "an old DAB (MP2) service" } else { "a data service" };
                println!("dab station: sub-channel {id} is {what}: listed, not decoded; no audio");
            }
        }
    }
    let pc = if st.stream_s > 0.0 { format!("{:.2} % of a core ({:.2} s of CPU for {:.1} s)", 100.0 * cpu / st.stream_s, cpu, st.stream_s) } else { "-".into() };
    println!("CPU time of the decoder for each second of signal: {pc}");
    if let Some(p) = &o.aus {
        if !aus_head {
            aus.extend_from_slice(&[0, 0, 0, 0]);
        }
        std::fs::write(p, &aus).map_err(|e| format!("{}: {e}", p.display()))?;
    }
    if let Some(p) = &o.wav {
        std::fs::write(p, crate::listen::wav_bytes(&audio, 48_000)).map_err(|e| format!("{}: {e}", p.display()))?;
    }
    Ok(())
}

fn run_synth(args: &[String]) -> Result<(), String> {
    let mut it = args.iter();
    let mut out: Option<PathBuf> = None;
    let mut o = synth::Opts { rate: 2e6, seconds: 20.0, centre_hz: 227.360e6, block_hz: 227.360e6, offset_hz: 0.0, snr_db: None, rs_errors: 0, noise_only: false, seed: 1 };
    let mut centre: Option<f64> = None;
    while let Some(a) = it.next() {
        let mut value = |name: &str| it.next().cloned().ok_or_else(|| format!("{name}: missing value"));
        match a.as_str() {
            "--no-log" => {}
            "--dab-synth" => out = Some(PathBuf::from(value("--dab-synth")?)),
            "--rate" => o.rate = num(&value("--rate")?, "--rate")?,
            "--seconds" => o.seconds = num(&value("--seconds")?, "--seconds")?,
            "--centre-mhz" => centre = Some(num(&value("--centre-mhz")?, "--centre-mhz")? * 1e6),
            "--offset-hz" => o.offset_hz = num(&value("--offset-hz")?, "--offset-hz")?,
            "--snr-db" => o.snr_db = Some(num(&value("--snr-db")?, "--snr-db")?),
            "--rs-errors" => o.rs_errors = num(&value("--rs-errors")?, "--rs-errors")? as usize,
            "--noise-only" => o.noise_only = true,
            "--seed" => o.seed = num(&value("--seed")?, "--seed")? as u64,
            other => return Err(format!("invalid option with --dab-synth: {other}")),
        }
    }
    // Rates may be given in MS/s.
    if o.rate < 1000.0 {
        o.rate *= 1e6;
    }
    if !RATES.iter().any(|&r| (r - o.rate).abs() < 1.0) {
        return Err(format!("sample rate {} not expected", o.rate));
    }
    let out = out.ok_or("--dab-synth wants an output file")?;
    o.centre_hz = centre.unwrap_or(227.360e6);
    o.block_hz = dab::nearest_block(o.centre_hz).map_or(227.360e6, |b| b.hz);
    let file = std::fs::File::create(&out).map_err(|e| format!("{}: {e}", out.display()))?;
    let mut w = std::io::BufWriter::with_capacity(1 << 20, file);
    let mut written = 0u64;
    let mut bytes: Vec<u8> = Vec::new();
    synth::generate(&o, &mut |s: &[i8]| {
        bytes.clear();
        bytes.extend(s.iter().map(|&v| v as u8));
        written += bytes.len() as u64;
        w.write_all(&bytes)
    })
    .map_err(|e| e.to_string())?;
    w.flush().map_err(|e| e.to_string())?;
    let what = if o.noise_only {
        "noise only".to_string()
    } else {
        format!(
            "scene EXAMPLE DAB, block {:.3} MHz, offset {:+.0} Hz, S/N {}, RS errors {} per codeword",
            o.block_hz / 1e6,
            o.offset_hz,
            o.snr_db.map_or("none added".to_string(), |s| format!("{s:.1} dB")),
            o.rs_errors
        )
    };
    let meta = format!(
        "centre_hz={:.0}\nrate={:.0}\nlna=0\nvga=0\namp=0\nvfo_hz={:.0}\nseconds={:.3}\nbytes={written}\ndropped_blocks=0\nunix_time=0\nsynthetic=dab {what}\n",
        o.centre_hz,
        o.rate,
        o.block_hz,
        written as f64 / 2.0 / o.rate
    );
    std::fs::write(out.with_extension("meta"), meta).map_err(|e| e.to_string())?;
    println!("written {} ({:.1} s at {:.1} MS/s, {what})", out.display(), written as f64 / 2.0 / o.rate, o.rate / 1e6);
    Ok(())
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
