//! `--sstv-test`: SSTV pictures of an audio file, and `--sstv-synth`, the
//! test transmitter (command line only).
//!
//! `etere --sstv-test --wav <audio.wav> --out <prefix> [--block n]`
//! `etere --sstv-synth <out.wav> --sstv-mode <code> [--offset-hz f] [--clock-ppm p] [--snr-db s] [--skip-s t] [--no-header] --ref <ref.ppm>`

use std::path::PathBuf;
use std::process::ExitCode;
use std::time::Instant;

use etere_dsp::sstv::synth::{test_picture, transmit, TxOptions};
use etere_dsp::sstv::{Event, Mode, SstvDecoder};

use crate::engine::sstv::{write_ppm, write_test_files, KEEP};

#[derive(Default)]
struct Opts {
    wav: Option<PathBuf>,
    out: Option<PathBuf>,
    block: Option<usize>,
    synth: Option<PathBuf>,
    mode: Option<String>,
    tx: TxOptions,
    reference: Option<PathBuf>,
}

fn parse(args: &[String]) -> Result<Opts, String> {
    let mut o = Opts::default();
    let mut it = args.iter();
    let num = |v: &str, name: &str| v.replace(',', ".").parse::<f64>().map_err(|_| format!("{name}: invalid value: {v}"));
    while let Some(a) = it.next() {
        let mut value = |name: &str| it.next().cloned().ok_or_else(|| format!("{name}: missing value"));
        match a.as_str() {
            "--sstv-test" | "--no-log" => {}
            "--wav" => o.wav = Some(PathBuf::from(value("--wav")?)),
            "--out" => o.out = Some(PathBuf::from(value("--out")?)),
            "--block" => o.block = Some(num(&value("--block")?, "--block")?.max(1.0) as usize),
            "--sstv-synth" => o.synth = Some(PathBuf::from(value("--sstv-synth")?)),
            "--sstv-mode" => o.mode = Some(value("--sstv-mode")?),
            "--offset-hz" => o.tx.offset_hz = num(&value("--offset-hz")?, "--offset-hz")?,
            "--clock-ppm" => o.tx.clock_ppm = num(&value("--clock-ppm")?, "--clock-ppm")?,
            "--snr-db" => o.tx.snr_db = Some(num(&value("--snr-db")?, "--snr-db")?),
            "--skip-s" => o.tx.skip_s = num(&value("--skip-s")?, "--skip-s")?,
            "--no-header" => o.tx.header = false,
            "--ref" => o.reference = Some(PathBuf::from(value("--ref")?)),
            other => return Err(format!("invalid option with --sstv-test / --sstv-synth: {other}")),
        }
    }
    if o.synth.is_none() && (o.wav.is_none() || o.out.is_none()) {
        return Err("--sstv-test wants --wav <audio.wav> --out <prefix>; --sstv-synth <out.wav> wants --sstv-mode <code> --ref <ref.ppm>".into());
    }
    Ok(o)
}

pub fn run(args: &[String]) -> ExitCode {
    let r = parse(args).and_then(|o| if o.synth.is_some() { synth(&o) } else { decode(&o) });
    match r {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            println!("ERROR: {e}");
            ExitCode::from(2)
        }
    }
}

fn decode(o: &Opts) -> Result<(), String> {
    let (wav, out) = (o.wav.as_ref().expect("checked"), o.out.as_ref().expect("checked"));
    let (audio, rate) = crate::dmrtest::read_wav(wav)?;
    if !(8_000.0..=48_000.0).contains(&rate) {
        return Err(format!("sample rate {rate} Hz: 8000 to 48000 Hz"));
    }
    let block = o.block.unwrap_or((rate / 20.0) as usize);
    let mut d = SstvDecoder::new(rate);
    let mut ev = Vec::new();
    let mut n = 0u64;
    let mut cpu = 0.0f64;
    let mut largest = 0usize;
    let mut handle = |ev: &mut Vec<Event>, n: &mut u64| {
        for e in ev.drain(..) {
            if let Event::Ended(p) = e {
                *n += 1;
                largest = largest.max(p.rgb.len());
                println!("{}", write_test_files(out, *n, &p.info, &p.rgb));
            }
        }
    };
    for c in audio.chunks(block) {
        let t = Instant::now();
        d.process(c, &mut ev);
        cpu += t.elapsed().as_secs_f64();
        handle(&mut ev, &mut n);
    }
    let t = Instant::now();
    d.flush(&mut ev);
    cpu += t.elapsed().as_secs_f64();
    handle(&mut ev, &mut n);
    let secs = audio.len() as f64 / rate;
    // Memory: the decoder at its largest, and the window's worst case of
    // pictures kept (KEEP of the largest size received).
    let mem = d.peak_heap_bytes() + KEEP * largest;
    println!(
        "sstv: {n} pictures, decoder CPU {:.2} % of a core for each second of audio, memory {:.1} MB (decoder {:.2} MB, {KEEP} pictures of this size kept {:.1} MB)",
        100.0 * cpu / secs.max(1e-9),
        mem as f64 / 1048576.0,
        d.peak_heap_bytes() as f64 / 1048576.0,
        (KEEP * largest) as f64 / 1048576.0
    );
    Ok(())
}

fn synth(o: &Opts) -> Result<(), String> {
    let path = o.synth.as_ref().expect("checked");
    let code = o.mode.as_deref().ok_or("--sstv-synth wants --sstv-mode <code>")?;
    let m = Mode::by_code(code).ok_or_else(|| format!("unknown mode {code} ({})", etere_dsp::sstv::MODES.iter().map(|m| m.code).collect::<Vec<_>>().join(", ")))?;
    let img = test_picture(m.width, m.height);
    let audio = transmit(m, &img, &o.tx);
    let mut b = Vec::with_capacity(44 + audio.len() * 2);
    let data = (audio.len() * 2) as u32;
    let rate = o.tx.rate as u32;
    b.extend_from_slice(b"RIFF");
    b.extend_from_slice(&(36 + data).to_le_bytes());
    b.extend_from_slice(b"WAVEfmt ");
    b.extend_from_slice(&16u32.to_le_bytes());
    b.extend_from_slice(&1u16.to_le_bytes());
    b.extend_from_slice(&1u16.to_le_bytes());
    b.extend_from_slice(&rate.to_le_bytes());
    b.extend_from_slice(&(rate * 2).to_le_bytes());
    b.extend_from_slice(&2u16.to_le_bytes());
    b.extend_from_slice(&16u16.to_le_bytes());
    b.extend_from_slice(b"data");
    b.extend_from_slice(&data.to_le_bytes());
    for v in &audio {
        b.extend_from_slice(&((v * 32767.0).round().clamp(-32768.0, 32767.0) as i16).to_le_bytes());
    }
    std::fs::write(path, b).map_err(|e| format!("{}: {e}", path.display()))?;
    if let Some(r) = &o.reference {
        write_ppm(r, m.width, m.height, &img).map_err(|e| format!("{}: {e}", r.display()))?;
    }
    println!(
        "{}: {} ({}), {}x{}, {:.2} s at {} Hz, offset {:+} Hz, clock {:+} ppm, {}{}",
        path.display(),
        m.name,
        m.code,
        m.width,
        m.height,
        audio.len() as f64 / o.tx.rate,
        rate,
        o.tx.offset_hz,
        o.tx.clock_ppm,
        o.tx.snr_db.map_or("no noise".to_string(), |s| format!("S/N {s} dB in 3 kHz")),
        if o.tx.skip_s > 0.0 { format!(", first {} s not sent", o.tx.skip_s) } else { String::new() }
    );
    Ok(())
}
