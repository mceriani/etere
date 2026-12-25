//! `--meteor-test`: the Meteor-M (LRPT) receiver on a recording, as fast as
//! it goes (command line only).
//!
//! `etere --meteor-test --iq-file <f.iq> --signal-mhz <f> --out <prefix> [--chunk n] [--seconds s]`
//!
//! One `meteor pass <n>: ...` line per pass with `<prefix>_<n>_<apid>.pgm`
//! (one per channel) and `<prefix>_<n>.png` (the colour view); the last line
//! gives the decoder's CPU and memory.

use std::io::Read;
use std::path::PathBuf;
use std::process::ExitCode;
use std::time::Instant;

use etere_dsp::meteor::image::PassImage;
use etere_dsp::meteor::{MeteorConfig, MeteorDecoder, MeteorEvent};

use crate::engine::meteor::{apply_event, pass_line, write_pass_files};

#[derive(Default)]
struct Opts {
    iq: Option<PathBuf>,
    signal_hz: Option<f64>,
    out: Option<PathBuf>,
    chunk: Option<usize>,
    seconds: Option<f64>,
}

fn parse(args: &[String]) -> Result<Opts, String> {
    let mut o = Opts::default();
    let mut it = args.iter();
    let num = |v: &str, name: &str| v.replace(',', ".").parse::<f64>().map_err(|_| format!("{name}: invalid value: {v}"));
    while let Some(a) = it.next() {
        let mut value = |name: &str| it.next().cloned().ok_or_else(|| format!("{name}: missing value"));
        match a.as_str() {
            "--meteor-test" | "--no-log" => {}
            "--iq-file" => o.iq = Some(PathBuf::from(value("--iq-file")?)),
            "--signal-mhz" => o.signal_hz = Some(num(&value("--signal-mhz")?, "--signal-mhz")? * 1e6),
            "--out" => o.out = Some(PathBuf::from(value("--out")?)),
            "--chunk" => o.chunk = Some(num(&value("--chunk")?, "--chunk")?.clamp(1.0, 1e8) as usize),
            "--seconds" => o.seconds = Some(num(&value("--seconds")?, "--seconds")?),
            other => return Err(format!("invalid option with --meteor-test: {other}")),
        }
    }
    if o.iq.is_none() || o.signal_hz.is_none() || o.out.is_none() {
        return Err("--meteor-test wants --iq-file <file.iq> --signal-mhz <MHz> --out <prefix>".into());
    }
    Ok(o)
}

fn meta_value(meta: &str, key: &str) -> Option<f64> {
    meta.lines().find_map(|l| l.strip_prefix(key)?.strip_prefix('=')?.trim().parse().ok())
}

pub fn run(args: &[String]) -> ExitCode {
    match parse(args).and_then(|o| decode(&o)) {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            println!("ERROR: {e}");
            ExitCode::from(2)
        }
    }
}

fn decode(o: &Opts) -> Result<(), String> {
    let path = o.iq.as_ref().expect("checked");
    let out = o.out.as_ref().expect("checked");
    let meta_path = path.with_extension("meta");
    let meta = std::fs::read_to_string(&meta_path).map_err(|e| format!("{}: {e}", meta_path.display()))?;
    let centre = meta_value(&meta, "centre_hz").ok_or("metadata without centre_hz")?;
    let rate = meta_value(&meta, "rate").ok_or("metadata without rate")?;
    let signal = o.signal_hz.expect("checked");
    let mut f = std::fs::File::open(path).map_err(|e| format!("{}: {e}", path.display()))?;
    let mut left = o.seconds.map_or(u64::MAX, |s| (s * rate * 2.0) as u64);
    let chunk = o.chunk.unwrap_or(262_144);
    let mut dec = MeteorDecoder::new(MeteorConfig { rate, offset_hz: signal - centre });
    let mut buf = vec![0u8; 2 * chunk];
    let mut ev: Vec<MeteorEvent> = Vec::new();
    let mut img = PassImage::new();
    let (mut n, mut cpu, mut samples, mut largest) = (0u64, 0.0f64, 0u64, 0usize);
    let finish = |dec: &MeteorDecoder, img: &mut PassImage, n: &mut u64, largest: &mut usize| {
        if let Some(stats) = dec.last_pass() {
            *n += 1;
            *largest = (*largest).max(img.heap_bytes());
            println!("{}", pass_line(*n, stats, img));
            if let Err(e) = write_pass_files(out, *n, img) {
                println!("ERROR: files of pass {n} not written: {e}");
            }
        }
        *img = PassImage::new();
    };
    loop {
        let want = ((left.min(buf.len() as u64)) as usize) & !1;
        if want == 0 {
            break;
        }
        let mut got = 0;
        while got < want {
            let k = f.read(&mut buf[got..want]).map_err(|e| e.to_string())?;
            if k == 0 {
                break;
            }
            got += k;
        }
        let got = got & !1;
        if got == 0 {
            break;
        }
        left -= got as u64;
        samples += got as u64 / 2;
        // SAFETY-free reinterpretation: i8 and u8 have the same size.
        let iq: Vec<i8> = buf[..got].iter().map(|&b| b as i8).collect();
        let t = Instant::now();
        dec.process_iq(&iq, &mut ev);
        cpu += t.elapsed().as_secs_f64();
        for e in ev.drain(..) {
            if matches!(e, MeteorEvent::PassEnded { .. }) {
                finish(&dec, &mut img, &mut n, &mut largest);
            } else {
                apply_event(&mut img, &e);
            }
        }
        if got < want {
            break;
        }
    }
    dec.end_pass(&mut ev);
    for e in ev.drain(..) {
        if matches!(e, MeteorEvent::PassEnded { .. }) {
            finish(&dec, &mut img, &mut n, &mut largest);
        }
    }
    let secs = samples as f64 / rate;
    // Memory: the decoder at its largest plus two passes of the largest size
    // (the window keeps the current pass and the one before).
    let mem = dec.peak_heap_bytes() + 2 * largest;
    println!(
        "meteor: {n} passes, decoder CPU {:.2} % of a core for each second of signal, memory {:.1} MB (decoder {:.1} MB, two passes of this size {:.1} MB)",
        100.0 * cpu / secs.max(1e-9),
        mem as f64 / 1048576.0,
        dec.peak_heap_bytes() as f64 / 1048576.0,
        2.0 * largest as f64 / 1048576.0
    );
    Ok(())
}
