//! `--fax-test`: the weather faxes of an audio file (command line only).
//!
//! `etere --fax-test --wav <audio.wav> --out <folder> [--block n]`

use std::path::PathBuf;
use std::process::ExitCode;
use std::time::Instant;

use etere_dsp::fax::{Event, FaxDecoder, LINE_S};

use crate::engine::fax::{cost_line, write_test_file};

pub fn run(args: &[String]) -> ExitCode {
    match decode(args) {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            println!("ERROR: {e}");
            ExitCode::from(2)
        }
    }
}

fn decode(args: &[String]) -> Result<(), String> {
    let (mut wav, mut out, mut block) = (None, None, None);
    let mut it = args.iter();
    while let Some(a) = it.next() {
        let mut value = || it.next().cloned().ok_or_else(|| format!("{a}: missing value"));
        match a.as_str() {
            "--fax-test" | "--no-log" => {}
            "--wav" => wav = Some(PathBuf::from(value()?)),
            "--out" => out = Some(PathBuf::from(value()?)),
            "--block" => block = Some(value()?.parse::<usize>().ok().filter(|&n| n > 0).ok_or("--block: invalid value")?),
            other => return Err(format!("invalid option with --fax-test: {other}")),
        }
    }
    let (Some(wav), Some(out)) = (wav, out) else { return Err("--fax-test wants --wav <audio.wav> --out <folder>".into()) };
    let (audio, rate) = crate::dmrtest::read_wav(&wav)?;
    if !(8_000.0..=48_000.0).contains(&rate) {
        return Err(format!("sample rate {rate} Hz: 8000 to 48000 Hz"));
    }
    let block = block.unwrap_or((rate / 20.0) as usize);
    let mut d = FaxDecoder::new(rate);
    let mut ev = Vec::new();
    let mut lines = Vec::new();
    let mut n = 0u64;
    let mut kept = 0usize;
    // Time spent, in all and in each half second of audio (a line).
    let (mut cpu, mut worst, mut line) = (0.0f64, 0.0f64, (0usize, 0.0f64));
    let mut at = 0usize;
    for c in audio.chunks(block).map(Some).chain([None]) {
        let t = Instant::now();
        match c {
            Some(c) => d.process(c, &mut ev),
            None => d.flush(&mut ev),
        }
        // What the engine does for the window: the lines drawn as they come.
        for e in &ev {
            if let (Event::Lines { first, last }, Some(_)) = (e, d.live()) {
                lines.resize((last - first) * etere_dsp::fax::WIDTH, 0);
                d.draw(*first, *last, &mut lines);
            }
        }
        let s = t.elapsed().as_secs_f64();
        cpu += s;
        at += c.map_or(0, <[f32]>::len);
        let k = (at as f64 / rate / LINE_S) as usize;
        line = if k == line.0 { (k, line.1 + s) } else { (k, s) };
        worst = worst.max(line.1);
        for e in ev.drain(..) {
            if let Event::Ended(p) = e {
                n += 1;
                kept = kept.max(p.grey.len());
                println!("{}", write_test_file(&out, n, &p.info, &p.grey));
            }
        }
    }
    println!("{}", cost_line(n, cpu, worst, audio.len() as f64 / rate, d.peak_heap_bytes(), kept));
    Ok(())
}
