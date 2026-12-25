//! `--hfdl-test`: the HFDL messages of a recording, as fast as it can
//! (command line only), through the engine's own channels, slice and
//! worker part.
//!
//! `etere --hfdl-test --iq-file <f.iq> --vfo <MHz> [--seconds s] [--ppm x]`

use std::io::Read;
use std::path::PathBuf;
use std::process::ExitCode;

use crate::engine::digital::DigitalShared;
use crate::engine::hfdl::{HfdlPart, Slicer};

/// IQ bytes per block (about 16 ms at 2 MS/s, as the engine's).
const BLOCK: usize = 1 << 16;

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
    let mut r = Recording::open(args, "--hfdl-test", 3_000.0)?;
    let shared = DigitalShared::new();
    shared.hfdl.keep_bursts();
    let (mut slicer, mut part) = (Slicer::default(), HfdlPart::default());
    let (rate, centre, vfo) = (r.rate as u32, r.centre.round() as u64, r.vfo);
    while let Some((iq, unix)) = r.next()? {
        let s = slicer.feed(iq, rate, centre, vfo, &shared.hfdl);
        part.block(&s, unix, &shared);
    }
    part.finish(&shared);
    shared.hfdl.print();
    Ok(())
}

/// A recording read block by block (never whole in memory).
pub struct Recording {
    f: std::fs::File,
    pub rate: f64,
    pub centre: f64,
    pub vfo: f64,
    /// Clock of its first sample, unix s; samples to read, and read.
    start: f64,
    want: f64,
    done: u64,
    raw: Vec<u8>,
    x: Vec<i8>,
}

impl Recording {
    /// `--iq-file <f.iq> --vfo <MHz> [--seconds s] [--ppm x]`; `name`: the
    /// test's own option; `half_hz`: what must fit beside the frequency.
    pub fn open(args: &[String], name: &str, half_hz: f64) -> Result<Recording, String> {
        let (mut iq, mut vfo, mut seconds, mut ppm) = (None, None, f64::INFINITY, 0.0);
        let mut it = args.iter();
        while let Some(a) = it.next() {
            let mut value = || it.next().cloned().ok_or_else(|| format!("{a}: missing value"));
            let num = |v: String| v.replace(',', ".").parse::<f64>().map_err(|_| format!("{a}: invalid value: {v}"));
            match a.as_str() {
                a if a == name || a == "--no-log" => {}
                "--iq-file" => iq = Some(PathBuf::from(value()?)),
                "--vfo" => vfo = Some(num(value()?)? * 1e6),
                "--seconds" => seconds = num(value()?)?,
                "--ppm" => ppm = num(value()?)?,
                other => return Err(format!("invalid option with {name}: {other}")),
            }
        }
        let (Some(iq), Some(vfo)) = (iq, vfo) else { return Err(format!("{name} wants --iq-file <file.iq> --vfo <MHz>")) };
        let meta_path = iq.with_extension("meta");
        let meta = std::fs::read_to_string(&meta_path).map_err(|e| format!("{}: {e}", meta_path.display()))?;
        let get = |k: &str| meta.lines().find_map(|l| l.strip_prefix(k)?.strip_prefix('=')?.trim().parse::<f64>().ok());
        let nominal = get("centre_hz").ok_or("centre_hz missing from the .meta")?;
        let rate = get("rate").filter(|r| *r >= 100e3).ok_or("rate missing from the .meta")?;
        // Asked for the nominal frequency, a fast oscillator gives a higher one.
        let centre = nominal * (1.0 + ppm * 1e-6);
        if (vfo - centre).abs() + half_hz > rate / 2.0 {
            return Err(format!("the frequency {:.6} MHz is not in the recording ({:.3} MHz +- {:.3} MHz)", vfo / 1e6, centre / 1e6, rate / 2e6));
        }
        let start = get("start_unix_ms").map(|ms| ms / 1e3).or_else(|| Some(get("unix_time")? - get("seconds")?)).unwrap_or(0.0);
        let f = std::fs::File::open(&iq).map_err(|e| format!("{}: {e}", iq.display()))?;
        Ok(Recording { f, rate, centre, vfo, start, want: seconds * rate, done: 0, raw: vec![0u8; BLOCK], x: vec![0i8; BLOCK] })
    }

    /// The next block and the clock of its first sample; None at the end.
    pub fn next(&mut self) -> Result<Option<(&[i8], f64)>, String> {
        if self.done as f64 >= self.want {
            return Ok(None);
        }
        let mut got = 0;
        while got < BLOCK {
            match self.f.read(&mut self.raw[got..]).map_err(|e| e.to_string())? {
                0 => break,
                n => got += n,
            }
        }
        let got = got & !1;
        if got == 0 {
            return Ok(None);
        }
        for (d, &s) in self.x.iter_mut().zip(&self.raw[..got]) {
            *d = s as i8;
        }
        let unix = self.start + self.done as f64 / self.rate;
        self.done += got as u64 / 2;
        Ok(Some((&self.x[..got], unix)))
    }
}
