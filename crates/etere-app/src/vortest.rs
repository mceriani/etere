//! `--vor-test`: the radio beacons of a recording, as fast as it can
//! (command line only), through the engine's own channel and worker part.
//!
//! `etere --vor-test --iq-file <f.iq> --vfo <MHz>[,<MHz>...] [--seconds s] [--ppm x] [--rx-pos lat,lon]`:
//! the recording is played once for each frequency, the list goes on.

use std::io::{Read, Seek};
use std::path::PathBuf;
use std::process::ExitCode;

use etere_dsp::digital::WORK_RATE;
use etere_dsp::Ddc;

use crate::engine::digital::DigitalShared;
use crate::engine::vor::{VorIn, VorPart};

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
    let (mut iq, mut vfos, mut seconds, mut ppm, mut rx) = (None, Vec::new(), f64::INFINITY, 0.0, None);
    let mut it = args.iter();
    while let Some(a) = it.next() {
        let mut value = || it.next().cloned().ok_or_else(|| format!("{a}: missing value"));
        let num = |v: &str| v.trim().parse::<f64>().map_err(|_| format!("{a}: invalid value: {v}"));
        match a.as_str() {
            "--vor-test" | "--no-log" => {}
            "--iq-file" => iq = Some(PathBuf::from(value()?)),
            "--vfo" => vfos = value()?.split(',').map(|v| num(v).map(|m| m * 1e6)).collect::<Result<_, _>>()?,
            "--seconds" => seconds = num(&value()?)?,
            "--ppm" => ppm = num(&value()?)?,
            "--rx-pos" => {
                let v = value()?;
                let (a, o) = v.split_once(',').ok_or("--rx-pos wants lat,lon")?;
                rx = Some((num(a)?, num(o)?));
            }
            other => return Err(format!("invalid option with --vor-test: {other}")),
        }
    }
    let Some(iq) = iq.filter(|_| !vfos.is_empty()) else { return Err("--vor-test wants --iq-file <file.iq> --vfo <MHz>[,<MHz>...]".into()) };
    let meta_path = iq.with_extension("meta");
    let meta = std::fs::read_to_string(&meta_path).map_err(|e| format!("{}: {e}", meta_path.display()))?;
    let get = |k: &str| meta.lines().find_map(|l| l.strip_prefix(k)?.strip_prefix('=')?.trim().parse::<f64>().ok());
    let nominal = get("centre_hz").ok_or("centre_hz missing from the .meta")?;
    let rate = get("rate").filter(|r| *r >= 100e3).ok_or("rate missing from the .meta")?;
    // Asked for the nominal frequency, a fast oscillator gives a higher one.
    let centre = nominal * (1.0 + ppm * 1e-6);
    let start = get("start_unix_ms").map(|ms| ms / 1e3).or_else(|| Some(get("unix_time")? - get("seconds")?)).unwrap_or(0.0);
    let mut f = std::fs::File::open(&iq).map_err(|e| format!("{}: {e}", iq.display()))?;
    let shared = DigitalShared::new();
    shared.vor.keep_lines();
    *shared.rx_pos.lock().unwrap_or_else(|p| p.into_inner()) = rx;
    let mut part = VorPart::default();
    let (mut raw, mut x, mut y) = (vec![0u8; BLOCK], vec![0i8; BLOCK], Vec::new());
    for (gen, &vfo) in vfos.iter().enumerate() {
        if (vfo - centre).abs() + 15e3 > rate / 2.0 {
            return Err(format!("the frequency {:.6} MHz is not in the recording ({:.3} MHz +- {:.3} MHz)", vfo / 1e6, centre / 1e6, rate / 2e6));
        }
        f.rewind().map_err(|e| e.to_string())?;
        let mut ddc = Ddc::new(rate, WORK_RATE, vfo - centre);
        let mut done = 0u64;
        while (done as f64) < seconds * rate {
            let mut got = 0;
            while got < BLOCK {
                match f.read(&mut raw[got..]).map_err(|e| e.to_string())? {
                    0 => break,
                    n => got += n,
                }
            }
            let got = got & !1;
            if got == 0 {
                break;
            }
            for (d, &s) in x.iter_mut().zip(&raw[..got]) {
                *d = s as i8;
            }
            y.clear();
            ddc.process(&x[..got], &mut y);
            let n = got as u64 / 2;
            part.block(&VorIn { gen: gen as u64, samples: &y, rate: ddc.output_rate(), first: done, n, input_rate: rate, tuned_hz: vfo, unix: start + done as f64 / rate }, &shared);
            done += n;
        }
    }
    shared.vor.print();
    Ok(())
}
