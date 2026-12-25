//! `--rds-test`: what an FM station of a recording says of itself, through the
//! real receiver in WFM, as fast as it can (command line only).
//!
//! `etere --rds-test --iq-file <f.iq> --vfo <MHz> [--seconds s] --no-log`

use std::io::Read;
use std::path::PathBuf;
use std::process::ExitCode;

use etere_dsp::plus::OnAir;
use etere_dsp::rds::{tables, RdsState};
use etere_dsp::{Mode, Receiver};

/// IQ bytes per block.
const BLOCK: usize = 1 << 17;

pub fn run(args: &[String]) -> ExitCode {
    match decode(args) {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            println!("ERROR: {e}");
            ExitCode::from(2)
        }
    }
}

/// One line per value present (`#rds;<what>;<value>`), read by the checks.
pub fn print_lines(r: &RdsState) {
    let line = |k: &str, v: &str| {
        if !v.is_empty() {
            println!("#rds;{k};{v}");
        }
    };
    let bit = |b: Option<bool>| b.map_or(String::new(), |b| (b as u8).to_string());
    line("pi", &r.pi.map_or(String::new(), |p| format!("{p:04X}")));
    line("ps", r.ps.as_deref().unwrap_or_default());
    line("pty", tables::pty_name(r.pty).unwrap_or_default());
    line("tp", &bit(r.traffic));
    line("ta", &bit(r.traffic.map(|_| r.announcement)));
    line("stereo", &bit(r.stereo));
    line("af", &r.other_khz.iter().map(|&k| format!("{:.1}", k as f64 / 1e3)).collect::<Vec<_>>().join(","));
    if let Some(c) = r.clock {
        line("clock", &format!("{};{}", c.label(), r.clock_ahead_min.map_or("-".to_string(), |m| m.to_string())));
    }
    line("country", r.country.unwrap_or_default());
    line("ptyn", &r.type_name);
    line("rt", &r.text);
    line("title", &r.on_air.title);
    line("artist", &r.on_air.artist);
    for (code, text) in &r.on_air.tags {
        println!("#rds;tag;{code};{text}");
    }
    println!("#rds;blocks;{};{}", r.good_blocks, r.total_blocks);
}

/// Prints title and artist each time they change.
#[derive(Default)]
pub struct Titles(String, String);

impl Titles {
    pub fn seen(&mut self, s: f64, a: &OnAir) {
        if self.0 != a.title || self.1 != a.artist {
            (self.0, self.1) = (a.title.clone(), a.artist.clone());
            println!("#rdstitle;{s:.1};{};{}", self.0.replace(';', ","), self.1.replace(';', ","));
        }
    }
}

fn decode(args: &[String]) -> Result<(), String> {
    let (mut iq, mut vfo, mut seconds) = (None, None, f64::INFINITY);
    let mut it = args.iter();
    while let Some(a) = it.next() {
        let mut value = || it.next().cloned().ok_or_else(|| format!("{a}: missing value"));
        let num = |v: &str| v.replace(',', ".").parse::<f64>().map_err(|_| format!("{a}: invalid value: {v}"));
        match a.as_str() {
            "--rds-test" | "--no-log" => {}
            "--iq-file" => iq = Some(PathBuf::from(value()?)),
            "--vfo" => vfo = Some(num(&value()?)? * 1e6),
            "--seconds" => seconds = num(&value()?)?,
            other => return Err(format!("invalid option with --rds-test: {other}")),
        }
    }
    let (Some(iq), Some(vfo)) = (iq, vfo) else { return Err("--rds-test wants --iq-file <file.iq> --vfo <MHz>".into()) };
    let rec = crate::source::file::load(&iq)?;
    let (centre, rate) = (rec.centre_hz as f64, rec.rate as f64);
    if (vfo - centre).abs() + 100e3 > rate / 2.0 {
        return Err(format!("the frequency {:.3} MHz is not in the recording ({:.3} MHz +- {:.3} MHz)", vfo / 1e6, centre / 1e6, rate / 2e6));
    }
    let mut f = std::fs::File::open(&iq).map_err(|e| format!("{}: {e}", iq.display()))?;
    let mut rx = Receiver::new(rec.rate);
    rx.set_mode(Mode::Wfm);
    rx.set_offset(vfo - centre);
    rx.set_rds_frequency(vfo);
    let (mut raw, mut x, mut audio) = (vec![0u8; BLOCK], vec![0i8; BLOCK], Vec::new());
    let (mut done, mut gen, mut titles) = (0u64, 0, Titles::default());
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
        audio.clear();
        rx.process(&x[..got], &mut audio);
        done += got as u64 / 2;
        if let Some(d) = rx.rds().filter(|d| d.generation() != gen) {
            gen = d.generation();
            titles.seen(done as f64 / rate, &d.state().on_air);
        }
    }
    let mut r = rx.rds().map(|d| d.state()).ok_or("no RDS at this sample rate")?;
    if let (Some(c), Some(t)) = (r.clock, rec.start_unix) {
        r.clock_ahead_min = Some(crate::engine::clock_ahead(&c, t + done as f64 / rate));
    }
    print_lines(&r);
    Ok(())
}
