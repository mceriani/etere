//! Runs the streaming (or quick) classifier at many VFOs over one raw IQ
//! capture, restarting it after every verdict, and prints every verdict.
//!
//! ```text
//! classify_grid <file.iq> (--vfos <MHz,MHz,..> | --grid <start,stop,step MHz>)
//!               [--width <Hz>] [--hint am|nfm] [--threads <n>] [--quick <s>]
//!               [--seconds <s>] [--from <s>] [--plausible nfm,am,...]
//! ```
//! One line per verdict: VFO, signal time, kind, confidence, runner-up, SNR,
//! occupied band, centre offset, AM/PM balance, envelope index, carrier
//! fraction; "rejected" lines for analyses that found nothing at the VFO.

use std::io::{Read, Seek, SeekFrom};

use etere_dsp::classify::{Classification, Classifier, ClassifierState, SignalKind};
use etere_dsp::Mode;

fn arg(args: &[String], name: &str) -> Option<String> {
    args.iter().position(|a| a == name).and_then(|i| args.get(i + 1)).cloned()
}

fn line(vfo: f64, t: f64, tag: &str, r: &Classification) -> String {
    let f = &r.features;
    format!(
        "{:.4} t {:6.2} {tag} {:?} conf {:.2} ru {:?} mode {:?}{} snr {:.1} occ {:.0} [{:.0}..{:.0}] centre {:?} am/pm {:+.1} (am {:.1} pm {:.1} tone {:.1} fsnr {:.1}) env {:.3} car {:.2} sym {:.1}",
        vfo / 1e6,
        t,
        r.kind,
        r.confidence,
        r.runner_up,
        r.mode,
        if r.decided_by_hint { " (hint)" } else { "" },
        r.snr_db,
        r.occupied_bw_hz,
        f.occupied_lo_hz,
        f.occupied_hi_hz,
        r.centre_offset_hz.map(|c| c.round()),
        f.am_pm_db,
        f.am_band_db,
        f.pm_band_db,
        f.ampm_noise_db,
        f.filter_snr_db,
        f.envelope_mod_index,
        f.carrier_fraction,
        f.symmetry_db
    )
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let path = args[1].clone();
    let meta = std::fs::read_to_string(std::path::Path::new(&path).with_extension("meta")).expect("meta");
    let get = |k: &str| meta.lines().find_map(|l| l.strip_prefix(&format!("{k}="))).map(|v| v.to_string()).unwrap();
    let centre: f64 = get("centre_hz").parse().unwrap();
    let rate: u32 = get("rate").parse().unwrap();
    let mut vfos: Vec<f64> = Vec::new();
    if let Some(v) = arg(&args, "--vfos") {
        vfos.extend(v.split(',').map(|x| x.trim().replace(',', ".").parse::<f64>().unwrap() * 1e6));
    }
    if let Some(g) = arg(&args, "--grid") {
        let p: Vec<f64> = g.split(',').map(|x| x.parse::<f64>().unwrap()).collect();
        let n = ((p[1] - p[0]) / p[2]).round() as i64;
        vfos.extend((0..=n).map(|k| (p[0] + k as f64 * p[2]) * 1e6));
    }
    let width: Option<f64> = arg(&args, "--width").map(|v| v.parse().unwrap());
    let hint = match arg(&args, "--hint").as_deref() {
        Some("am") => Some(Mode::Am),
        Some("none") => None,
        _ => Some(Mode::Nfm),
    };
    let quick: Option<f64> = arg(&args, "--quick").map(|v| v.parse().unwrap());
    let threads: usize = arg(&args, "--threads").map(|v| v.parse().unwrap()).unwrap_or(3);
    let secs: f64 = arg(&args, "--seconds").map(|v| v.parse().unwrap()).unwrap_or(1e9);
    let from: f64 = arg(&args, "--from").map(|v| v.parse().unwrap()).unwrap_or(0.0);
    let plausible: Vec<SignalKind> = arg(&args, "--plausible")
        .map(|v| {
            v.split(',')
                .map(|k| match k {
                    "nfm" => SignalKind::Nfm,
                    "am" => SignalKind::Am,
                    "usb" => SignalKind::Usb,
                    "lsb" => SignalKind::Lsb,
                    "wfm" => SignalKind::Wfm,
                    "tetra" => SignalKind::Tetra,
                    "carrier" => SignalKind::Carrier,
                    _ => SignalKind::Digital,
                })
                .collect()
        })
        .unwrap_or_default();
    let chunks: Vec<Vec<f64>> = vfos.chunks(vfos.len().div_ceil(threads.max(1)).max(1)).map(|c| c.to_vec()).collect();
    let results: Vec<Vec<String>> = std::thread::scope(|sc| {
        let hs: Vec<_> = chunks
            .iter()
            .map(|group| {
                let path = path.clone();
                let plausible = plausible.clone();
                sc.spawn(move || {
                    let make = |v: f64| {
                        let mut c = match quick {
                            Some(d) => Classifier::quick(rate, v - centre, hint, d),
                            None => Classifier::new(rate, v - centre, hint),
                        };
                        if let Some(w) = width {
                            c.set_channel_width(w);
                        }
                        if !plausible.is_empty() {
                            c.set_plausible(&plausible);
                        }
                        c
                    };
                    let mut cls: Vec<Classifier> = group.iter().map(|&v| make(v)).collect();
                    let mut rej: Vec<Option<Classification>> = vec![None; group.len()];
                    let mut out = Vec::new();
                    let mut file = std::fs::File::open(&path).unwrap();
                    file.seek(SeekFrom::Start((from * rate as f64) as u64 * 2)).unwrap();
                    let total = (secs * rate as f64 * 2.0) as u64;
                    let mut buf = vec![0u8; 262_144];
                    let mut done = 0u64;
                    while done < total {
                        let want = 262_144.min((total - done) as usize);
                        let n = file.read(&mut buf[..want]).unwrap();
                        if n == 0 {
                            break;
                        }
                        let iq: &[i8] = unsafe { std::slice::from_raw_parts(buf.as_ptr() as *const i8, n & !1) };
                        done += n as u64;
                        let t = from + done as f64 / 2.0 / rate as f64;
                        for (i, c) in cls.iter_mut().enumerate() {
                            let st = c.push(iq);
                            if let Some(r) = c.debug_last_rejected() {
                                if rej[i] != Some(r) {
                                    rej[i] = Some(r);
                                    out.push(line(group[i], t, "rejected", &r));
                                }
                            }
                            if let ClassifierState::Done(r) = st {
                                out.push(line(group[i], t, "DONE", &r));
                                *c = make(group[i]);
                            }
                        }
                    }
                    out
                })
            })
            .collect();
        hs.into_iter().map(|h| h.join().unwrap()).collect()
    });
    for r in results {
        for l in r {
            println!("{l}");
        }
    }
}
