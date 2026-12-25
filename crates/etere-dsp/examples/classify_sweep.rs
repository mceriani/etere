//! Classifier robustness on real captures with the channel S/N lowered.
//!
//! The capture is scaled by `a < 1` and white Gaussian noise is added so the
//! total noise power over the whole band stays what the board delivered
//! (`sigma_add^2 = sigma0^2 (1 - a^2)`), then the sum is rounded back to i8.
//! The converter therefore sees the same noise level and dither as on the
//! board (~2-3 LSB): this is a weaker signal at the same gain, not a noisier
//! board. The channel S/N (signal excess over the noise in the channel
//! width, measured on the capture window itself) is set to each target.
//!
//! ```text
//! classify_sweep [--quick-only|--stream-only] [--snr 3,5,...] [--threads N]
//! ```
//! Prints, per source, mode (streaming / quick 0.5 s) and S/N, the fraction of
//! each verdict (kind, confident = confidence >= 0.5, sure = >= 0.9).

use etere_dsp::{Classifier, ClassifierState, Complex32, SignalKind};
use rustfft::FftPlanner;
use std::collections::BTreeMap;
use std::io::{Read, Seek, SeekFrom};

const RATE: f64 = 8e6;

#[derive(Clone)]
struct Source {
    name: &'static str,
    file: &'static str,
    centre: f64,
    vfo: f64,
    expect: SignalKind,
    chan_hz: f64,
    /// Windows: (start, signal start) in s. The streaming classifier waits
    /// for a transmission to start, so AM windows begin ~1 s before an onset;
    /// the S/N is measured on the part with the signal.
    starts: &'static [(f64, f64)],
}

fn sources() -> Vec<Source> {
    vec![
        Source {
            name: "NFM 173.761",
            file: "catture/d_173761_c173500_8M.iq",
            centre: 173.5e6,
            vfo: 173.761316e6,
            expect: SignalKind::Nfm,
            chan_hz: 12_500.0,
            starts: &[(0.5, 0.5), (2.0, 2.0), (3.5, 3.5), (5.0, 5.0), (11.2, 11.2), (12.7, 12.7), (14.2, 14.2), (15.7, 15.7), (16.5, 16.5), (17.4, 17.4)],
        },
        Source {
            name: "AM 126.300",
            file: "catture/b_c124400_8M.iq",
            centre: 124.4e6,
            vfo: 126.3e6,
            expect: SignalKind::Am,
            chan_hz: 8_330.0,
            starts: &[(72.8, 73.9), (79.4, 80.5), (24.0, 25.1), (9.0, 9.6)],
        },
        Source {
            name: "AM 125.625",
            file: "catture/b_c124400_8M.iq",
            centre: 124.4e6,
            vfo: 125.625e6,
            expect: SignalKind::Am,
            chan_hz: 8_330.0,
            starts: &[(30.5, 31.6), (10.0, 11.0), (30.8, 31.6), (31.2, 31.6)],
        },
        Source {
            name: "NFM 172.7173 (busy band)",
            file: "catture/e_c172500_8M.iq",
            centre: 172.5e6,
            vfo: 172.7173e6,
            expect: SignalKind::Nfm,
            chan_hz: 12_500.0,
            starts: &[(47.0, 47.5), (52.0, 52.5), (63.0, 63.5), (70.0, 70.5), (80.0, 80.5)],
        },
    ]
}

fn read_window(path: &str, t0: f64, secs: f64) -> Vec<i8> {
    let mut f = std::fs::File::open(path).expect("capture");
    f.seek(SeekFrom::Start(((t0 * RATE) as u64) * 2)).unwrap();
    let mut b = vec![0u8; (secs * RATE) as usize * 2];
    f.read_exact(&mut b).expect("window inside the capture");
    b.into_iter().map(|v| v as i8).collect()
}

/// (signal excess in the channel, local noise per bin, global noise per bin)
/// from Blackman-Harris spectra of 65536 points (122 Hz bins).
fn measure(x: &[i8], offset: f64, chan: f64) -> (f64, f64, f64) {
    const N: usize = 65536;
    let mut planner = FftPlanner::<f32>::new();
    let fft = planner.plan_fft_forward(N);
    let w: Vec<f32> = (0..N)
        .map(|i| {
            let t = 2.0 * std::f64::consts::PI * i as f64 / N as f64;
            (0.35875 - 0.48829 * t.cos() + 0.14128 * (2.0 * t).cos() - 0.01168 * (3.0 * t).cos()) as f32
        })
        .collect();
    let frames = (x.len() / 2 / N).clamp(1, 12);
    let stride = (x.len() / 2 - N) / frames.max(2).saturating_sub(1).max(1);
    let mut acc = vec![0f64; N];
    let mut buf = vec![Complex32::new(0.0, 0.0); N];
    for k in 0..frames {
        let s = k * stride;
        for i in 0..N {
            buf[i] = Complex32::new(x[2 * (s + i)] as f32 * w[i], x[2 * (s + i) + 1] as f32 * w[i]);
        }
        fft.process(&mut buf);
        for i in 0..N {
            acc[i] += buf[i].norm_sqr() as f64;
        }
    }
    let bin = RATE / N as f64;
    let f = |i: usize| {
        let k = if i < N / 2 { i as f64 } else { i as f64 - N as f64 };
        k * bin
    };
    let mut near: Vec<f64> = (0..N).filter(|&i| (f(i) - offset).abs() > 15e3 && (f(i) - offset).abs() < 40e3).map(|i| acc[i]).collect();
    near.sort_by(f64::total_cmp);
    let n_loc = near[near.len() / 2];
    let mut all = acc.clone();
    all.sort_by(f64::total_cmp);
    let g = all[N / 2];
    let s: f64 = (0..N).filter(|&i| (f(i) - offset).abs() <= chan / 2.0).map(|i| acc[i] - n_loc).sum();
    (s.max(0.0), n_loc, g)
}

struct Rng(u64);
impl Rng {
    fn u(&mut self) -> f64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        ((self.0 >> 11) as f64 + 0.5) / (1u64 << 53) as f64
    }
}

/// Scales the window and adds noise for a channel S/N of `snr_db` (see the
/// module documentation). Returns the new stream and the scale used.
fn degrade(x: &[i8], m: (f64, f64, f64), chan: f64, snr_db: f64, seed: u64) -> (Vec<i8>, f64) {
    let (s, n_loc, g) = m;
    let nb = chan / (RATE / 65536.0);
    let t = 10f64.powf(snr_db / 10.0);
    let a2 = (t * nb * g / (s + t * nb * (g - n_loc))).clamp(0.0, 1.0);
    let a = a2.sqrt();
    // Global noise per bin -> per-component variance: E|X|^2 = 2 var * sum(w^2).
    let sw2 = 65536.0 * 0.2580; // Blackman-Harris sum of w^2 / N
    let var = g / (2.0 * sw2) * (1.0 - a2);
    let sd = var.max(0.0).sqrt();
    let mut r = Rng(seed | 1);
    let mut out = Vec::with_capacity(x.len());
    for p in x.as_chunks::<2>().0 {
        let (u1, u2) = (r.u(), r.u());
        let rr = (-2.0 * u1.ln()).sqrt() * sd;
        let th = 2.0 * std::f64::consts::PI * u2;
        for (v, n) in [(p[0], rr * th.cos()), (p[1], rr * th.sin())] {
            out.push((a * v as f64 + n).round().clamp(-127.0, 127.0) as i8);
        }
    }
    (out, a)
}

fn classify(x: &[i8], offset: f64, quick: bool) -> Option<etere_dsp::Classification> {
    let mut c = if quick { Classifier::quick(RATE as u32, offset, None, 0.5) } else { Classifier::new(RATE as u32, offset, None) };
    // `SWEEP_PLAUSIBLE=am,nfm,...`: the band's plausible set, as the app
    // passes it (`set_plausible`).
    if let Ok(v) = std::env::var("SWEEP_PLAUSIBLE") {
        let kinds: Vec<SignalKind> = v
            .split(',')
            .map(|k| match k {
                "am" => SignalKind::Am,
                "nfm" => SignalKind::Nfm,
                "usb" => SignalKind::Usb,
                "lsb" => SignalKind::Lsb,
                "carrier" => SignalKind::Carrier,
                "tetra" => SignalKind::Tetra,
                _ => SignalKind::Digital,
            })
            .collect();
        c.set_plausible(&kinds);
    }
    for b in x.chunks(262_144) {
        if let ClassifierState::Done(r) = c.push(b) {
            return Some(r);
        }
    }
    if std::env::var("SWEEP_REJECTED").is_ok() {
        if let Some(r) = c.debug_last_rejected() {
            let f = r.features;
            println!("      rejected {:?} ru {:?} cf {:.2} occ {:.0} snr {:.1} | am/pm {:.1} am {:.1} pm {:.1} tone {:.1} fsnr {:.1}", r.kind, r.runner_up, f.carrier_fraction, f.occupied_bw_hz, f.snr_db, f.am_pm_db, f.am_band_db, f.pm_band_db, f.ampm_noise_db, f.filter_snr_db);
        }
    }
    None
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let snrs: Vec<f64> = args
        .iter()
        .position(|a| a == "--snr")
        .map(|i| args[i + 1].split(',').map(|v| v.parse().unwrap()).collect())
        .unwrap_or_else(|| vec![3.0, 5.0, 7.0, 9.0, 11.0, 13.0, 15.0, 17.0, 99.0]);
    let modes: Vec<bool> = if args.iter().any(|a| a == "--quick-only") {
        vec![true]
    } else if args.iter().any(|a| a == "--stream-only") {
        vec![false]
    } else {
        vec![false, true]
    };
    let offsets = [0.0, -1_500.0, 1_500.0, -3_000.0, 3_000.0];
    let verbose = args.iter().any(|a| a == "--verbose");
    let only: Option<String> = args.iter().position(|a| a == "--source").map(|i| args[i + 1].clone());
    for src in sources() {
        if only.as_ref().is_some_and(|o| !src.name.contains(o.as_str())) {
            continue;
        }
        if !std::path::Path::new(src.file).exists() {
            eprintln!("skipped {}: {} missing", src.name, src.file);
            continue;
        }
        for &quick in &modes {
            // Streaming windows: 2.6 s; for the AM sources (captures long
            // enough) `SWEEP_AM_STREAM_S` may ask for longer.
            let am_s = std::env::var("SWEEP_AM_STREAM_S").ok().and_then(|v| v.parse().ok()).unwrap_or(2.6);
            let secs = if quick { 0.6 } else if src.expect == SignalKind::Am { am_s } else { 2.6 };
            // (snr) -> verdict label -> count
            let results: Vec<(f64, String)> = std::thread::scope(|sc| {
                let hs: Vec<_> = src
                    .starts
                    .iter()
                    .enumerate()
                    .map(|(wi, &(t0, ts))| {
                        let src = src.clone();
                        let snrs = snrs.clone();
                        sc.spawn(move || {
                            // Quick: the dwell starts where the signal is.
                            let t0 = if quick { ts } else { t0 };
                            let x = read_window(src.file, t0, secs);
                            let base = src.vfo - src.centre;
                            let from = (((ts - t0) * RATE) as usize * 2).min(x.len() - 2 * 70_000);
                            let m = measure(&x[from..], base, src.chan_hz);
                            let mut out = Vec::new();
                            for &snr in &snrs {
                                for (oi, &off) in offsets.iter().enumerate() {
                                    let (y, _) = if snr >= 98.0 { (x.clone(), 1.0) } else { degrade(&x, m, src.chan_hz, snr, (wi * 1000 + oi * 37 + snr as usize) as u64 + 7) };
                                    let v = classify(&y, base + off, quick);
                                    if verbose {
                                        if let Some(r) = &v {
                                            let f = r.features;
                                            println!(
                                                "    {} {} t {t0} off {off} snr {snr}: {:?} {:.2} ru {:?} | m {:.3} [{:.3},{:.3}] sym {:.1} cf {:.2} pos {:.2} tilt {:.1} occ {:.0} [{:.0},{:.0}] snr {:.1} wide {} | am/pm {:.1} am {:.1} pm {:.1} tone {:.1} fsnr {:.1}",
                                                src.name, if quick { "Q" } else { "S" }, r.kind, r.confidence, r.runner_up, f.envelope_mod_index, f.envelope_mod_index_lo, f.envelope_mod_index_hi, f.symmetry_db, f.carrier_fraction, f.carrier_position, f.tilt_db, f.occupied_bw_hz, f.occupied_lo_hz, f.occupied_hi_hz, f.snr_db, f.wide, f.am_pm_db, f.am_band_db, f.pm_band_db, f.ampm_noise_db, f.filter_snr_db
                                            );
                                        } else {
                                            println!("    {} {} t {t0} off {off} snr {snr}: none", src.name, if quick { "Q" } else { "S" });
                                        }
                                    }
                                    let label = match v.map(|r| (r.kind, r.confidence)) {
                                        None => "-".to_string(),
                                        Some((k, c)) => {
                                            let tag = if k == src.expect || matches!(k, SignalKind::Unknown | SignalKind::NoSignal | SignalKind::Carrier) {
                                                ""
                                            } else if c >= 0.9 {
                                                "!!"
                                            } else if c >= 0.5 {
                                                "!"
                                            } else {
                                                ""
                                            };
                                            format!("{k:?}{tag}")
                                        }
                                    };
                                    out.push((snr, label));
                                }
                            }
                            out
                        })
                    })
                    .collect();
                hs.into_iter().flat_map(|h| h.join().unwrap()).collect()
            });
            println!("\n{} ({}), {} windows x {} VFO offsets per S/N; ! = wrong kind conf>=0.5, !! = >=0.9", src.name, if quick { "quick 0.5 s" } else { "streaming" }, src.starts.len(), offsets.len());
            for &snr in &snrs {
                let mut t: BTreeMap<String, usize> = BTreeMap::new();
                let mut n = 0;
                for (s, l) in &results {
                    if *s == snr {
                        *t.entry(l.clone()).or_default() += 1;
                        n += 1;
                    }
                }
                let line: Vec<String> = t.iter().map(|(k, v)| format!("{k} {:.0}%", 100.0 * *v as f64 / n as f64)).collect();
                let label = if snr >= 98.0 { "orig".to_string() } else { format!("{snr:>4.0} dB") };
                println!("  {label}: {}", line.join(", "));
            }
        }
    }
}
