//! Offline replay of a raw IQ capture made with `etere --capture-iq`.
//!
//! `cargo run -p etere-dsp --release --example iq_replay -- <file.iq> <mode> [options]`
//!
//! Modes:
//! * `classify --vfo <MHz> [--width <Hz>] [--hint am|nfm] [--from <s>] [--seconds <s>]`:
//!   streaming classifier, prints every state change with the signal time.
//! * `spectrum --vfo <MHz> [--seconds <s>]`: per-second narrow-band spectrum
//!   around the VFO (62.5 kHz, 15 Hz bins): peaks over the noise and their
//!   persistence, to see what keeps the activity test busy.
//! * `listen --vfo <MHz> --wav <file> [--width <Hz>]`: AM receiver to a WAV
//!   (mono 48 kHz, 16-bit) plus a level report.

use std::io::{Read, Write};

use etere_dsp::classify::{Classifier, ClassifierState};
use etere_dsp::ddc::Ddc;
use etere_dsp::{Complex32, Mode, Receiver};
use rustfft::FftPlanner;

pub struct Meta {
    pub centre_hz: f64,
    pub rate: u32,
}

fn meta(path: &str) -> Meta {
    let m = std::path::Path::new(path).with_extension("meta");
    let text = std::fs::read_to_string(&m).unwrap_or_else(|_| panic!("missing {}", m.display()));
    let get = |k: &str| {
        text.lines()
            .find_map(|l| l.strip_prefix(&format!("{k}=")))
            .unwrap_or_else(|| panic!("{k} missing in meta"))
            .to_string()
    };
    Meta { centre_hz: get("centre_hz").parse().unwrap(), rate: get("rate").parse().unwrap() }
}

fn arg(args: &[String], name: &str) -> Option<String> {
    args.iter().position(|a| a == name).and_then(|i| args.get(i + 1)).cloned()
}

/// Streams the file in blocks of `block` bytes, starting at `from_s`, for at most `secs`.
fn stream(path: &str, m: &Meta, from_s: f64, secs: f64, block: usize, mut f: impl FnMut(&[i8], f64) -> bool) {
    let mut file = std::fs::File::open(path).expect("open capture");
    let skip = ((from_s * m.rate as f64) as u64) * 2;
    std::io::copy(&mut (&mut file).take(skip), &mut std::io::sink()).unwrap();
    let total = (secs * m.rate as f64 * 2.0) as u64;
    let mut buf = vec![0u8; block];
    let mut done = 0u64;
    while done < total {
        let want = block.min((total - done) as usize);
        let n = file.read(&mut buf[..want]).unwrap();
        if n == 0 {
            break;
        }
        let iq: &[i8] = unsafe { std::slice::from_raw_parts(buf.as_ptr() as *const i8, n & !1) };
        let t = from_s + done as f64 / 2.0 / m.rate as f64;
        done += n as u64;
        if !f(iq, t) {
            break;
        }
    }
}

fn classify(path: &str, m: &Meta, args: &[String]) {
    let vfo: f64 = arg(args, "--vfo").expect("--vfo").parse::<f64>().unwrap() * 1e6;
    let from: f64 = arg(args, "--from").map(|v| v.parse().unwrap()).unwrap_or(0.0);
    let secs: f64 = arg(args, "--seconds").map(|v| v.parse().unwrap()).unwrap_or(1e9);
    let hint = match arg(args, "--hint").as_deref() {
        Some("nfm") => Some(Mode::Nfm),
        _ => Some(Mode::Am),
    };
    let mut c = Classifier::new(m.rate, vfo - m.centre_hz, hint);
    if let Some(w) = arg(args, "--width") {
        c.set_channel_width(w.parse().unwrap());
    }
    let mut last = String::new();
    let mut collections = 0;
    stream(path, m, from, secs, 262_144, |iq, t| {
        let st = c.push(iq);
        let s = match st {
            ClassifierState::Waiting { .. } => "Waiting".to_string(),
            ClassifierState::Collecting { .. } => "Collecting".to_string(),
            ClassifierState::Done(r) => format!(
                "Done {:?} conf {:.2} snr {:.1} occ {:.0} [{:.0}..{:.0}] wide {} env {:.3} carrier {:.2} am/pm {:+.1} dB (am {:.1} pm {:.1}) runner-up {:?} centre {:?}",
                r.kind,
                r.confidence,
                r.snr_db,
                r.occupied_bw_hz,
                r.features.occupied_lo_hz,
                r.features.occupied_hi_hz,
                r.features.wide,
                r.features.envelope_mod_index,
                r.features.carrier_fraction,
                r.features.am_pm_db,
                r.features.am_band_db,
                r.features.pm_band_db,
                r.runner_up,
                r.centre_offset_hz.map(|c| c.round())
            ),
        };
        if s != last {
            if s == "Collecting" {
                collections += 1;
            }
            if s == "Waiting" {
                if let Some(r) = c.debug_last_rejected() {
                    println!("           rejected: {:?} conf {:.2} snr {:.1} occ {:.0} env {:.3} carrier {:.2} runner-up {:?}", r.kind, r.confidence, r.snr_db, r.occupied_bw_hz, r.features.envelope_mod_index, r.features.carrier_fraction, r.runner_up);
                }
            }
            let (f, r, an, aw) = c.debug_activity();
            println!("{t:8.3} s  {s}   [strongest bin {f:+.0} Hz at {:+.1} dB vs threshold, narrow {an}, wide {aw}]", 10.0 * r.log10());
            last = s;
        }
        !matches!(st, ClassifierState::Done(_))
    });
    println!("collection cycles: {collections}");
}

fn spectrum(path: &str, m: &Meta, args: &[String]) {
    let vfo: f64 = arg(args, "--vfo").expect("--vfo").parse::<f64>().unwrap() * 1e6;
    let secs: f64 = arg(args, "--seconds").map(|v| v.parse().unwrap()).unwrap_or(10.0);
    let mut ddc = Ddc::new(m.rate as f64, 62_500.0, vfo - m.centre_hz);
    let rate = ddc.output_rate();
    let n = 4096;
    let fft = FftPlanner::<f32>::new().plan_fft_forward(n);
    let win: Vec<f32> = (0..n).map(|i| 0.5 - 0.5 * (2.0 * std::f32::consts::PI * i as f32 / n as f32).cos()).collect();
    let mut base: Vec<Complex32> = Vec::new();
    let mut acc = vec![0.0f64; n];
    let mut frames = 0;
    let mut second = 0usize;
    let bin = rate / n as f64;
    println!("narrow band {:.0} Hz, bin {:.1} Hz; per second: peaks >= 6 dB over the median within +-25 kHz", rate, bin);
    stream(path, m, 0.0, secs, 262_144, |iq, t| {
        ddc.process(iq, &mut base);
        while base.len() >= n {
            let mut b: Vec<Complex32> = base[..n].iter().zip(&win).map(|(v, w)| v * w).collect();
            base.drain(..n / 2);
            fft.process(&mut b);
            for (a, v) in acc.iter_mut().zip(&b) {
                *a += v.norm_sqr() as f64;
            }
            frames += 1;
        }
        if t >= (second + 1) as f64 && frames > 0 {
            let p: Vec<f64> = (0..n).map(|i| acc[(i + n / 2) % n] / frames as f64).collect();
            let lim = (25_000.0 / bin) as usize;
            let mut s: Vec<f64> = p[n / 2 - lim..n / 2 + lim].to_vec();
            s.sort_by(f64::total_cmp);
            let med = s[s.len() / 2];
            let mut peaks = Vec::new();
            let mut k = n / 2 - lim + 2;
            while k < n / 2 + lim - 2 {
                if p[k] > 4.0 * med && p[k] >= p[k - 1] && p[k] > p[k + 1] {
                    // -3 dB width
                    let (mut a, mut b2) = (k, k);
                    while a > 0 && p[a - 1] > p[k] / 2.0 {
                        a -= 1;
                    }
                    while b2 + 1 < n && p[b2 + 1] > p[k] / 2.0 {
                        b2 += 1;
                    }
                    peaks.push(format!(
                        "{:+.0} Hz {:+.1} dB w{:.0}",
                        (k as f64 - n as f64 / 2.0) * bin,
                        10.0 * (p[k] / med).log10(),
                        (b2 - a + 1) as f64 * bin
                    ));
                    k = b2 + 1;
                } else {
                    k += 1;
                }
            }
            println!("{:4} s: {}", second + 1, peaks.join(" | "));
            acc.fill(0.0);
            frames = 0;
            second += 1;
        }
        true
    });
}

/// Wide (500 kHz) view around the VFO: regions >= 6 dB over the 30th
/// percentile in a 1 s average, smoothed over 33 bins (as the classifier's
/// wide activity test does).
fn wide(path: &str, m: &Meta, args: &[String]) {
    let vfo: f64 = arg(args, "--vfo").expect("--vfo").parse::<f64>().unwrap() * 1e6;
    let secs: f64 = arg(args, "--seconds").map(|v| v.parse().unwrap()).unwrap_or(3.0);
    let mut ddc = Ddc::new(m.rate as f64, 500_000.0, vfo - m.centre_hz);
    let rate = ddc.output_rate();
    let n = 4096;
    let fft = FftPlanner::<f32>::new().plan_fft_forward(n);
    let win: Vec<f32> = (0..n).map(|i| 0.5 - 0.5 * (2.0 * std::f32::consts::PI * i as f32 / n as f32).cos()).collect();
    let mut base: Vec<Complex32> = Vec::new();
    let mut acc = vec![0.0f64; n];
    let mut frames = 0;
    stream(path, m, 0.0, secs, 262_144, |iq, _| {
        ddc.process(iq, &mut base);
        while base.len() >= n {
            let mut b: Vec<Complex32> = base[..n].iter().zip(&win).map(|(v, w)| v * w).collect();
            base.drain(..n);
            fft.process(&mut b);
            for (a, v) in acc.iter_mut().zip(&b) {
                *a += v.norm_sqr() as f64;
            }
            frames += 1;
        }
        true
    });
    let p: Vec<f64> = (0..n).map(|i| acc[(i + n / 2) % n] / frames as f64).collect();
    let bin = rate / n as f64;
    let sm: Vec<f64> = (0..n).map(|i| {
        let a = i.saturating_sub(16);
        let b = (i + 16).min(n - 1);
        p[a..=b].iter().sum::<f64>() / (b - a + 1) as f64
    }).collect();
    let lim = (0.4 * rate / bin) as usize;
    let mut s: Vec<f64> = sm[n / 2 - lim..n / 2 + lim].to_vec();
    s.sort_by(f64::total_cmp);
    let floor = s[(s.len() as f64 * 0.3) as usize];
    println!("wide band {rate:.0} Hz, bin {bin:.0} Hz, {frames} frames; regions >= 6 dB over the 30th percentile:");
    let mut k = n / 2 - lim;
    while k < n / 2 + lim {
        if sm[k] > 4.0 * floor {
            let a = k;
            let mut pk = k;
            while k < n / 2 + lim && sm[k] > 4.0 * floor {
                if sm[k] > sm[pk] {
                    pk = k;
                }
                k += 1;
            }
            println!(
                "  {:+8.1} .. {:+8.1} kHz (width {:5.1} kHz), peak {:+.1} dB at {:+.1} kHz",
                (a as f64 - n as f64 / 2.0) * bin / 1e3,
                (k as f64 - n as f64 / 2.0) * bin / 1e3,
                (k - a) as f64 * bin / 1e3,
                10.0 * (sm[pk] / floor).log10(),
                (pk as f64 - n as f64 / 2.0) * bin / 1e3
            );
        } else {
            k += 1;
        }
    }
}

/// Amplitude against phase modulation per second (see
/// `classify::am_pm_spectra`): `ampm --vfo <MHz> [--from s] [--seconds s]
/// [--half Hz] [--centre Hz from the VFO; default: the strongest bin within
/// +-half]`. Bands in dB (envelope: relative power; phase: rad^2), and the
/// rms frequency deviation 60-3000 Hz.
fn ampm(path: &str, m: &Meta, args: &[String]) {
    let vfo: f64 = arg(args, "--vfo").expect("--vfo").parse::<f64>().unwrap() * 1e6;
    let from: f64 = arg(args, "--from").map(|v| v.parse().unwrap()).unwrap_or(0.0);
    let secs: f64 = arg(args, "--seconds").map(|v| v.parse().unwrap()).unwrap_or(10.0);
    let half: f64 = arg(args, "--half").map(|v| v.parse().unwrap()).unwrap_or(6_000.0);
    let fixed: Option<f64> = arg(args, "--centre").map(|v| v.parse().unwrap());
    let mut ddc = Ddc::new(m.rate as f64, 62_500.0, vfo - m.centre_hz);
    let rate = ddc.output_rate();
    let mut x: Vec<Complex32> = Vec::new();
    stream(path, m, from, secs, 262_144, |iq, _| {
        ddc.process(iq, &mut x);
        true
    });
    let bands = [(60.0, 150.0), (150.0, 300.0), (300.0, 600.0), (600.0, 1200.0), (1200.0, 2400.0), (2400.0, 3000.0), (3500.0, 5000.0)];
    println!("rate {rate:.0}; per second: centre, power dB, then envelope / phase per band (dB), deviation rms Hz");
    let per = rate as usize;
    for (k, w) in x.chunks(per).enumerate() {
        // Carrier: strongest bin of the second's spectrum within +-half.
        let centre = fixed.unwrap_or_else(|| {
            let n = 4096;
            let fft = FftPlanner::<f32>::new().plan_fft_forward(n);
            let mut acc = vec![0.0f64; n];
            for b in w.chunks_exact(n) {
                let mut v = b.to_vec();
                fft.process(&mut v);
                for (a, z) in acc.iter_mut().zip(&v) {
                    *a += z.norm_sqr() as f64;
                }
            }
            let bin = rate / n as f64;
            let kh = (half / bin) as i64;
            let best = (-kh..=kh).max_by(|&a, &b| acc[a.rem_euclid(n as i64) as usize].total_cmp(&acc[b.rem_euclid(n as i64) as usize])).unwrap();
            best as f64 * bin
        });
        let Some(sp) = etere_dsp::classify::am_pm_spectra(w, rate, centre, half) else { continue };
        let mut line = format!("{:5.1} s  c {:+6.0}  P {:6.1} |", from + k as f64, centre, 10.0 * sp.power.log10());
        for &(lo, hi) in &bands {
            let (a, b) = sp.band(lo, hi);
            let ea: f64 = sp.am[a..=b].iter().sum();
            let ep: f64 = sp.pm[a..=b].iter().sum();
            line += &format!(" {:4.0}-{:<4.0} {:6.1}/{:6.1} |", lo, hi, 10.0 * ea.max(1e-30).log10(), 10.0 * ep.max(1e-30).log10());
        }
        let (a, b) = sp.band(60.0, 3000.0);
        let dev: f64 = (a..=b).map(|i| sp.pm[i] * (i as f64 * sp.bin_hz).powi(2)).sum::<f64>().sqrt();
        line += &format!(" dev {dev:6.0} Hz");
        println!("{line}");
        if args.iter().any(|a| a == "--bins") {
            let (a, b) = sp.band(30.0, 400.0);
            let v: Vec<String> = (a..=b).map(|i| format!("{:.0}:{:.0}", i as f64 * sp.bin_hz, 10.0 * sp.pm[i].max(1e-30).log10())).collect();
            println!("   phase {}", v.join(" "));
            let e: Vec<String> = [200.0, 400.0, 800.0, 1200.0, 1600.0, 2000.0, 2400.0, 2800.0, 3200.0, 3600.0, 4000.0, 4400.0, 4800.0]
                .iter()
                .map(|&f| {
                    let (a, b) = sp.band(f - 100.0, f + 100.0);
                    let m = sp.am[a..=b].iter().sum::<f64>() / (b - a + 1) as f64;
                    format!("{f:.0}:{:.1}", 10.0 * m.max(1e-30).log10())
                })
                .collect();
            println!("   envelope/bin {}", e.join(" "));
        }
    }
}

fn mode_arg(args: &[String]) -> Mode {
    match arg(args, "--mode").as_deref() {
        Some("nfm") => Mode::Nfm,
        Some("usb") => Mode::Usb,
        Some("lsb") => Mode::Lsb,
        _ => Mode::Am,
    }
}

fn listen(path: &str, m: &Meta, args: &[String]) {
    let vfo: f64 = arg(args, "--vfo").expect("--vfo").parse::<f64>().unwrap() * 1e6;
    let wav = arg(args, "--wav").expect("--wav");
    let mut rx = Receiver::new(m.rate);
    rx.set_mode(mode_arg(args));
    rx.set_offset(vfo - m.centre_hz);
    if let Some(w) = arg(args, "--width") {
        rx.set_bandwidth(w.parse().unwrap());
    }
    let mut audio = Vec::new();
    let mut level = Vec::new(); // (time, channel dBFS)
    stream(path, m, 0.0, 1e9, 262_144, |iq, t| {
        rx.process(iq, &mut audio);
        level.push((t, rx.signal_level_dbfs()));
        true
    });
    report_audio(&audio, &level);
    write_wav(&wav, &audio);
    println!("WAV: {wav}");
}

/// Level report: noise between transmissions, speech, clipping, onsets.
fn report_audio(audio: &[f32], level: &[(f64, f32)]) {
    let sr = 48_000usize;
    let mut lv: Vec<f32> = level.iter().map(|l| l.1).collect();
    lv.sort_by(f32::total_cmp);
    let floor = lv[lv.len() / 10];
    let on = |t: f64| -> bool {
        // carrier present if channel level >= 8 dB over the 10th percentile
        let i = level.partition_point(|l| l.0 < t).min(level.len() - 1);
        level[i].1 >= floor + 8.0
    };
    let (mut noise, mut speech) = (Vec::new(), Vec::new());
    let mut clipped = 0usize;
    for (i, ch) in audio.chunks(sr / 10).enumerate() {
        let t = i as f64 * 0.1;
        let rms = (ch.iter().map(|v| v * v).sum::<f32>() / ch.len() as f32).sqrt();
        clipped += ch.iter().filter(|v| v.abs() >= 0.999).count();
        if on(t) && on(t - 0.3) && on(t + 0.3) {
            speech.push(rms);
        } else if !on(t) && !on(t - 0.3) && !on(t + 0.3) {
            noise.push(rms);
        }
    }
    let db = |v: &mut Vec<f32>| -> String {
        if v.is_empty() {
            return "n/a".into();
        }
        v.sort_by(f32::total_cmp);
        format!("{:.1} dBFS (median of 100 ms RMS)", 20.0 * v[v.len() / 2].max(1e-9).log10())
    };
    // Onset transients: peak in the first 50 ms after each carrier onset.
    let mut onsets = Vec::new();
    for w in level.windows(2) {
        if w[1].1 >= floor + 8.0 && w[0].1 < floor + 8.0 {
            let s = (w[1].0 * sr as f64) as usize;
            if let Some(seg) = audio.get(s..(s + sr / 20).min(audio.len())) {
                onsets.push(seg.iter().fold(0.0f32, |m, v| m.max(v.abs())));
                println!("  carrier onset at {:.2} s (level {:.1} dBFS)", w[1].0, w[1].1);
            }
        }
    }
    println!("channel level floor (10th pct) {floor:.1} dBFS; carrier-on threshold {:.1}", floor + 8.0);
    println!("noise between transmissions: {}", db(&mut noise));
    println!("speech (carrier on): {}", db(&mut speech));
    println!("clipped samples: {:.3}%", clipped as f64 / audio.len().max(1) as f64 * 100.0);
    println!(
        "onsets: {}, peak in first 50 ms: max {:.1} dBFS",
        onsets.len(),
        20.0 * onsets.iter().fold(1e-9f32, |m, &v| m.max(v)).log10()
    );
}

fn write_wav(path: &str, audio: &[f32]) {
    let mut f = std::fs::File::create(path).unwrap();
    let n = audio.len() as u32;
    let mut h = Vec::new();
    h.extend_from_slice(b"RIFF");
    h.extend_from_slice(&(36 + n * 2).to_le_bytes());
    h.extend_from_slice(b"WAVEfmt ");
    h.extend_from_slice(&16u32.to_le_bytes());
    h.extend_from_slice(&1u16.to_le_bytes());
    h.extend_from_slice(&1u16.to_le_bytes());
    h.extend_from_slice(&48_000u32.to_le_bytes());
    h.extend_from_slice(&96_000u32.to_le_bytes());
    h.extend_from_slice(&2u16.to_le_bytes());
    h.extend_from_slice(&16u16.to_le_bytes());
    h.extend_from_slice(b"data");
    h.extend_from_slice(&(n * 2).to_le_bytes());
    f.write_all(&h).unwrap();
    let b: Vec<u8> = audio.iter().flat_map(|v| ((v.clamp(-1.0, 1.0) * 32767.0) as i16).to_le_bytes()).collect();
    f.write_all(&b).unwrap();
}

/// Measured listening width (`WidthTracker`) over the whole span and per
/// 1 s window: `width --vfo <MHz> --mode nfm|am|usb|lsb [--from s] [--seconds s]`.
fn width(path: &str, m: &Meta, args: &[String]) {
    use etere_dsp::width::{WidthKind, WidthTracker};
    let vfo: f64 = arg(args, "--vfo").expect("--vfo").parse::<f64>().unwrap() * 1e6;
    let from: f64 = arg(args, "--from").map(|v| v.parse().unwrap()).unwrap_or(0.0);
    let secs: f64 = arg(args, "--seconds").map(|v| v.parse().unwrap()).unwrap_or(1e9);
    let kind = match mode_arg(args) {
        Mode::Nfm => WidthKind::Fm,
        Mode::Usb => WidthKind::Usb,
        Mode::Lsb => WidthKind::Lsb,
        _ => WidthKind::Am,
    };
    let mut ddc = Ddc::new(m.rate as f64, 62_500.0, vfo - m.centre_hz);
    let r = ddc.output_rate();
    let mut all = WidthTracker::new(r, kind, 0.0);
    let mut win = WidthTracker::new(r, kind, 0.0);
    let mut win_start = from;
    let mut out = Vec::new();
    let show = |label: String, e: etere_dsp::width::WidthEstimate| {
        println!(
            "{label}: required {:?} Hz (whole-span {:?}), occupied {:?}, peak deviation {:?} (whole-span {:?}), audio top {:?}, carrier offset {:?}, raised at {:?} s, modulated {:.2} s{}",
            e.required_hz,
            e.whole_span_required_hz,
            e.occupied_hz,
            e.peak_deviation_hz,
            e.whole_span_deviation_hz,
            e.audio_top_hz,
            e.carrier_offset_hz,
            e.raised_at_s,
            e.modulated_s,
            if e.provisional { " (provisional)" } else { "" }
        )
    };
    stream(path, m, from, secs, 262_144, |iq, t| {
        out.clear();
        ddc.process(iq, &mut out);
        all.push(&out);
        win.push(&out);
        if t + 262_144.0 / 2.0 / m.rate as f64 >= win_start + 1.0 {
            show(format!("{win_start:5.1}-{:5.1} s window", win_start + 1.0), win.estimate());
            show(format!("      held at {:5.1} s", win_start + 1.0), all.estimate());
            win = WidthTracker::new(r, kind, 0.0);
            win_start += 1.0;
        }
        true
    });
    show("whole span".into(), all.estimate());
    if args.iter().any(|a| a == "--profile") {
        let (v, noise) = all.held_spectrum_db();
        println!("held noise {noise:.1} dB");
        for (f, db) in v.iter().filter(|(f, _)| f.abs() <= 8_000.0).step_by(2) {
            println!("{f:8.0} {:6.1}", db - noise);
        }
    }
}

/// Audio at several channel widths against a wide reference:
#[allow(clippy::needless_range_loop)]
/// `widths --vfo <MHz> --mode nfm|am --widths 6250,12500,... --ref <Hz> [--from s] [--seconds s] [--wav-prefix p]`.
/// Reports, per width, the difference to the reference audio in 300-3000 Hz
/// (aligned; signal-to-difference ratio, dB): a filter too narrow distorts
/// (low ratio); beyond what the signal needs the ratio stops improving.
fn widths(path: &str, m: &Meta, args: &[String]) {
    let vfo: f64 = arg(args, "--vfo").expect("--vfo").parse::<f64>().unwrap() * 1e6;
    let from: f64 = arg(args, "--from").map(|v| v.parse().unwrap()).unwrap_or(0.0);
    let secs: f64 = arg(args, "--seconds").map(|v| v.parse().unwrap()).unwrap_or(1e9);
    let list: Vec<f32> = arg(args, "--widths").expect("--widths").split(',').map(|v| v.parse().unwrap()).collect();
    let refw: f32 = arg(args, "--ref").map(|v| v.parse().unwrap()).unwrap_or(30_000.0);
    let prefix = arg(args, "--wav-prefix");
    let mode = mode_arg(args);
    let render = |w: f32| -> Vec<f32> {
        let mut rx = Receiver::new(m.rate);
        rx.set_mode(mode);
        rx.set_offset(vfo - m.centre_hz);
        rx.set_bandwidth(w);
        let mut audio = Vec::new();
        stream(path, m, from, secs, 262_144, |iq, _| {
            rx.process(iq, &mut audio);
            true
        });
        audio
    };
    let reference = render(refw);
    let band = |x: &[f32]| -> Vec<f32> {
        // 300-3000 Hz by FFT mask (48 kHz audio).
        let n = x.len().next_power_of_two();
        let fft = FftPlanner::<f32>::new().plan_fft_forward(n);
        let ifft = FftPlanner::<f32>::new().plan_fft_inverse(n);
        let mut b: Vec<Complex32> = x.iter().map(|&v| Complex32::new(v, 0.0)).collect();
        b.resize(n, Complex32::new(0.0, 0.0));
        fft.process(&mut b);
        for (k, v) in b.iter_mut().enumerate() {
            let f = (k.min(n - k)) as f64 * 48_000.0 / n as f64;
            if !(300.0..=3_000.0).contains(&f) {
                *v = Complex32::new(0.0, 0.0);
            }
        }
        ifft.process(&mut b);
        b.iter().take(x.len()).map(|v| v.re / n as f32).collect()
    };
    let rb = band(&reference);
    let skip = 4_800; // filter start-up
    for &w in &list {
        let a = render(w);
        let ab = band(&a);
        // Align (the channel filters' delays differ with the width).
        let n = rb.len().min(ab.len());
        let mut best = (f64::MIN, 0i64);
        for lag in -400i64..=400 {
            let mut s = 0.0f64;
            for i in (skip..n.saturating_sub(skip)).step_by(7) {
                let j = i as i64 + lag;
                if j >= 0 && (j as usize) < n {
                    s += rb[i] as f64 * ab[j as usize] as f64;
                }
            }
            if s > best.0 {
                best = (s, lag);
            }
        }
        let lag = best.1;
        // Least-squares gain, then the residual.
        let (mut num, mut den) = (0.0f64, 0.0f64);
        for i in skip..n.saturating_sub(skip) {
            let j = (i as i64 + lag) as usize;
            if j < n {
                num += rb[i] as f64 * ab[j] as f64;
                den += (ab[j] as f64).powi(2);
            }
        }
        let g = if den > 0.0 { num / den } else { 0.0 };
        let (mut ps, mut pd) = (0.0f64, 0.0f64);
        for i in skip..n.saturating_sub(skip) {
            let j = (i as i64 + lag) as usize;
            if j < n {
                ps += (rb[i] as f64).powi(2);
                pd += (rb[i] as f64 - g * ab[j] as f64).powi(2);
            }
        }
        let lvl = 10.0 * (ab.iter().map(|v| (*v as f64).powi(2)).sum::<f64>() / ab.len().max(1) as f64).max(1e-30).log10();
        println!("width {w:>6.0} Hz: signal-to-difference vs {refw:.0} Hz reference, 300-3000 Hz: {:5.1} dB (lag {lag}); level 300-3000 Hz {lvl:.2} dB", 10.0 * (ps / pd.max(1e-30)).log10());
        if let Some(p) = &prefix {
            write_wav(&format!("{p}_{w:.0}.wav"), &a);
        }
    }
}

/// Width changed while audio runs: `step --vfo <MHz> --mode nfm|am --from s
/// --seconds s --width Hz --steps t1:w1,t2:w2 --wav file`. For each change:
/// the largest sample-to-sample step within 20 ms after it against the
/// largest in the surrounding second (outside those 20 ms), and the audio
/// level (RMS) over 0.5 s before and after.
fn step(path: &str, m: &Meta, args: &[String]) {
    let vfo: f64 = arg(args, "--vfo").expect("--vfo").parse::<f64>().unwrap() * 1e6;
    let from: f64 = arg(args, "--from").map(|v| v.parse().unwrap()).unwrap_or(0.0);
    let secs: f64 = arg(args, "--seconds").map(|v| v.parse().unwrap()).unwrap_or(10.0);
    let w0: f32 = arg(args, "--width").map(|v| v.parse().unwrap()).unwrap_or(12_500.0);
    let steps: Vec<(f64, f32)> = arg(args, "--steps")
        .expect("--steps")
        .split(',')
        .map(|p| {
            let (t, w) = p.split_once(':').unwrap();
            (t.parse().unwrap(), w.parse().unwrap())
        })
        .collect();
    let mut rx = Receiver::new(m.rate);
    rx.set_mode(mode_arg(args));
    rx.set_offset(vfo - m.centre_hz);
    rx.set_bandwidth(w0);
    let mut audio = Vec::new();
    let mut marks = Vec::new();
    let mut next = 0;
    // Small blocks so the changes land within ~0.5 ms of their time.
    stream(path, m, from, secs, 8_192, |iq, t| {
        while next < steps.len() && t - from >= steps[next].0 {
            rx.set_bandwidth(steps[next].1);
            marks.push((audio.len(), steps[next].1));
            next += 1;
        }
        rx.process(iq, &mut audio);
        true
    });
    let sr = 48_000usize;
    let w20 = sr / 50;
    let max_step = |a: usize, b: usize| (a.max(1)..b.min(audio.len())).map(|i| (audio[i] - audio[i - 1]).abs()).fold(0f32, f32::max);
    let rms_db = |a: usize, b: usize| {
        let s = &audio[a.min(audio.len())..b.min(audio.len())];
        10.0 * (s.iter().map(|v| v * v).sum::<f32>() / s.len().max(1) as f32).max(1e-12).log10()
    };
    for &(i, w) in &marks {
        let at = max_step(i, i + w20);
        let around = max_step(i.saturating_sub(sr / 2), i).max(max_step(i + w20, i + sr / 2));
        println!(
            "change to {w:>6.0} Hz at {:6.2} s: max step after {:.4} vs surrounding {:.4} (ratio {:.2}); level 0.5 s before {:.2} dB, after {:.2} dB (diff {:+.2})",
            i as f64 / sr as f64 + from,
            at,
            around,
            at / around.max(1e-9),
            rms_db(i.saturating_sub(sr / 2), i),
            rms_db(i, i + sr / 2),
            rms_db(i, i + sr / 2) - rms_db(i.saturating_sub(sr / 2), i)
        );
    }
    if let Some(wav) = arg(args, "--wav") {
        write_wav(&wav, &audio);
        println!("WAV: {wav}");
    }
}

/// Audio S/N per width: speech (90th percentile of 100 ms RMS, full audio
/// band) against pauses (10th percentile): `snr --vfo --mode --from --seconds --widths a,b`.
fn audio_snr(path: &str, m: &Meta, args: &[String]) {
    let vfo: f64 = arg(args, "--vfo").expect("--vfo").parse::<f64>().unwrap() * 1e6;
    let from: f64 = arg(args, "--from").map(|v| v.parse().unwrap()).unwrap_or(0.0);
    let secs: f64 = arg(args, "--seconds").map(|v| v.parse().unwrap()).unwrap_or(1e9);
    let list: Vec<f32> = arg(args, "--widths").expect("--widths").split(',').map(|v| v.parse().unwrap()).collect();
    for w in list {
        let mut rx = Receiver::new(m.rate);
        rx.set_mode(mode_arg(args));
        rx.set_offset(vfo - m.centre_hz);
        rx.set_bandwidth(w);
        let mut audio = Vec::new();
        stream(path, m, from, secs, 262_144, |iq, _| {
            rx.process(iq, &mut audio);
            true
        });
        let mut r: Vec<f32> = audio[4_800..].chunks(4_800).map(|c| (c.iter().map(|v| v * v).sum::<f32>() / c.len() as f32).sqrt()).collect();
        r.sort_by(f32::total_cmp);
        let (p10, p90) = (r[r.len() / 10], r[r.len() * 9 / 10]);
        println!(
            "width {w:>6.0} Hz: speech {:.2} dBFS, pauses {:.2} dBFS, speech/pauses {:.1} dB",
            20.0 * p90.log10(),
            20.0 * p10.log10(),
            20.0 * (p90 / p10).log10()
        );
    }
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let path = args.get(1).expect("capture file").clone();
    let m = meta(&path);
    match args.get(2).map(String::as_str) {
        Some("classify") => classify(&path, &m, &args),
        Some("ampm") => ampm(&path, &m, &args),
        Some("spectrum") => spectrum(&path, &m, &args),
        Some("listen") => listen(&path, &m, &args),
        Some("wide") => wide(&path, &m, &args),
        Some("width") => width(&path, &m, &args),
        Some("widths") => widths(&path, &m, &args),
        Some("step") => step(&path, &m, &args),
        Some("snr") => audio_snr(&path, &m, &args),
        _ => eprintln!("modes: classify | spectrum | listen"),
    }
}
