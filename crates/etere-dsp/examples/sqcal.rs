//! Calibration of the automatic squelch on a raw IQ capture: on channels
//! with noise alone, the channel level the demodulator reads against the
//! noise estimated from the spectrum beside the channel (`sqauto`).
//!
//! `cargo run -p etere-dsp --release --example sqcal -- <file.iq> <AM|USB|LSB|WFM|NFM> <width Hz> <fft> <MHz>...`
//!
//! Per channel: median of (mean level - estimate) per frame (the
//! calibration), and the distribution of (peak level within a frame -
//! the smoothed estimate in force then): what the margin must cover.

use std::io::Read;

use etere_dsp::sqauto::ChannelNoise;
use etere_dsp::{Mode, Receiver, Spectrum, Window};

fn meta(path: &str) -> (f64, u32) {
    let m = std::path::Path::new(path).with_extension("meta");
    let text = std::fs::read_to_string(&m).expect("meta");
    let get = |k: &str| text.lines().find_map(|l| l.strip_prefix(&format!("{k}="))).expect("key").to_string();
    (get("centre_hz").parse().unwrap(), get("rate").parse().unwrap())
}

fn pct(v: &mut [f32], p: f64) -> f32 {
    v.sort_by(f32::total_cmp);
    v[((v.len() - 1) as f64 * p).round() as usize]
}

fn main() {
    let a: Vec<String> = std::env::args().skip(1).collect();
    let path = &a[0];
    let mode = match a[1].as_str() {
        "AM" => Mode::Am,
        "USB" => Mode::Usb,
        "LSB" => Mode::Lsb,
        "WFM" => Mode::Wfm,
        _ => Mode::Nfm,
    };
    let bw: f32 = a[2].parse().unwrap();
    let fft: usize = a[3].parse().unwrap();
    let vfos: Vec<f64> = a[4..].iter().map(|s| s.parse::<f64>().unwrap() * 1e6).collect();
    let (centre, rate) = meta(path);
    let mut rxs: Vec<Receiver> = vfos
        .iter()
        .map(|&v| {
            let mut r = Receiver::new(rate);
            r.set_mode(mode);
            r.set_bandwidth(bw);
            r.set_offset(v - centre);
            r
        })
        .collect();
    let mut est: Vec<ChannelNoise> = vfos.iter().map(|_| ChannelNoise::new()).collect();
    let mut thr: Vec<Option<f32>> = vec![None; vfos.len()];
    let mut peak = vec![f32::MIN; vfos.len()];
    let mut mean = vec![0f64; vfos.len()];
    let mut cnt = 0usize;
    let mut cal: Vec<Vec<f32>> = vec![Vec::new(); vfos.len()];
    let mut over: Vec<Vec<f32>> = vec![Vec::new(); vfos.len()];
    let mut worst: Vec<(f32, f64)> = vec![(f32::MIN, 0.0); vfos.len()];
    let mut sp = Spectrum::new(fft, Window::BlackmanHarris);
    let mut frame = Vec::new();
    let frame_len = rate as usize / 30;
    let chunk = (rate as usize / 2000).max(1);
    let mut f = std::fs::File::open(path).unwrap();
    let mut buf = vec![0u8; 2 * frame_len];
    let mut audio = Vec::with_capacity(1 << 16);
    let mut t = 0.0f64;
    let dt = frame_len as f64 / rate as f64;
    loop {
        if f.read_exact(&mut buf).is_err() {
            break;
        }
        let iq: &[i8] = unsafe { std::slice::from_raw_parts(buf.as_ptr() as *const i8, buf.len()) };
        for (i, rx) in rxs.iter_mut().enumerate() {
            peak[i] = f32::MIN;
            mean[i] = 0.0;
            cnt = 0;
            for c in iq.chunks(2 * chunk) {
                audio.clear();
                rx.process(c, &mut audio);
                let l = rx.signal_level_dbfs();
                peak[i] = peak[i].max(l);
                mean[i] += 10f64.powf(l as f64 / 10.0);
                cnt += 1;
            }
        }
        // Skip the first second (filters and estimates settling).
        if t > 1.0 {
            for i in 0..vfos.len() {
                if let Some(s) = thr[i] {
                    let m = (10.0 * (mean[i] / cnt as f64).log10()) as f32;
                    cal[i].push(m - s);
                    over[i].push(peak[i] - s);
                    if peak[i] - s > worst[i].0 {
                        worst[i] = (peak[i] - s, t);
                    }
                }
            }
        }
        sp.compute(&iq[iq.len() - 2 * fft.min(frame_len)..], &mut frame);
        for (i, rx) in rxs.iter().enumerate() {
            let bwr = rx.bandwidth() as f64;
            let (lo, hi) = etere_dsp::sqauto::channel_edges(mode, rx.offset(), bwr);
            let nbw = etere_dsp::sqauto::noise_bandwidth_hz(mode, bwr);
            thr[i] = est[i].frame(&frame, rate as f64, lo, hi, nbw, dt);
        }
        t += dt;
    }
    println!("{} {:?} {} Hz fft {} ({:.0} Hz/bin), {:.0} s", path, mode, bw, fft, rate as f64 / fft as f64, t);
    for i in 0..vfos.len() {
        if cal[i].is_empty() {
            println!("{:.4} MHz: no estimate", vfos[i] / 1e6);
            continue;
        }
        let c = &mut cal[i];
        let (c50, c05, c95) = (pct(c, 0.5), pct(c, 0.05), pct(c, 0.95));
        let o = &mut over[i];
        println!(
            "{:.4} MHz: mean-est median {:+.2} (p5 {:+.2} p95 {:+.2}) | peak-est p50 {:+.2} p99 {:+.2} p99.9 {:+.2} max {:+.2} at {:.1} s, snaps {}",
            vfos[i] / 1e6,
            c50,
            c05,
            c95,
            pct(o, 0.5),
            pct(o, 0.99),
            pct(o, 0.999),
            worst[i].0,
            worst[i].1,
            est[i].snaps
        );
    }
}
