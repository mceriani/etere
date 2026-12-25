//! DMR bursts on a real recording (`catture/uhf_462.0_4M.iq`,
//! not in the repository: the tests skip when the file is missing).
//!
//! The station at 460.5375 MHz (read about 3.3 kHz low on this board) sends
//! bursts of 0.18-0.24 s every 1.44 s from 65.8 s to 106.3 s, then
//! transmits continuously from 107.2 s.

use std::io::{Read, Seek, SeekFrom};
use std::path::PathBuf;

use etere_dsp::ident::Ident;
use etere_dsp::snapshot::{Snapshotter, Target};
use etere_dsp::synth::measure_channel;

const FILE: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/../../catture/uhf_462.0_4M.iq");
const CENTRE_HZ: f64 = 462_000_000.0;
const RATE: u32 = 4_000_000;
/// Where the board shows the carrier in this recording.
const DMR_HZ: f64 = 460_534_200.0;

fn path() -> Option<PathBuf> {
    let p = PathBuf::from(FILE);
    if p.exists() {
        Some(p)
    } else {
        println!("SKIP: {FILE} not found");
        None
    }
}

fn read(p: &PathBuf, start_s: f64, len_s: f64) -> Vec<i8> {
    let n = (len_s * RATE as f64) as usize;
    let first = (start_s * RATE as f64) as u64;
    let mut f = std::fs::File::open(p).unwrap();
    f.seek(SeekFrom::Start(first * 2)).unwrap();
    let mut b = vec![0u8; 2 * n];
    f.read_exact(&mut b).unwrap();
    b.into_iter().map(|v| v as i8).collect()
}

fn target() -> Target {
    Target { id: 1, freq_hz: DMR_HZ, width_hz: 11_000.0, hint: None, channel_hz: 12_500.0, plausible: vec![] }
}

/// (ident, colour code) of one analysis.
fn look(snap: &mut Snapshotter, iq: &[i8]) -> (Ident, Option<u8>) {
    let o = snap.analyse(iq, CENTRE_HZ, &[target()]).remove(0);
    (o.snap.ident, o.fsk.and_then(|f| f.colour_code))
}

/// The colour code read in the continuous part (from 108 s).
fn continuous_cc(p: &PathBuf, snap: &mut Snapshotter) -> Option<u8> {
    let (id, cc) = look(snap, &read(p, 108.0, 1.0));
    assert_eq!(id, Ident::Dmr, "continuous part not DMR");
    cc
}

/// A window holding a single burst (the one at 97.48 s) is DMR with the
/// colour code of the continuous transmission.
#[test]
fn one_burst_window_gives_dmr_colour_code() {
    let Some(p) = path() else { return };
    let mut snap = Snapshotter::new(RATE);
    let cc = continuous_cc(&p, &mut snap);
    assert!(cc.is_some(), "no colour code in the continuous part");
    let (id, got) = look(&mut snap, &read(&p, 96.0, 2.0));
    println!("continuous CC {cc:?}, window 96.0-98.0 s: {id:?} CC {got:?}");
    assert_eq!(id, Ident::Dmr);
    assert_eq!(got, cc);
}

/// Burst on/off times (s) from a 1 ms power envelope of the channel: the
/// carrier mixed to 0 Hz, a 250-sample moving average (16 kHz wide), power
/// per millisecond against the median (noise) over the span.
fn burst_times(p: &PathBuf, t0: f64, t1: f64) -> Vec<(f64, f64)> {
    let iq = read(p, t0, t1 - t0);
    let rate = RATE as f64;
    let w = -2.0 * std::f64::consts::PI * (DMR_HZ - CENTRE_HZ) / rate;
    let ms = (rate / 1000.0) as usize;
    let avg = 250usize;
    let mut ring = vec![(0f64, 0f64); avg];
    let (mut si, mut sq) = (0f64, 0f64);
    let mut pw = Vec::new();
    let mut acc = 0f64;
    for (k, c) in iq.as_chunks::<2>().0.iter().enumerate() {
        let (s, co) = (w * k as f64).sin_cos();
        let (i, q) = (c[0] as f64, c[1] as f64);
        let v = (i * co - q * s, i * s + q * co);
        let old = ring[k % avg];
        ring[k % avg] = v;
        si += v.0 - old.0;
        sq += v.1 - old.1;
        acc += si * si + sq * sq;
        if (k + 1) % ms == 0 {
            pw.push(acc);
            acc = 0.0;
        }
    }
    let mut sorted = pw.clone();
    sorted.sort_by(f64::total_cmp);
    let noise = sorted[sorted.len() / 2];
    let mut out = Vec::new();
    let mut on: Option<usize> = None;
    for (k, &v) in pw.iter().enumerate() {
        let up = v > noise * 100.0;
        match (on, up) {
            (None, true) => on = Some(k),
            (Some(a), false) => {
                if k - a >= 20 {
                    out.push((t0 + a as f64 / 1000.0, t0 + k as f64 / 1000.0));
                }
                on = None;
            }
            _ => {}
        }
    }
    out
}

/// The snapshot a re-observation takes once a look is judged present:
/// 0.25 s from the start of the first 42 ms look that overlaps a burst
/// (look start stepped every 10 ms over the 42 ms before each onset, all
/// bursts), analysed as proven present. Prints the share that reads DMR
/// with the colour code of the continuous part; the lead asked for 90 %.
#[test]
#[ignore]
fn dwell_snapshot_reads_the_burst() {
    let Some(p) = path() else { return };
    let bursts = burst_times(&p, 64.0, 107.0);
    let mut snap = Snapshotter::new(RATE);
    let cc = continuous_cc(&p, &mut snap);
    let (mut n, mut ok, mut gated) = (0, 0, 0);
    let mut misses = Vec::new();
    for b in &bursts {
        for k in 0..5 {
            let start = b.0 - 0.040 + 0.010 * k as f64;
            let iq = read(&p, start, 0.25);
            let o = snap.analyse_present(&iq, CENTRE_HZ, &[target()]).remove(0);
            n += 1;
            let got = o.fsk.and_then(|f| f.colour_code);
            if o.snap.ident == Ident::Dmr && got.is_some() && got == cc {
                ok += 1;
                if o.class.is_some_and(|c| c.kind == etere_dsp::SignalKind::NoSignal) {
                    gated += 1;
                }
            } else {
                misses.push(format!("{:.3} {:?}/{:?}", start, o.snap.ident, o.class.map(|c| c.kind)));
            }
        }
    }
    println!("bursts {}: {:?}", bursts.len(), bursts.iter().map(|b| format!("{:.3}+{:.3}", b.0, b.1 - b.0)).collect::<Vec<_>>());
    println!("dwell snapshots: {ok} of {n} DMR CC {cc:?} ({:.1} %), {gated} of them past a NoSignal verdict; misses {misses:?}", 100.0 * ok as f64 / n.max(1) as f64);
    assert!(ok * 10 >= n * 9, "{ok} of {n}");
}

/// Measurement (not an assertion): burst times, and what a 0.25 s
/// snapshot taken right after a 52 ms chunk that saw the burst reads.
#[test]
#[ignore]
fn burst_snapshot_timing() {
    let Some(p) = path() else { return };
    let rate = RATE as f64;
    let off = DMR_HZ - CENTRE_HZ;
    // Envelope every 16.384 ms (65536 samples).
    let (t0, t1) = (64.0, 107.0);
    let iq = read(&p, t0, t1 - t0);
    let step = 65_536usize;
    let mut env = Vec::new();
    for (k, c) in iq.chunks_exact(2 * step).enumerate() {
        let m = measure_channel(c, rate, off, 12_500.0);
        env.push((t0 + (k * step) as f64 / rate, m.snr_db(12_500.0)));
    }
    let mut bursts: Vec<(f64, f64)> = Vec::new();
    let mut on: Option<f64> = None;
    for &(t, s) in &env {
        match (on, s > 15.0) {
            (None, true) => on = Some(t),
            (Some(a), false) => {
                bursts.push((a, t));
                on = None;
            }
            _ => {}
        }
    }
    for b in &bursts {
        println!("burst {:.3}-{:.3} s ({:.3} s)", b.0, b.1, b.1 - b.0);
    }
    let mut snap = Snapshotter::new(RATE);
    let cc = continuous_cc(&p, &mut snap);
    // Chunk of 52 ms that overlaps the burst, snapshot right after it.
    let chunk = 0.052;
    let (mut n, mut dmr, mut with_cc, mut none) = (0, 0, 0, 0);
    for b in &bursts {
        let mut t = b.0 - chunk;
        while t < b.1 {
            let (id, got) = look(&mut snap, &read(&p, t + chunk, 0.25));
            n += 1;
            if id == Ident::Dmr {
                dmr += 1;
                if got.is_some() && got == cc {
                    with_cc += 1;
                }
            }
            if id == Ident::None {
                none += 1;
            }
            t += 0.02;
        }
    }
    println!("snapshots after a chunk that saw a burst: {n}, DMR {dmr}, DMR with CC {with_cc}, nothing {none}");
    // Longer looks that start at a random phase.
    for len in [0.25, 1.5] {
        let (mut n, mut ok) = (0, 0);
        let mut kinds: std::collections::BTreeMap<String, u32> = Default::default();
        let mut t = 66.0;
        while t + len < 106.0 {
            let o = snap.analyse(&read(&p, t, len), CENTRE_HZ, &[target()]).remove(0);
            let got = o.fsk.and_then(|f| f.colour_code);
            n += 1;
            if o.snap.ident == Ident::Dmr && got.is_some() && got == cc {
                ok += 1;
            } else {
                *kinds.entry(format!("{:?}/{:?}/fsk {}", o.snap.ident, o.class.map(|c| c.kind), o.fsk.is_some())).or_default() += 1;
            }
            t += 0.37;
        }
        println!("look {len:.2} s at a random phase: {ok} of {n} DMR with CC; others {kinds:?}");
    }
    // The detector alone on the whole 1.5 s baseband (no classifier gate).
    let mut fsk = etere_dsp::fsk4::Fsk4Detector::new(snap.output_rate());
    let (mut n, mut ok) = (0, 0);
    let mut t = 66.0;
    while t + 1.5 < 106.0 {
        let x = snap.baseband(&read(&p, t, 1.5), CENTRE_HZ, &target());
        n += 1;
        if fsk.detect(&x).and_then(|f| f.colour_code) == cc {
            ok += 1;
        }
        t += 0.37;
    }
    println!("detector alone on 1.5 s at a random phase: {ok} of {n} with the CC");
}

/// The path for looks proven present (`Snapshotter::analyse_present`) on
/// material without any 4FSK system: quiet channels (receiver noise) and
/// analogue voice channels of real recordings must give no DMR, dPMR or
/// NXDN verdict. Windows of 0.25 s; targets found from each window's
/// spectrum (analogue: rows the normal analysis calls voice or modulation;
/// noise: 12.5 kHz channels with nothing 6 dB over the floor), 200 of each.
#[test]
#[ignore]
fn proven_path_no_false_systems() {
    use etere_dsp::{Spectrum, Window};
    let files = [
        (concat!(env!("CARGO_MANIFEST_DIR"), "/../../catture/vhf_172.8_2M.iq"), 172_800_000.0, 2_000_000u32, 240.0),
        (concat!(env!("CARGO_MANIFEST_DIR"), "/../../catture/aria_133.2_2M.iq"), 133_200_000.0, 2_000_000, 300.0),
        (concat!(env!("CARGO_MANIFEST_DIR"), "/../../catture/vhf_162.9_4M.iq"), 162_900_000.0, 4_000_000, 120.0),
    ];
    let (mut analogue, mut noise, mut false_sys) = (0usize, 0usize, Vec::new());
    let mut kinds: std::collections::BTreeMap<String, u32> = Default::default();
    for (file, centre, rate, secs) in files {
        let p = PathBuf::from(file);
        if !p.exists() {
            println!("SKIP: {file} not found");
            continue;
        }
        let mut snap = Snapshotter::new(rate);
        let fft = 8192;
        let mut spec = Spectrum::new(fft, Window::BlackmanHarris);
        let mut frame = Vec::new();
        let bin = rate as f64 / fft as f64;
        let mut t = 1.0;
        while t + 0.25 < secs && (analogue < 200 || noise < 200) {
            let n = (0.25 * rate as f64) as usize;
            let mut f = std::fs::File::open(&p).unwrap();
            f.seek(SeekFrom::Start((t * rate as f64) as u64 * 2)).unwrap();
            let mut b = vec![0u8; 2 * n];
            f.read_exact(&mut b).unwrap();
            let iq: Vec<i8> = b.into_iter().map(|v| v as i8).collect();
            let mut avg = vec![0f64; fft];
            let frames = (n / fft).min(32);
            for k in 0..frames {
                spec.compute(&iq[2 * k * fft..2 * (k + 1) * fft], &mut frame);
                for (a, &d) in avg.iter_mut().zip(&frame) {
                    *a += 10f64.powf(d as f64 / 10.0) / frames as f64;
                }
            }
            let db: Vec<f64> = avg.iter().map(|a| 10.0 * a.max(1e-20).log10()).collect();
            let mut sorted = db.clone();
            sorted.sort_by(f64::total_cmp);
            let floor = sorted[fft / 2];
            // Candidate channels every 12.5 kHz within +-40 % of the band.
            let mut targets = Vec::new();
            let mut quiet = Vec::new();
            let mut off = -0.4 * rate as f64;
            while off < 0.4 * rate as f64 {
                if off.abs() > 50_000.0 {
                    let k = (fft as f64 / 2.0 + off / bin) as usize;
                    let half = (6_250.0 / bin) as usize;
                    let peak = db[k - half..k + half].iter().cloned().fold(f64::MIN, f64::max) - floor;
                    let tg = Target { id: targets.len() as u32 + quiet.len() as u32, freq_hz: centre + off, width_hz: 11_000.0, hint: None, channel_hz: 12_500.0, plausible: vec![] };
                    if peak >= 15.0 {
                        targets.push(tg);
                    } else if peak < 6.0 && quiet.len() < 2 {
                        quiet.push(tg);
                    }
                }
                off += 12_500.0;
            }
            targets.truncate(12);
            let normal = snap.analyse(&iq, centre, &targets);
            let analog: Vec<Target> = targets
                .iter()
                .zip(&normal)
                .filter(|(_, o)| matches!(o.snap.ident, Ident::VoiceFm | Ident::VoiceAm | Ident::ModulationFm | Ident::ModulationAm))
                .map(|(t, _)| t.clone())
                .collect();
            let mut look = Vec::new();
            if analogue < 200 {
                analogue += analog.len();
                look.extend(analog);
            }
            if noise < 200 {
                noise += quiet.len();
                look.extend(quiet);
            }
            for o in snap.analyse_present(&iq, centre, &look) {
                *kinds.entry(format!("{:?}", o.snap.ident)).or_default() += 1;
                if matches!(o.snap.ident, Ident::Dmr | Ident::Dpmr | Ident::Nxdn) {
                    false_sys.push(format!("{file} {t:.2} s {:.4} MHz {:?}", o.freq_hz / 1e6, o.snap.ident));
                }
            }
            t += 0.6;
        }
    }
    println!("proven path: {analogue} analogue windows, {noise} noise windows; verdicts {kinds:?}; DMR/dPMR/NXDN: {false_sys:?}");
    assert!(false_sys.is_empty());
}
