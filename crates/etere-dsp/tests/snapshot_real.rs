//! Identification snapshots on real recordings (`catture/`, not in the
//! repository: the tests skip when a file is missing). Ignored by default
//! (slow): `cargo test --release --test snapshot_real -- --ignored --nocapture`.
//!
//! - Synthetic DMR / dPMR / NXDN added to the real noise of a 20 MS/s
//!   recording at quiet frequencies: detection rates per S/N.
//! - The same frequencies without anything added, and real emissions of the
//!   recordings (FM voice, AM voice, digital carriers, steady lines):
//!   what the snapshots call them, so false alarms show.

use std::io::{Read, Seek, SeekFrom};
use std::path::PathBuf;

use etere_dsp::ident::Ident;
use etere_dsp::snapshot::{Snapshotter, Target, SNAPSHOT_S};
use etere_dsp::synth::{generate_digital, generate_fsk4, measure_channel, DigitalSpec, Fsk4Frames, Fsk4Spec};
use etere_dsp::Mode;

struct Capture {
    path: PathBuf,
    centre_hz: f64,
    rate: u32,
    seconds: f64,
}

fn capture(name: &str) -> Option<Capture> {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../catture").join(name);
    if !path.exists() {
        println!("SKIP: {} not found", path.display());
        return None;
    }
    let meta = std::fs::read_to_string(path.with_extension("meta")).ok()?;
    let get = |k: &str| meta.lines().find_map(|l| l.strip_prefix(&format!("{k}="))).map(|v| v.to_string());
    Some(Capture { centre_hz: get("centre_hz")?.parse().ok()?, rate: get("rate")?.parse().ok()?, seconds: get("seconds")?.parse().ok()?, path })
}

fn window(c: &Capture, k: usize) -> Vec<i8> {
    let n = (SNAPSHOT_S * c.rate as f64) as usize;
    let mut f = std::fs::File::open(&c.path).unwrap();
    f.seek(SeekFrom::Start((k * n * 2) as u64)).unwrap();
    let mut b = vec![0u8; 2 * n];
    f.read_exact(&mut b).unwrap();
    b.into_iter().map(|v| v as i8).collect()
}

fn windows(c: &Capture) -> usize {
    (c.seconds / SNAPSHOT_S).floor() as usize
}

fn target(id: u32, f: f64, width: f64, hint: Option<Mode>) -> Target {
    Target { id, freq_hz: f, width_hz: width, hint, channel_hz: 12_500.0, plausible: vec![] }
}

/// Per-component noise variance (counts^2) next to `offset` (from the
/// Blackman-Harris spectrum of `measure_channel`).
fn noise_var(iq: &[i8], rate: f64, offset: f64) -> f64 {
    let m = measure_channel(iq, rate, offset, 12_500.0);
    m.noise_local / (2.0 * 65536.0 * 0.2580)
}

/// `iq` plus `s` (a strong synthetic signal, counts) scaled by `g`, rounded.
fn add(iq: &[i8], s: &[i8], g: f64) -> Vec<i8> {
    iq.iter().zip(s).map(|(&a, &b)| (a as f64 + g * b as f64).round().clamp(-127.0, 127.0) as i8).collect()
}

#[test]
#[ignore]
fn synthetic_4fsk_in_real_noise() {
    let Some(c) = capture("s20_463.75.iq") else { return };
    let rate = c.rate as f64;
    // Quiet frequencies of this recording (no entry in the reference scan).
    let offsets = [457_300_000.0 - c.centre_hz, 464_300_000.0 - c.centre_hz, 466_200_000.0 - c.centre_hz, 470_600_000.0 - c.centre_hz];
    let systems = [("DMR repeater", Fsk4Frames::DmrBs { cc: 5 }, Ident::Dmr), ("DMR handheld", Fsk4Frames::DmrMs { cc: 9 }, Ident::Dmr), ("dPMR", Fsk4Frames::Dpmr, Ident::Dpmr), ("NXDN", Fsk4Frames::Nxdn, Ident::Nxdn)];
    let snrs = [6.0, 9.0, 12.0, 20.0];
    let nwin = windows(&c).min(16);
    let mut snap = Snapshotter::new(c.rate);
    let n = (SNAPSHOT_S * rate) as usize;
    // Without anything added: what the quiet frequencies are called.
    let mut alarms = 0;
    let mut looks = 0;
    for k in 0..nwin {
        let iq = window(&c, k);
        let t: Vec<Target> = offsets.iter().enumerate().map(|(i, &o)| target(i as u32, c.centre_hz + o, 12_500.0, Some(Mode::Nfm))).collect();
        for o in snap.analyse(&iq, c.centre_hz, &t) {
            looks += 1;
            if o.snap.ident != Ident::None && o.snap.ident != Ident::Unknown {
                alarms += 1;
                println!("  real noise {:.4} MHz window {k}: {:?} {}", o.freq_hz / 1e6, o.snap.ident, o.snap.extra);
            }
        }
    }
    println!("real noise: {alarms} results other than 'nothing'/'unknown' in {looks} looks");
    assert_eq!(alarms, 0);
    for (name, frames, expect) in systems {
        for snr in snrs {
            let (mut right, mut digital, mut wrong, mut total, mut cc_right, mut cc_wrong) = (0, 0, 0, 0, 0, 0);
            for k in 0..nwin {
                let iq = window(&c, k);
                let oi = k % offsets.len();
                let off = offsets[oi];
                let var = noise_var(&iq, rate, off);
                // Signal power in counts^2 for this S/N in 12.5 kHz.
                let p = 2.0 * var * 12_500.0 / rate * 10f64.powf(snr / 10.0);
                let mut spec = Fsk4Spec::new(rate, off, 0.25, frames, 100 + k as u64);
                spec.start_symbol = k * 397;
                let s = generate_fsk4(&spec, n);
                // The synthetic power while on is 0.25 FS = 0.25*128^2 counts^2.
                let g = (p / (0.25 * 128.0 * 128.0)).sqrt();
                let x = add(&iq, &s, g);
                let o = &snap.analyse(&x, c.centre_hz, &[target(0, c.centre_hz + off, 12_500.0, Some(Mode::Nfm))])[0];
                total += 1;
                match o.snap.ident {
                    i if i == expect || (expect != Ident::Dmr && matches!(i, Ident::Dpmr | Ident::Nxdn)) => right += 1,
                    Ident::Digital => digital += 1,
                    Ident::None | Ident::Unknown => {}
                    _ => wrong += 1,
                }
                if o.snap.ident == Ident::Dmr && o.snap.extra & 0x1F != 0 {
                    let cc = (o.snap.extra & 0x1F) as u8 - 1;
                    match frames {
                        Fsk4Frames::DmrBs { cc: x } | Fsk4Frames::DmrMs { cc: x } if x == cc => cc_right += 1,
                        _ => cc_wrong += 1,
                    }
                }
            }
            println!("{name:<15} {snr:>4} dB: recognised {right}/{total}, only 'digital' {digital}, other type {wrong}, right CC {cc_right}, wrong CC {cc_wrong}");
            assert_eq!(wrong, 0, "{name} {snr} dB");
            assert_eq!(cc_wrong, 0, "{name} {snr} dB");
        }
    }    // TETRA (pi/4-DQPSK, 18 ksymbols/s, root-raised-cosine 0.35), S/N in
    // its 25 kHz channel; the target as wide as the scan measures it.
    for snr in [6.0, 9.0, 12.0, 20.0] {
        let (mut right, mut digital, mut wrong, mut total) = (0, 0, 0, 0);
        for k in 0..nwin {
            let iq = window(&c, k);
            let off = offsets[k % offsets.len()];
            let var = noise_var(&iq, rate, off);
            let p = 2.0 * var * 25_000.0 / rate * 10f64.powf(snr / 10.0);
            let s = generate_digital(&DigitalSpec::tetra(rate, off, 0.25, 0.0, 300 + k as u64), n);
            let g = (p / (0.25 * 128.0 * 128.0)).sqrt();
            let x = add(&iq, &s, g);
            let o = &snap.analyse(&x, c.centre_hz, &[target(0, c.centre_hz + off, 22_000.0, Some(Mode::Nfm))])[0];
            total += 1;
            match o.snap.ident {
                Ident::Tetra => right += 1,
                Ident::Digital => digital += 1,
                Ident::None | Ident::Unknown => {}
                _ => wrong += 1,
            }
        }
        println!("TETRA          {snr:>4} dB: recognised {right}/{total}, only 'digital' {digital}, other type {wrong}");
        assert_eq!(wrong, 0, "TETRA {snr} dB");
    }
}

#[test]
#[ignore]
fn real_emissions() {
    // (recording, frequency, width, band hint, what it is per the reference
    // scans / listening)
    let cases: [(&str, f64, f64, Option<Mode>); 13] = [
        ("s20_463.75.iq", 462_021_790.0, 20_000.0, Some(Mode::Nfm)),
        ("s20_463.75.iq", 462_896_729.0, 20_000.0, Some(Mode::Nfm)),
        ("s20_463.75.iq", 463_171_387.0, 20_000.0, Some(Mode::Nfm)),
        ("s20_463.75.iq", 463_496_704.0, 20_000.0, Some(Mode::Nfm)),
        ("s20_463.75.iq", 459_006_042.0, 2_400.0, Some(Mode::Nfm)),
        ("s20_463.75.iq", 465_096_436.0, 7_900.0, Some(Mode::Nfm)),
        ("e_c172500_8M.iq", 172_719_000.0, 11_000.0, Some(Mode::Nfm)),
        ("e_c172500_8M.iq", 173_763_000.0, 11_000.0, Some(Mode::Nfm)),
        ("d_173761_c173500_8M.iq", 173_761_000.0, 11_000.0, Some(Mode::Nfm)),
        // DMR repeater (colour code 2) and the weaker line 24.5 kHz below it.
        ("s20_418.75.iq", 420_502_700.0, 9_000.0, Some(Mode::Nfm)),
        ("s20_418.75.iq", 420_478_300.0, 7_000.0, Some(Mode::Nfm)),
        ("c_122000_8M.iq", 122_000_000.0, 6_000.0, Some(Mode::Am)),
        ("a_122100_c121850_8M.iq", 122_100_000.0, 6_000.0, Some(Mode::Am)),
    ];
    let mut syncs = 0;
    for (name, f, w, hint) in cases {
        let Some(c) = capture(name) else { continue };
        let mut snap = Snapshotter::new(c.rate);
        let mut counts: Vec<(String, u32)> = Vec::new();
        // REAL_WINDOWS: how many 0.25 s windows per recording (default 32).
        let nwin: usize = std::env::var("REAL_WINDOWS").ok().and_then(|v| v.parse().ok()).unwrap_or(32);
        for k in 0..windows(&c).min(nwin) {
            let iq = window(&c, k);
            let o = &snap.analyse(&iq, c.centre_hz, &[target(0, f, w, hint)])[0];
            if matches!(o.snap.ident, Ident::Dmr | Ident::Dpmr | Ident::Nxdn) {
                syncs += 1;
            }
            if std::env::var("REAL_DEBUG").is_ok_and(|v| name.starts_with(&v)) {
                println!("  {k}: {:?} {} {:?} {:?}", o.snap.ident, o.snap.extra, o.class.map(|c| (c.kind, c.confidence, c.runner_up, c.features.symbol_rate_hz, c.features.symbol_line_db, c.occupied_bw_hz, c.features.am_band_db, c.features.pm_band_db, c.features.carrier_fraction, c.snr_db)), o.fm_line);
            }
            let key = match o.snap.ident {
                Ident::Digital if o.snap.extra & 0x7FFF != 0 => format!("Digital {}", o.snap.extra & 0x7FFF),
                i => format!("{i:?}"),
            };
            match counts.iter_mut().find(|x| x.0 == key) {
                Some(x) => x.1 += 1,
                None => counts.push((key, 1)),
            }
        }
        println!("{name} {:.4} MHz: {counts:?}", f / 1e6);
    }
    println!("DMR/dPMR/NXDN sync words found on real signals: {syncs}");
}

/// 420.478 MHz next to the 420.503 MHz DMR repeater (s20_418.75): is it a
/// replica of the repeater (same modulation shifted) or an emission of its
/// own? Correlates the instantaneous frequency of the two, window by
/// window, with lags up to +-2 ms.
#[test]
#[ignore]
fn neighbour_of_dmr_420() {
    let Some(c) = capture("s20_418.75.iq") else { return };
    let mut snap = Snapshotter::new(c.rate);
    let fs = snap.output_rate();
    // 6 kHz low-pass, 70 dB from 10 kHz, decimated by 25 (20 kS/s).
    let taps = etere_dsp::fir::lowpass(6_000.0 / fs, etere_dsp::fir::kaiser_taps(70.0, 4_000.0 / fs), 70.0);
    let narrow = |x: &[etere_dsp::Complex32]| -> Vec<etere_dsp::Complex32> {
        (0..(x.len() - taps.len()) / 25).map(|j| taps.iter().zip(&x[j * 25..]).map(|(t, v)| v * *t).sum()).collect()
    };
    let disc = |y: &[etere_dsp::Complex32]| -> Vec<f64> {
        let d: Vec<f64> = y.windows(2).map(|w| (w[1] * w[0].conj()).arg() as f64).collect();
        let m = d.iter().sum::<f64>() / d.len() as f64;
        d.into_iter().map(|v| v - m).collect()
    };
    for k in 0..windows(&c) {
        let iq = window(&c, k);
        let a = narrow(&snap.baseband(&iq, c.centre_hz, &target(0, 420_502_700.0, 9_000.0, None)));
        let b = narrow(&snap.baseband(&iq, c.centre_hz, &target(1, 420_478_300.0, 7_000.0, None)));
        // The DMR's own skirt at -24.4 kHz, through the same filter.
        let skirt = narrow(&snap.baseband(&iq, c.centre_hz, &target(2, 420_502_700.0 - 24_400.0 + 50_000.0, 7_000.0, None)));
        let ps: f64 = skirt.iter().map(|v| v.norm_sqr() as f64).sum::<f64>() / skirt.len() as f64;
        let pa: f64 = a.iter().map(|v| v.norm_sqr() as f64).sum::<f64>() / a.len() as f64;
        let pb: f64 = b.iter().map(|v| v.norm_sqr() as f64).sum::<f64>() / b.len() as f64;
        let (da, db) = (disc(&a), disc(&b));
        let n = da.len().min(db.len());
        let norm = (da[..n].iter().map(|v| v * v).sum::<f64>() * db[..n].iter().map(|v| v * v).sum::<f64>()).sqrt();
        let mut best = (0i64, 0.0f64);
        for lag in -40i64..=40 {
            let mut s = 0.0;
            for i in 40..n - 40 {
                s += da[i] * db[(i as i64 + lag) as usize];
            }
            if (s / norm).abs() > best.1.abs() {
                best = (lag, s / norm);
            }
        }
        println!("window {k}: noise at 420.528 / 420.503 = {:.1} dB, power 420.478 / 420.503 = {:.1} dB, instantaneous frequency correlation {:.2} (delay {:.0} us)", 10.0 * (ps / pa).log10(), 10.0 * (pb / pa).log10(), best.1, best.0 as f64 * 25.0 / fs * 1e6);
    }
}
