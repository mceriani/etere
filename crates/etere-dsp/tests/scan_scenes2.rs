//! Second correction round: scan scenes built from the board measurements
//! (20 MS/s, 32768-point FFT = 610 Hz/bin, 16 frames averaged, threshold
//! 10 dB). Broadcast FM with stereo-pilot lines in quiet passages, receiver
//! noise humps, intermittent airband channels, internal lines, a carrier
//! that misses passes, adjacent TETRA carriers.
//!
//! "before" = the same detector with sideband grouping disabled and no band
//! information (what the board ran); "after" = grouping on and the band's
//! widest plausible emission given.

use etere_dsp::scan::{
    near_sample_rate_multiple, pick_reobservation_rate, Artefact, Confidence, DwellCriteria, EntryClass, LogEntry, NoiseStructureCriteria,
    ScanConfig, Scanner,
};

const FS: f64 = 20_000_000.0;
const N: usize = 32_768;
const K: usize = 16;
const FLOOR_DB: f64 = -88.0;

#[derive(Clone, Copy, Debug, PartialEq)]
enum Shape {
    /// Broadcast FM, stereo: programme hump, and in quiet passages the
    /// carrier with pilot sidebands at +-19 kHz (-14.4 dB, 7.5 kHz pilot
    /// deviation) and +-38 kHz (-31 dB). Quiet fraction drawn per observation
    /// in 0..quiet_max.
    FmStereo { quiet_max: f64 },
    /// AM voice channel: carrier plus +-3 kHz speech sidebands.
    Am,
    /// RRC alpha 0.35, 18 ksym/s.
    Tetra,
    /// A pure tone (internal line, beacon).
    Tone,
    /// Broad receiver/site hump of the given full width (Hz).
    Hump(f64),
    /// NFM voice channel: in each observation either the bare carrier or,
    /// with the given probability, speech (carrier down 6 dB, voice
    /// spread over +-4.5 kHz 10 dB below the bare carrier).
    Nfm { modulated: f64 },
}

#[derive(Clone, Copy, Debug)]
struct Em {
    f: f64,
    /// Level over the floor, dB (per bin at the peak).
    snr: f64,
    shape: Shape,
    /// Probability of being on in a given observation (chunk).
    presence: f64,
}

fn em(f: f64, snr: f64, shape: Shape) -> Em {
    Em { f, snr, shape, presence: 1.0 }
}

struct Rng(u64);
impl Rng {
    /// xorshift64* (scrambled output: plain xorshift bits are correlated).
    fn u(&mut self) -> f64 {
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        let v = self.0.wrapping_mul(0x2545_F491_4F6C_DD1D);
        ((v >> 11) as f64 + 0.5) / (1u64 << 53) as f64
    }
    fn gamma_k(&mut self) -> f64 {
        (0..K).map(|_| -self.u().ln()).sum::<f64>() / K as f64
    }
}

/// A tone as sampled by 610 Hz bins: Gaussian wide enough that an
/// off-centre tone loses ~1 dB at most (Blackman-Harris scalloping), not the
/// several dB a too-narrow point-sampled line would.
fn tone(a: f64) -> f64 {
    (-(a / 450.0).powi(2)).exp()
}

/// Relative density at offset `d` (quiet fraction `q` for FM).
fn density(shape: Shape, d: f64, q: f64) -> f64 {
    let a = d.abs();
    match shape {
        Shape::FmStereo { .. } => {
            let hump = (-(a / 65_000.0).powi(4)).exp();
            let lines = 0.93 * tone(a) + 0.036 * (tone(a - 19_000.0) + tone(a + 19_000.0)) + 0.0007 * (tone(a - 38_000.0) + tone(a + 38_000.0));
            // A carrier line holds the power of a whole hump: scale so that
            // the hump level (programme) and the line level (quiet) compare
            // as in a 610 Hz bin (the programme spreads over ~200 bins).
            (1.0 - q) * hump + q * 200.0 * lines
        }
        Shape::Am => tone(a) + 0.02 * (-(a / 2_500.0).powi(2)).exp(),
        Shape::Tetra => {
            let (f1, f2) = (5_850.0, 12_150.0);
            if a <= f1 {
                1.0
            } else if a <= f2 {
                (0.5 * (1.0 + (std::f64::consts::PI * (a - f1) / (f2 - f1)).cos())).max(1e-6)
            } else {
                1e-6
            }
        }
        Shape::Tone => tone(a),
        Shape::Hump(w) => (-(a / (w / 2.0)).powi(2) * 2.3).exp(), // -10 dB at +-w/2
        Shape::Nfm { .. } => (1.0 - q) * tone(a) + q * (0.25 * tone(a) + 0.1 * (-(a / 4_500.0).powi(6)).exp()),
    }
}

fn extent(shape: Shape) -> f64 {
    match shape {
        Shape::FmStereo { .. } => 110_000.0,
        Shape::Am => 6_000.0,
        Shape::Tetra => 12_500.0,
        Shape::Tone => 2_000.0,
        Shape::Hump(w) => w,
        Shape::Nfm { .. } => 9_000.0,
    }
}

/// One averaged chunk spectrum (dBFS), with BH window smear, uneven floor,
/// DC spike, 35 dB IQ images.
fn chunk(ems: &[Em], centre: f64, rng: &mut Rng) -> Vec<f32> {
    let bin = FS / N as f64;
    let mut p: Vec<f64> = (0..N)
        .map(|i| {
            let off = (i as f64 - N as f64 / 2.0) * bin;
            let x = off / (FS / 2.0);
            10f64.powf((FLOOR_DB + 2.0 - 4.0 * x * x + 0.7 * (2.0 * std::f64::consts::PI * off / 1.3e6).sin()) / 10.0)
        })
        .collect();
    let floor_lin = 10f64.powf(FLOOR_DB / 10.0);
    for e in ems {
        if rng.u() >= e.presence {
            continue;
        }
        let q = match e.shape {
            Shape::FmStereo { quiet_max } => quiet_max * rng.u(),
            Shape::Nfm { modulated } => (rng.u() < modulated) as u8 as f64,
            _ => 0.0,
        };
        let peak = floor_lin * 10f64.powf(e.snr / 10.0);
        let norm = match e.shape {
            Shape::FmStereo { .. } | Shape::Nfm { .. } => density(e.shape, 0.0, 0.0),
            _ => density(e.shape, 0.0, q),
        };
        for (f, scale) in [(e.f, 1.0), (2.0 * centre - e.f, 10f64.powf(-3.5))] {
            let lo = (((f - extent(e.shape) - centre) / bin) + N as f64 / 2.0).floor().max(0.0) as usize;
            let hi = ((((f + extent(e.shape) - centre) / bin) + N as f64 / 2.0).ceil() as usize).min(N - 1);
            for (i, v) in p.iter_mut().enumerate().take(hi + 1).skip(lo) {
                let fi = centre + (i as f64 - N as f64 / 2.0) * bin;
                *v += scale * peak * density(e.shape, fi - f, q) / norm;
            }
        }
    }
    for d in -2i64..=2 {
        p[(N as i64 / 2 + d) as usize] += 10f64.powf((-55.0 - 6.0 * d.abs() as f64) / 10.0);
    }
    let k = [1e-9, 1e-3, 0.08, 0.51, 1.0, 0.51, 0.08, 1e-3, 1e-9];
    let ks: f64 = k.iter().sum();
    let src = p.clone();
    for (i, v) in p.iter_mut().enumerate() {
        let mut acc = 0.0;
        for (j, &w) in k.iter().enumerate() {
            let idx = i as i64 + j as i64 - 4;
            if (0..N as i64).contains(&idx) {
                acc += w * src[idx as usize];
            }
        }
        *v = acc / ks;
    }
    for (i, v) in p.iter_mut().enumerate() {
        let edge = ((i as f64 - N as f64 / 2.0).abs() / (N as f64 / 2.0) - 0.8).max(0.0);
        *v *= 10f64.powf(-80.0 * edge / 10.0) * rng.gamma_k();
    }
    p.iter().map(|&v| (10.0 * v.log10()) as f32).collect()
}

fn scan(ems: &[Em], cfg: ScanConfig, passes: u32, seed: u64) -> Scanner {
    let mut sc = Scanner::new(cfg);
    let mut rng = Rng(seed);
    let tunes = sc.tunes().to_vec();
    for _ in 0..passes {
        for t in &tunes {
            let sp = chunk(ems, t.centre_hz, &mut rng);
            sc.add_chunk(t.centre_hz, &sp);
        }
        sc.end_pass();
    }
    sc
}

/// As `scan`, but an intermittent emission is on or off for a whole pass
/// (an ATC transmission lasts seconds, a pass ~0.5 s): both tunings of the
/// pass see the same state, as on the air.
fn scan_passwise(ems: &[Em], cfg: ScanConfig, passes: u32, seed: u64) -> Scanner {
    let mut sc = Scanner::new(cfg);
    let mut rng = Rng(seed);
    let tunes = sc.tunes().to_vec();
    for _ in 0..passes {
        let on: Vec<Em> = ems.iter().map(|e| Em { presence: if rng.u() < e.presence { 1.0 } else { 0.0 }, ..*e }).collect();
        for t in &tunes {
            let sp = chunk(&on, t.centre_hz, &mut rng);
            sc.add_chunk(t.centre_hz, &sp);
        }
        sc.end_pass();
    }
    sc
}

fn cfg(start: f64, stop: f64, max_emission: Option<f64>) -> ScanConfig {
    let mut c = ScanConfig::new(start, stop, FS);
    c.frames_averaged = K as u32;
    c.max_emission_hz = max_emission;
    c
}

fn entries_near(sc: &Scanner, f: f64, half: f64) -> Vec<&LogEntry> {
    sc.log().entries().iter().filter(|e| (e.peak_hz - f).abs() <= half || (e.lo_hz <= f && f <= e.hi_hz)).collect()
}

fn fm_band(seed: u64) -> Vec<Em> {
    let mut rng = Rng(seed);
    let mut v = Vec::new();
    let mut f = 87.6e6;
    while f < 107.95e6 {
        v.push(em(f, 8.0 + 45.0 * rng.u(), Shape::FmStereo { quiet_max: 0.9 }));
        f += [200_000.0, 300_000.0, 400_000.0, 500_000.0][(rng.u() * 4.0) as usize % 4];
    }
    v
}

/// Item 1: one entry per broadcast station.
#[test]
fn fm_stations_with_pilot_are_one_entry_each() {
    let nsc = NoiseStructureCriteria::default();
    for (label, max_em) in [("before (no grouping, no band info)", Some(0.0)), ("after (grouping, max emission 300 kHz)", Some(300_000.0))] {
        let (mut present, mut one, mut split, mut missed, mut confirmed, mut stations) = (0, 0, 0, 0, 0, 0);
        for seed in 1..=3 {
            let ems = fm_band(seed);
            let sc = scan(&ems, cfg(87.5e6, 108e6, max_em), 3, seed + 10);
            stations += ems.len();
            confirmed += sc
                .log()
                .entries()
                .iter()
                .filter(|e| e.confidence() == Confidence::Confirmed && e.class(max_em, &nsc) == EntryClass::Emission)
                .count();
            for e in ems.iter().filter(|e| e.snr >= 13.0) {
                present += 1;
                let n = sc.log().entries().iter().filter(|x| (x.peak_hz - e.f).abs() <= 60_000.0 && x.artefact().is_none()).count();
                match n {
                    0 => missed += 1,
                    1 => one += 1,
                    _ => split += 1,
                }
            }
        }
        println!(
            "FM band, 3 scenes x 3 passes, {label}: stations {stations} (present >= 13 dB: {present}); one entry {one}, split {split}, missed {missed}; confirmed emission entries {confirmed}"
        );
        if label.starts_with("after") {
            assert!(split <= present / 50, "split {split} of {present}");
            assert!(missed <= present / 50, "missed {missed}");
            assert!(confirmed as f64 <= stations as f64 * 1.05, "confirmed {confirmed} for {stations} stations");
        }
    }
}

fn airband() -> (Vec<Em>, Vec<f64>, Vec<f64>) {
    let mut v = vec![
        // Active ATC channels (presence per observation, SNR as measured).
        Em { f: 126_750_000.0, snr: 31.0, shape: Shape::Am, presence: 0.4 },
        Em { f: 125_625_000.0, snr: 25.0, shape: Shape::Am, presence: 0.3 },
        Em { f: 126_300_000.0, snr: 22.0, shape: Shape::Am, presence: 0.3 },
        Em { f: 123_600_000.0, snr: 20.0, shape: Shape::Am, presence: 0.25 },
        Em { f: 124_200_000.0, snr: 18.0, shape: Shape::Am, presence: 0.4 },
        // The club channel: seen rarely, 20 dB, next to artefacts.
        Em { f: 122_000_000.0, snr: 20.0, shape: Shape::Am, presence: 0.2 },
    ];
    let atc: Vec<f64> = v.iter().map(|e| e.f).collect();
    // Internal family and lines near sample-rate multiples (persistent).
    let internal = vec![121_168_900.0, 124_769_500.0, 129_393_600.0, 131_700_200.0, 134_003_900.0, 122_071_000.0, 128_016_000.0, 136_032_000.0];
    for &f in &internal {
        v.push(Em { f, snr: 16.0 + 6.0 * ((f / 1e5).fract()), shape: Shape::Tone, presence: 0.93 });
    }
    // Lines at multiples of fs/2 (10 MHz at 20 MS/s).
    for f in [120e6, 130e6] {
        v.push(em(f, 35.0, Shape::Tone));
    }
    // Receiver humps 45-58 kHz wide at ~50 % presence.
    for (f, w) in [(119.23e6, 45e3), (119.28e6, 50e3), (120.20e6, 58e3), (122.51e6, 52e3), (128.21e6, 47e3), (129.44e6, 45e3), (134.07e6, 55e3), (136.38e6, 50e3)] {
        v.push(Em { f, snr: 12.0, shape: Shape::Hump(w), presence: 0.5 });
    }
    (v, atc, internal)
}

/// Items 2 and 6: humps are noise structure, ATC channels survive and are
/// not dragged into artefact flags, lines near sample-rate multiples are suspect.
#[test]
fn airband_humps_lines_and_intermittent_channels() {
    let (ems, atc, internal) = airband();
    let nsc = NoiseStructureCriteria::default();
    let humps: Vec<&Em> = ems.iter().filter(|e| matches!(e.shape, Shape::Hump(_))).collect();
    for (label, max_em) in [("before (no band info)", None), ("after (max emission 25 kHz)", Some(25_000.0))] {
        // 8 passes; transmissions on or off for whole passes (round 4:
        // confirmation needs the other tuning of the same pass to see it).
        let sc = scan_passwise(&ems, cfg(118e6, 137e6, max_em), 8, 5);
        let hump_entries: Vec<&LogEntry> = humps.iter().flat_map(|h| entries_near(&sc, h.f, 10_000.0)).collect();
        let as_signal = hump_entries.iter().filter(|e| e.confidence() == Confidence::Confirmed && e.class(max_em, &nsc) == EntryClass::Emission).count();
        let as_noise = hump_entries.iter().filter(|e| e.class(max_em, &nsc) == EntryClass::NoiseStructure).count();
        println!("airband, {label}: {} hump entries: {as_signal} confirmed as signals, {as_noise} noise structure", hump_entries.len());
        for e in &hump_entries {
            println!("    hump entry {:.4} w {:.1}k widest {:.1}k snr {:.1} obs {}/{} {:?} {:?}", e.peak_hz / 1e6, e.width_hz / 1e3, e.widest_hz / 1e3, e.snr_db, e.observations, e.looked, e.confidence(), e.class(max_em, &nsc));
        }
        if max_em.is_some() {
            assert_eq!(as_signal, 0, "humps reported as signals");
            for &f in &atc {
                let es = entries_near(&sc, f, 4_000.0);
                for e in &es {
                    println!("  ATC {:.3}: obs {}/{} snr {:.1} {:?} {:?}", f / 1e6, e.observations, e.looked, e.snr_db, e.confidence(), e.class(max_em, &nsc));
                    assert!(e.artefact().is_none(), "real channel flagged: {e:?}");
                }
                // On the air in two passes or more: confirmed. One pass only:
                // listed, unconfirmed (round 4 rule), never an artefact.
                if f != 122_000_000.0 && es.iter().any(|e| e.hits >= 2) {
                    assert!(es.iter().any(|e| e.confidence() == Confidence::Confirmed), "ATC {f} not confirmed");
                }
                assert!(!es.is_empty() || f == 122_000_000.0, "ATC {f} lost"); // 122.000: on 20 % of passes, may never key up
            }
            for &f in &internal {
                if let Some(e) = entries_near(&sc, f, 2_000.0).first() {
                    println!("  internal {:.4}: obs {}/{} {:?} near-multiple {:?}", f / 1e6, e.observations, e.looked, e.artefact(), e.near_sample_rate_multiple_hz);
                }
            }
            let cands = sc.log().internal_check_candidates(&Default::default());
            let cand_f: Vec<f64> = cands.iter().map(|&i| sc.log().get(i).unwrap().peak_hz).collect();
            let proposed = internal.iter().filter(|&&f| cand_f.iter().any(|c| (c - f).abs() < 2_000.0)).count();
            let atc_proposed = atc.iter().filter(|&&f| cand_f.iter().any(|c| (c - f).abs() < 2_000.0)).count();
            println!("  re-observation proposed: {proposed}/{} internal lines, {atc_proposed} ATC channels", internal.len());
            assert_eq!(atc_proposed, 0);
            assert!(proposed >= internal.len() - 1);
        }
    }
    // Item 6: lines a few tens of kHz from a multiple of 8 MS/s are suspect
    // for a re-observation at 8 MS/s; pick a rate that is far from them.
    for f in [128_016_000.0, 136_032_000.0] {
        assert!(near_sample_rate_multiple(f, 8e6, 50_000.0).is_some());
        let r = pick_reobservation_rate(f, &[8e6, 10e6, 12.5e6]).unwrap();
        println!("  {f}: re-observe at {} MS/s", r / 1e6);
        assert_ne!(r, 8e6);
    }
}

/// Items 2 and 3: UHF humps, adjacent carriers, a carrier missing passes.
#[test]
fn uhf_humps_neighbours_and_missed_passes() {
    let nsc = NoiseStructureCriteria::default();
    let mut ems = vec![
        em(391_072_500.0, 40.0, Shape::Tetra),
        em(391_097_500.0, 25.0, Shape::Tetra), // 15 dB weaker neighbour
        em(390_172_500.0, 28.0, Shape::Tetra),
        em(390_197_500.0, 20.0, Shape::Tetra), // 8 dB weaker neighbour
        Em { f: 393_512_500.0, snr: 30.0, shape: Shape::Tetra, presence: 0.92 },
    ];
    for (f, w) in [(381.37e6, 135e3), (385.98e6, 160e3), (395.25e6, 180e3), (399.86e6, 150e3)] {
        ems.push(em(f, 9.0, Shape::Hump(w)));
    }
    let max_em = Some(30_000.0);
    let passes = 8;
    let sc = scan(&ems, cfg(380e6, 400e6, max_em), passes, 3);
    for e in sc.log().entries() {
        println!(
            "  {:>12.6} MHz w {:>6.1} kHz snr {:>5.1} passes {}/{} obs {}/{} {:?} {:?}",
            e.centre_hz / 1e6,
            e.width_hz / 1e3,
            e.snr_db,
            e.hits,
            passes,
            e.observations,
            e.looked,
            e.confidence(),
            e.class(max_em, &nsc)
        );
    }
    // Humps: noise structure, never plain signals.
    for f in [381.37e6, 385.98e6, 395.25e6, 399.86e6] {
        for e in entries_near(&sc, f, 20_000.0) {
            assert_ne!(e.class(max_em, &nsc), EntryClass::Emission, "hump at {f} reported as a signal: {e:?}");
        }
    }
    // Carriers and their weaker neighbours: separate entries, centres within 1.5 kHz.
    for f in [391_072_500.0, 391_097_500.0, 390_172_500.0, 390_197_500.0, 393_512_500.0] {
        let es: Vec<&LogEntry> = sc.log().entries().iter().filter(|e| (e.centre_hz - f).abs() < 1_500.0).collect();
        assert_eq!(es.len(), 1, "carrier {f}: {} entries", es.len());
    }
    // The carrier that misses ~8 % of the passes is still selected for a dwell.
    let ids = sc.log().dwell_candidates(sc.passes_completed(), &DwellCriteria::default());
    let picked: Vec<f64> = ids.iter().map(|&i| sc.log().get(i).unwrap().centre_hz).collect();
    println!("  dwell: {:?}", picked.iter().map(|f| format!("{:.4}", f / 1e6)).collect::<Vec<_>>());
    assert!(picked.iter().any(|f| (f - 393_512_500.0).abs() < 2_000.0));
    assert!(picked.iter().any(|f| (f - 391_072_500.0).abs() < 2_000.0));
    let _ = Artefact::CentreRelative;
}


/// Round 7: in a long scan, intermittent narrow stations (on in ~1 pass in
/// 6, for runs of a few passes, both tunings) under a hump that appears now
/// and then (40 kHz, 22 dB, a third of the passes) each keep their own
/// entry, confirmed, at their own frequency: a passing wide detection never
/// swallows them. Fails on the round-6 log (stations folded into the wide
/// entry, classed as noise structure).
#[test]
fn intermittent_stations_under_a_passing_hump_are_kept() {
    // The geometry of the long 140-175 MHz scan: the range touches a wide
    // allocation, so the widest plausible emission is 1.536 MHz, and no
    // raster is known. Intermittent narrow stations: one 20 kHz beside a
    // hump that appears now and then, two 36 kHz apart (one of them strong
    // and frequent), two 360 kHz apart.
    let stations = [155_648_800.0, 173_386_200.0, 173_422_200.0, 162_237_500.0, 162_598_900.0];
    let mut ems: Vec<Em> = vec![
        Em { f: stations[0], snr: 22.0, shape: Shape::Am, presence: 0.1 },
        Em { f: stations[1], snr: 26.0, shape: Shape::Am, presence: 0.8 },
        Em { f: stations[2], snr: 22.0, shape: Shape::Am, presence: 0.25 },
        Em { f: stations[3], snr: 22.0, shape: Shape::Am, presence: 0.5 },
        Em { f: stations[4], snr: 22.0, shape: Shape::Am, presence: 0.3 },
    ];
    ems.push(Em { f: 155_630_000.0, snr: 20.0, shape: Shape::Hump(36_000.0), presence: 0.3 });
    let max_em = Some(1_536_000.0);
    let sc = scan_passwise(&ems, cfg(150e6, 175e6, max_em), 300, 11);
    let nsc = NoiseStructureCriteria::default();
    for &f in &stations {
        let near: Vec<&LogEntry> = sc.log().entries().iter().filter(|e| (e.peak_hz - f).abs() < 2_000.0 && e.width_hz <= 25_000.0).collect();
        for e in &near {
            println!("  {:.4}: w {:.1}k obs {}/{} +{}/-{} {:?} {:?}", e.peak_hz / 1e6, e.width_hz / 1e3, e.observations, e.looked, e.corroborated, e.contradicted, e.confidence(), e.class(max_em, &nsc));
        }
        assert!(
            near.iter().any(|e| e.confidence() == Confidence::Confirmed && e.class(max_em, &nsc) == EntryClass::Emission),
            "station {:.4} MHz lost", f / 1e6
        );
    }
}

/// Round 8, item 1: an NFM station seen now as its bare carrier (2-3 kHz)
/// and now speaking (8-12 kHz) is one entry, at the carrier; its neighbours
/// on the 12.5 kHz raster stay apart. The geometry of the long 140-175 MHz
/// scans: widest plausible emission 1.536 MHz, no raster.
#[test]
fn nfm_carrier_bare_and_modulated_is_one_entry() {
    let stations = [162_237_500.0, 162_250_000.0, 162_262_500.0, 170_035_000.0];
    let ems: Vec<Em> = stations.iter().map(|&f| Em { f, snr: 24.0, shape: Shape::Nfm { modulated: 0.5 }, presence: 0.5 }).collect();
    let max_em = Some(1_536_000.0);
    let sc = scan_passwise(&ems, cfg(160e6, 172e6, max_em), 120, 21);
    let nsc = NoiseStructureCriteria::default();
    for &f in &stations {
        let near: Vec<&LogEntry> = sc
            .log()
            .entries()
            .iter()
            .filter(|e| (e.peak_hz - f).abs() <= 3_000.0 && e.class(Some(25_000.0), &nsc) == EntryClass::Emission)
            .collect();
        for e in &near {
            println!("  {:.4}: centre {:.4} w {:.1}k obs {}/{} {:?}", f / 1e6, e.centre_hz / 1e6, e.width_hz / 1e3, e.observations, e.looked, e.confidence());
        }
        assert_eq!(near.len(), 1, "station {:.4} MHz: {} entries", f / 1e6, near.len());
        assert_eq!(near[0].confidence(), Confidence::Confirmed);
        assert!((near[0].centre_hz - f).abs() <= 3_000.0, "listed at {:.4}", near[0].centre_hz / 1e6);
    }
}

/// Round 8, item 2: a line verified real by a re-observation is confirmed,
/// even if the scan saw it in a single pass.
#[test]
fn verified_real_line_is_confirmed() {
    let ems = [Em { f: 153_248_900.0, snr: 20.0, shape: Shape::Tone, presence: 1.0 }];
    let mut sc = scan_passwise(&ems, cfg(150e6, 156e6, Some(1_536_000.0)), 1, 5);
    let id = sc.log().entries().iter().find(|e| (e.peak_hz - ems[0].f).abs() < 2_000.0).expect("line").id;
    assert_ne!(sc.log().entries().iter().find(|e| e.id == id).unwrap().confidence(), Confidence::Confirmed, "one pass alone confirms nothing");
    sc.log_mut().set_internal_check(id, etere_dsp::scan::InternalCheck::VerifiedReal);
    assert_eq!(sc.log().entries().iter().find(|e| e.id == id).unwrap().confidence(), Confidence::Confirmed);
}

/// Round 8, item 3: a wide hump whose extent and peak wander from pass to
/// pass (receiver humps and comb harmonics of the 140-175 MHz scans) is one
/// entry with one class, recognised from pass to pass rather than created
/// and folded every pass.
#[test]
fn wandering_hump_is_one_entry() {
    let humps = [147_950_000.0, 157_185_000.0];
    let max_em = Some(1_536_000.0);
    let mut sc = Scanner::new(cfg(145e6, 160e6, max_em));
    sc.log_mut().record_removals(true);
    let mut rng = Rng(33);
    let tunes = sc.tunes().to_vec();
    let passes = 150;
    for _ in 0..passes {
        // Each pass the hump is measured somewhere else: centre within
        // +-12 kHz, width 35-60 kHz.
        let ems: Vec<Em> = humps
            .iter()
            .map(|&f| Em { f: f + 24_000.0 * (rng.u() - 0.5), snr: 16.0, shape: Shape::Hump(35_000.0 + 25_000.0 * rng.u()), presence: 1.0 })
            .collect();
        for t in &tunes {
            let sp = chunk(&ems, t.centre_hz, &mut rng);
            sc.add_chunk(t.centre_hz, &sp);
        }
        sc.end_pass();
    }
    let nsc = NoiseStructureCriteria::default();
    for &f in &humps {
        let near: Vec<&LogEntry> = sc.log().entries().iter().filter(|e| e.width_hz > 16_000.0 && e.lo_hz <= f + 45_000.0 && e.hi_hz >= f - 45_000.0).collect();
        for e in &near {
            println!("  {:.4}: centre {:.4} w {:.1}k obs {}/{} {:?}", f / 1e6, e.centre_hz / 1e6, e.width_hz / 1e3, e.observations, e.looked, e.class(Some(25_000.0), &nsc));
        }
        assert_eq!(near.len(), 1, "hump {:.4} MHz: {} entries", f / 1e6, near.len());
    }
    let removed = sc.log().removals().len();
    println!("entries removed: {removed} in {passes} passes");
    assert!(removed <= passes as usize / 10, "{removed} entries removed: the hump is created and folded pass after pass");
}

