//! Transmitter skirts of a strong carrier are not emissions.
//!
//! A strong 25 kHz TETRA carrier measured on the board (recording
//! tetra_387.5_20M_l40, 391.0 MHz, +48 dB) has skirts ~35 dB below its peak
//! that stay above the detection threshold for ~100 kHz on each side. Pieces
//! of those skirts must not become detections, and must not widen or move
//! the carrier's detection; a real weaker carrier beside it, separated by a
//! valley, must still be found.
//!
//! Spectra are built per bin from a level profile (dB over the noise,
//! linear interpolation between points) times the noise of an average of
//! K = 16 periodograms, at the two FFT sizes the scan uses at 20 MS/s
//! (32768 points = 610 Hz/bin, the default; 16384 = 1221 Hz/bin) and with
//! the carrier at three sub-bin offsets.

use etere_dsp::scan::{detect, DetectScratch, Detection, ScanConfig};

const FS: f64 = 20_000_000.0;
const K: u32 = 16;
const FLOOR_DB: f64 = -88.0;
const CENTRE: f64 = 388_000_000.0;
/// Carrier centre: 3 MHz above the chunk centre (clear of the DC gap).
const CARRIER: f64 = 391_000_000.0;

/// The measured spectrum around the carrier (5 kHz steps, dB over the noise
/// floor), as offsets from the carrier centre (390.9975 MHz on the board).
const MEASURED: [(f64, f64); 37] = [
    (-67.5, 7.0),
    (-62.5, 8.0),
    (-57.5, 9.0),
    (-52.5, 9.0),
    (-47.5, 10.0),
    (-42.5, 10.0),
    (-37.5, 9.0),
    (-32.5, 9.0),
    (-27.5, 7.0),
    (-22.5, 6.0),
    (-17.5, 5.0),
    (-12.5, 34.0),
    (-7.5, 46.0),
    (-2.5, 48.0),
    (2.5, 48.0),
    (7.5, 46.0),
    (12.5, 32.0),
    (17.5, 12.0),
    (22.5, 13.0),
    (27.5, 14.0),
    (32.5, 12.0),
    (37.5, 9.0),
    (42.5, 10.0),
    (47.5, 10.0),
    (52.5, 9.0),
    (57.5, 8.0),
    (62.5, 8.0),
    (67.5, 6.0),
    (72.5, 6.0),
    (77.5, 5.0),
    (82.5, 5.0),
    (87.5, 8.0),
    (92.5, 10.0),
    (97.5, 9.0),
    (102.5, 9.0),
    (107.5, 4.0),
    (112.5, 3.0),
];

/// Level (dB over the noise) at `off_khz` from the carrier: linear in dB
/// between the points, falling to 0 dB 5 kHz beyond the last ones.
fn profile(points: &[(f64, f64)], off_khz: f64) -> f64 {
    let first = points[0];
    let last = points[points.len() - 1];
    if off_khz <= first.0 {
        return (first.1 * (1.0 - (first.0 - off_khz) / 5.0)).max(0.0);
    }
    if off_khz >= last.0 {
        return (last.1 * (1.0 - (off_khz - last.0) / 5.0)).max(0.0);
    }
    let j = points.windows(2).position(|w| off_khz <= w[1].0).unwrap();
    let ((x0, y0), (x1, y1)) = (points[j], points[j + 1]);
    y0 + (y1 - y0) * (off_khz - x0) / (x1 - x0)
}

/// A flat-topped 25 kHz carrier at `level` dB centred at `at_khz`, with
/// 2.5 kHz roll-off edges (dB over the noise; 0 outside).
fn carrier(level: f64, at_khz: f64, off_khz: f64) -> f64 {
    let d = (off_khz - at_khz).abs();
    if d <= 10.0 {
        level
    } else if d <= 12.5 {
        level * (12.5 - d) / 2.5
    } else {
        0.0
    }
}

struct Rng(u64);
impl Rng {
    fn u(&mut self) -> f64 {
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        ((self.0.wrapping_mul(0x2545_F491_4F6C_DD1D) >> 11) as f64 + 0.5) / (1u64 << 53) as f64
    }
    /// Mean of K unit exponentials (averaged periodogram noise).
    fn noise(&mut self) -> f64 {
        (0..K).map(|_| -self.u().ln()).sum::<f64>() / K as f64
    }
}

/// One chunk: `level(off_khz)` dB over the noise around the carrier, whose
/// centre is shifted by `shift` of a bin.
fn chunk(n: usize, shift: f64, seed: u64, level: &dyn Fn(f64) -> f64) -> Vec<f32> {
    let bin = FS / n as f64;
    let mut rng = Rng(seed);
    (0..n)
        .map(|i| {
            let f = CENTRE + (i as f64 - n as f64 / 2.0) * bin;
            let off_khz = (f - CARRIER - shift * bin) / 1_000.0;
            let snr = if off_khz.abs() < 200.0 { level(off_khz) } else { 0.0 };
            // Measured level over the floor = total power / noise power.
            let p = 10f64.powf(snr.max(0.0) / 10.0) * rng.noise();
            (FLOOR_DB + 10.0 * p.log10()) as f32
        })
        .collect()
}

fn cfg() -> ScanConfig {
    let mut c = ScanConfig::new(380e6, 400e6, FS);
    c.frames_averaged = K;
    c.max_emission_hz = Some(25_000.0);
    c.channel_raster_hz = Some(25_000.0);
    c
}

/// Detections within +-200 kHz of the carrier.
fn run(n: usize, shift: f64, seed: u64, level: &dyn Fn(f64) -> f64) -> Vec<Detection> {
    let sp = chunk(n, shift, seed, level);
    let mut scratch = DetectScratch::default();
    // The raster phase the scanner estimates: channel centres on the carrier.
    scratch.set_raster_phase(Some((CARRIER + shift * FS / n as f64).rem_euclid(25_000.0)));
    let mut out = Vec::new();
    detect(CENTRE, &sp, &cfg(), &mut scratch, &mut out);
    out.retain(|d| (d.centre_hz - CARRIER).abs() < 200_000.0);
    out.sort_by(|a, b| a.centre_hz.total_cmp(&b.centre_hz));
    out
}

const FFTS: [usize; 2] = [32_768, 16_384];
const SHIFTS: [f64; 3] = [0.0, 0.33, 0.5];

fn show(ds: &[Detection]) -> String {
    ds.iter()
        .map(|d| format!("{:.4} MHz {:.1} kHz {:.1} dB", d.centre_hz / 1e6, d.width_hz / 1e3, d.snr_db))
        .collect::<Vec<_>>()
        .join(" | ")
}

fn check_strong(d: &Detection, n: usize, shift: f64) {
    let c = CARRIER + shift * FS / n as f64;
    assert!((d.centre_hz - c).abs() <= 2_000.0, "n={n} shift={shift}: centre {:.4} MHz", d.centre_hz / 1e6);
    assert!((18_000.0..=27_000.0).contains(&d.width_hz), "n={n} shift={shift}: width {:.1} kHz", d.width_hz / 1e3);
    assert!(d.snr_db > 44.0, "n={n} shift={shift}: level {:.1} dB", d.snr_db);
}

#[test]
fn a_skirts_of_a_strong_carrier_are_not_detections() {
    let level = |o: f64| profile(&MEASURED, o);
    for n in FFTS {
        for (k, shift) in SHIFTS.into_iter().enumerate() {
            for seed in 1..=4u64 {
                let ds = run(n, shift, seed * 7 + k as u64, &level);
                println!("a n={n} shift={shift} seed={seed}: {}", show(&ds));
                assert_eq!(ds.len(), 1, "n={n} shift={shift} seed={seed}: {}", show(&ds));
                check_strong(&ds[0], n, shift);
            }
        }
    }
}

#[test]
fn b_weaker_carrier_beyond_a_valley_is_detected() {
    // Upper skirt replaced by +12 dB up to a real carrier 50 kHz away at
    // +28 dB (20 dB weaker): valley 16 dB below the weaker peak.
    let pts: Vec<(f64, f64)> = MEASURED.iter().copied().filter(|p| p.0 <= 12.5).chain([(17.5, 12.0), (32.5, 12.0), (67.5, 12.0), (72.5, 6.0)]).collect();
    let level = |o: f64| profile(&pts, o).max(carrier(28.0, 50.0, o));
    for n in FFTS {
        for (k, shift) in SHIFTS.into_iter().enumerate() {
            for seed in 1..=4u64 {
                let ds = run(n, shift, seed * 11 + k as u64, &level);
                println!("b n={n} shift={shift} seed={seed}: {}", show(&ds));
                assert_eq!(ds.len(), 2, "n={n} shift={shift} seed={seed}: {}", show(&ds));
                check_strong(&ds[0], n, shift);
                let c = CARRIER + 50_000.0 + shift * FS / n as f64;
                assert!((ds[1].centre_hz - c).abs() <= 2_000.0, "n={n} shift={shift}: weak centre {:.4}", ds[1].centre_hz / 1e6);
                assert!((ds[1].snr_db - 28.0).abs() <= 4.0, "n={n} shift={shift}: weak level {:.1}", ds[1].snr_db);
            }
        }
    }
}

#[test]
fn c_weak_carrier_on_the_far_skirt() {
    // A +15 dB carrier 100 kHz away, on the skirt's +8..+10 dB bump. The
    // skirt between it and the strong carrier comes down to +5 dB (77.5 kHz
    // offset): the weak carrier's own peak stands 10 dB over that valley,
    // more than VALLEY_DB (8 dB), so it is an emission of its own and is
    // detected, every time. (The 33 dB difference does not matter: the
    // valley does.)
    let level = |o: f64| profile(&MEASURED, o).max(carrier(15.0, 100.0, o));
    for n in FFTS {
        for (k, shift) in SHIFTS.into_iter().enumerate() {
            for seed in 1..=4u64 {
                let ds = run(n, shift, seed * 13 + k as u64, &level);
                println!("c n={n} shift={shift} seed={seed}: {}", show(&ds));
                assert_eq!(ds.len(), 2, "n={n} shift={shift} seed={seed}: {}", show(&ds));
                check_strong(&ds[0], n, shift);
                let c = CARRIER + 100_000.0 + shift * FS / n as f64;
                assert!((ds[1].centre_hz - c).abs() <= 3_000.0, "n={n} shift={shift}: weak centre {:.4}", ds[1].centre_hz / 1e6);
            }
        }
    }
}

#[test]
fn d_edge_cluster_of_a_carrier_is_not_a_detection() {
    // Live scan, 390.3723 and 390.9973 MHz: a 1.8 kHz "row" at +25 dB 12.2 kHz
    // below the centre of a +41 dB carrier = the carrier's own lower edge,
    // where the spectrum steps from ~+5 dB to the carrier in one 5 kHz step.
    // It has no peak of its own (a step on the carrier's slope): one detection.
    let pts = [
        (-30.0, 4.0),
        (-15.0, 5.0),
        (-13.3, 25.0),
        (-11.5, 25.0),
        (-10.5, 41.0),
        (10.5, 41.0),
        (12.5, 25.0),
        (17.5, 9.0),
        (30.0, 5.0),
        (40.0, 3.0),
    ];
    let level = |o: f64| profile(&pts, o);
    for n in FFTS {
        for (k, shift) in SHIFTS.into_iter().enumerate() {
            for seed in 1..=4u64 {
                let ds = run(n, shift, seed * 17 + k as u64, &level);
                println!("d n={n} shift={shift} seed={seed}: {}", show(&ds));
                assert_eq!(ds.len(), 1, "n={n} shift={shift} seed={seed}: {}", show(&ds));
                let c = CARRIER + shift * FS / n as f64;
                assert!((ds[0].centre_hz - c).abs() <= 2_000.0, "n={n} shift={shift}: centre {:.4} MHz", ds[0].centre_hz / 1e6);
                assert!((18_000.0..=27_000.0).contains(&ds[0].width_hz), "n={n} shift={shift}: width {:.1} kHz", ds[0].width_hz / 1e3);
            }
        }
    }
}
