//! Scan detector on synthetic scenes modelled on the board runs:
//! a broadcast-FM band and a sparse 380-400 MHz band with strong and weak
//! 25 kHz TETRA carriers next to each other, receiver spurs and images.
//! Counts emissions present / found / split / merged and false entries, for
//! the new detector and (as a baseline) the phase-2 detector.

use etere_dsp::scan::{
    Artefact, Confidence, Detection, DwellCriteria, InternalCheck, InternalCheckCriteria, LogEntry, ScanConfig, Scanner, SignalLog,
};

const FS: f64 = 20_000_000.0;
const N: usize = 16_384;
const K: usize = 8;
const FLOOR_DB: f64 = -85.0;

#[derive(Clone, Copy, Debug, PartialEq)]
enum Shape {
    /// RRC alpha 0.35, 18 ksym/s: flat top, steep sides (TETRA).
    Tetra,
    /// Averaged broadcast FM programme: rounded hump, -12 dB at +-100 kHz
    /// (pessimistic skirts).
    Wfm,
    /// Same with steeper skirts: -7.7 dB at +-75 kHz, -24 dB at +-100 kHz.
    WfmSteep,
    /// NFM speech: carrier line on a +-4 kHz hump.
    Nfm,
    /// A narrow line (spur, unmodulated carrier) with Blackman-Harris leakage.
    Line,
}

#[derive(Clone, Copy, Debug)]
struct Emission {
    f: f64,
    /// Peak level, dBFS/bin.
    level: f64,
    shape: Shape,
    /// Passes in which it is on (bit mask); u32::MAX = always.
    passes: u32,
}

impl Emission {
    fn on(f: f64, level: f64, shape: Shape) -> Self {
        Emission { f, level, shape, passes: u32::MAX }
    }

    /// Relative power density at offset `d` Hz.
    fn shape(&self, d: f64) -> f64 {
        let a = d.abs();
        match self.shape {
            Shape::Tetra => {
                let (f1, f2) = (5_850.0, 12_150.0);
                if a <= f1 {
                    1.0
                } else if a <= f2 {
                    let h = 0.5 * (1.0 + (std::f64::consts::PI * (a - f1) / (f2 - f1)).cos());
                    h.max(1e-6)
                } else {
                    1e-6 // ~60 dB adjacent-channel leakage
                }
            }
            Shape::Wfm => (-(a / 72_000.0).powi(3)).exp().max(1e-7),
            Shape::WfmSteep => (-(a / 65_000.0).powi(4)).exp().max(1e-7),
            Shape::Nfm => {
                let hump = 0.05 * (-(a / 3_000.0).powi(2)).exp();
                let line = (-(a / 600.0).powi(2)).exp();
                (hump + line).max(1e-9)
            }
            Shape::Line => (-(a / 1_100.0).powi(2)).exp(),
        }
    }

    fn extent(&self) -> f64 {
        match self.shape {
            Shape::Tetra => 12_500.0,
            Shape::Wfm | Shape::WfmSteep => 100_000.0,
            Shape::Nfm => 6_000.0,
            Shape::Line => 2_000.0,
        }
    }
}

struct Scene {
    emissions: Vec<Emission>,
    /// Receiver lines at fixed absolute frequencies (not real emissions):
    /// rendered like narrow lines, recognised only by re-observation or the
    /// sample-rate flag.
    artefact_lines: Vec<f64>,
    /// Spurs at fixed offsets from the hardware centre (Hz offset, dBFS).
    centre_spurs: Vec<(f64, f64)>,
    /// IQ image rejection, dB (images of everything at 2c - f).
    image_rejection_db: f64,
}

struct Rng(u64);
impl Rng {
    fn u(&mut self) -> f64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        ((self.0 >> 11) as f64 + 0.5) / (1u64 << 53) as f64
    }
    /// Average of K exponentials (mean 1): an averaged periodogram bin.
    fn gamma_k(&mut self) -> f64 {
        (0..K).map(|_| -self.u().ln()).sum::<f64>() / K as f64
    }
}

impl Scene {
    fn chunk(&self, centre: f64, pass: u32, rng: &mut Rng) -> Vec<f32> {
        let bin = FS / N as f64;
        let mut p = vec![0.0f64; N];
        for (i, v) in p.iter_mut().enumerate() {
            let off = (i as f64 - N as f64 / 2.0) * bin;
            // Uneven receiver floor: +-2 dB bow plus 0.7 dB ripple.
            let x = off / (FS / 2.0);
            let fl = FLOOR_DB + 2.0 - 4.0 * x * x + 0.7 * (2.0 * std::f64::consts::PI * off / 1.3e6).sin();
            *v = 10f64.powf(fl / 10.0);
        }
        let add = |p: &mut [f64], f: f64, level: f64, e: &Emission| {
            let lo = (((f - e.extent() - centre) / bin) + N as f64 / 2.0).floor().max(0.0) as usize;
            let hi = ((((f + e.extent() - centre) / bin) + N as f64 / 2.0).ceil() as usize).min(N - 1);
            for (i, v) in p.iter_mut().enumerate().take(hi + 1).skip(lo) {
                let fi = centre + (i as f64 - N as f64 / 2.0) * bin;
                *v += 10f64.powf(level / 10.0) * e.shape(fi - f);
            }
        };
        for e in &self.emissions {
            if e.passes & (1 << pass) == 0 {
                continue;
            }
            add(&mut p, e.f, e.level, e);
            // IQ image at 2c - f.
            add(&mut p, 2.0 * centre - e.f, e.level - self.image_rejection_db, e);
        }
        for &f in &self.artefact_lines {
            let e = Emission::on(f, -70.0, Shape::Line);
            add(&mut p, f, if (f / 10e6).fract().abs() < 1e-9 { -45.0 } else { -70.0 }, &e);
        }
        for &(off, level) in &self.centre_spurs {
            let e = Emission::on(centre + off, level, Shape::Line);
            add(&mut p, centre + off, level, &e);
        }
        // DC spike.
        for d in -2i64..=2 {
            p[(N as i64 / 2 + d) as usize] += 10f64.powf((-55.0 - 6.0 * d.abs() as f64) / 10.0);
        }
        // Blackman-Harris window: |W|^2 at integer bin offsets (ENBW ~2 bins).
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
        // Filter roll-off beyond 80% of the band.
        for (i, v) in p.iter_mut().enumerate() {
            let edge = ((i as f64 - N as f64 / 2.0).abs() / (N as f64 / 2.0) - 0.8).max(0.0);
            *v *= 10f64.powf(-80.0 * edge / 10.0) * rng.gamma_k();
        }
        p.iter().map(|&v| (10.0 * v.log10()) as f32).collect()
    }
}

/// The phase-2 detector, kept here as a baseline: one chunk-wide floor, raw
/// bins above the threshold, runs merged across a 5 kHz gap, width at the
/// threshold.
fn old_detect(centre: f64, spectrum: &[f32], cfg: &ScanConfig, out: &mut Vec<Detection>) {
    let n = spectrum.len();
    let bin = FS / n as f64;
    let u = cfg.usable_hz();
    let half = n as f64 / 2.0;
    let edge = (u / 2.0 / bin).floor();
    let dc = (cfg.dc_hz() / 2.0 / bin).ceil();
    let ranges = [((half - edge) as usize, (half - dc) as usize), ((half + dc) as usize + 1, (half + edge) as usize + 1)];
    let mut vals = Vec::new();
    for &(a, b) in &ranges {
        vals.extend_from_slice(&spectrum[a..b]);
    }
    let floor = etere_dsp::scan::noise_floor(&vals, &mut Vec::new());
    let thr = floor + cfg.threshold_db;
    let gap = (cfg.merge_gap_hz / bin).round().max(1.0) as usize;
    let freq = |i: usize| centre + (i as f64 - half) * bin;
    for &(a, b) in &ranges {
        let mut run: Option<(usize, usize, usize)> = None;
        let flush = |r: (usize, usize, usize), out: &mut Vec<Detection>| {
            let (s, e, p) = r;
            let (lo, hi) = (freq(s) - bin / 2.0, freq(e) + bin / 2.0);
            out.push(Detection {
                centre_hz: (lo + hi) / 2.0,
                lo_hz: lo,
                hi_hz: hi,
                width_hz: hi - lo,
                width_6db_hz: hi - lo,
                peak_hz: freq(p),
                peak_dbfs: spectrum[p],
                snr_db: spectrum[p] - floor,
                floor_dbfs: floor,
                flatness_db: 0.0,
                truncated: false,
                image_suspect: false,
                pedestal: false,
            });
        };
        for i in a..b {
            if spectrum[i] > thr {
                run = Some(match run {
                    Some((s, e, p)) if i - e <= gap => (s, i, if spectrum[i] > spectrum[p] { i } else { p }),
                    Some(r) => {
                        flush(r, out);
                        (i, i, i)
                    }
                    None => (i, i, i),
                });
            }
        }
        if let Some(r) = run {
            flush(r, out);
        }
    }
}

#[derive(Default, Debug)]
struct Counts {
    present: usize,
    found: usize,
    split: usize,
    merged: usize,
    false_entries: usize,
    artefacts_flagged: usize,
    artefacts_unflagged: usize,
    weak_present: usize,
    weak_found: usize,
    entries: usize,
}

/// Scores a log against the scene: an emission is "found" by entries whose
/// peak lies within its extent; "split" if that is more than one entry;
/// "merged" counts entries whose extent covers the centres of 2+ emissions;
/// "false" are entries matching no emission, no spur and no image and not
/// flagged. `detectable` = emissions with peak SNR >= threshold + 3 dB.
fn score(scene: &Scene, log: &SignalLog, thr_db: f64, range: (f64, f64), passes: u32) -> Counts {
    score_where(scene, log, thr_db, range, passes, |_| true)
}

fn score_where(scene: &Scene, log: &SignalLog, thr_db: f64, range: (f64, f64), passes: u32, keep: impl Fn(&LogEntry) -> bool) -> Counts {
    let mut c = Counts::default();
    let entries: Vec<&LogEntry> = log.entries().iter().filter(|e| keep(e)).collect();
    let always: Vec<&Emission> = scene.emissions.iter().filter(|e| e.f >= range.0 && e.f <= range.1).collect();
    for e in &always {
        let snr = e.level - FLOOR_DB;
        let half = e.extent();
        let m = entries.iter().filter(|x| (x.peak_hz - e.f).abs() <= half && x.artefact().is_none()).count();
        let _ = passes;
        if snr >= thr_db + 3.0 {
            c.present += 1;
            if m >= 1 {
                c.found += 1;
            }
            if m > 1 {
                c.split += 1;
            }
        } else {
            c.weak_present += 1;
            if m >= 1 {
                c.weak_found += 1;
            }
        }
    }
    for &x in &entries {
        let covers = always.iter().filter(|e| x.lo_hz <= e.f && e.f <= x.hi_hz).count();
        if covers >= 2 {
            c.merged += 1;
        }
        let real = always.iter().any(|e| (x.peak_hz - e.f).abs() <= e.extent());
        if real {
            continue;
        }
        if x.artefact().is_some() {
            c.artefacts_flagged += 1;
        } else {
            // Not a real emission: an unflagged artefact (spur / image) or a false entry.
            let known_artefact = scene.artefact_lines.iter().any(|&f| (x.peak_hz - f).abs() < 10_000.0) || x.sweeps_single > 0;
            if known_artefact {
                c.artefacts_unflagged += 1;
            } else {
                c.false_entries += 1;
            }
        }
    }
    c
}

fn run(scene: &Scene, cfg: ScanConfig, passes: u32, seed: u64, use_old: bool) -> Scanner {
    let mut sc = Scanner::new(cfg);
    let mut rng = Rng(seed);
    let tunes = sc.tunes().to_vec();
    let mut chunk_no = 0u64;
    for pass in 0..passes {
        for t in &tunes {
            let sp = scene.chunk(t.centre_hz, pass, &mut rng);
            if use_old {
                let mut d = Vec::new();
                old_detect(t.centre_hz, &sp, &cfg, &mut d);
                let sweep = Some(t.sweep);
                chunk_no += 1;
                for x in d.iter().filter(|x| x.hi_hz >= cfg.start_hz && x.lo_hz <= cfg.stop_hz) {
                    sc.log_mut().add_seen(x, pass, sweep, chunk_no, f32::NAN);
                }
            } else {
                sc.add_chunk(t.centre_hz, &sp);
            }
        }
        if use_old {
            // Same pass bookkeeping (cross-sweep counts) for a fair comparison.
            let tunes2 = tunes.clone();
            let (u, dc) = (cfg.usable_hz() / 2.0 - 2_000.0, cfg.dc_hz() / 2.0 + 2_000.0);
            sc.log_mut().end_pass(pass, |f, s| tunes2.iter().any(|t| t.sweep == s && ((f - t.centre_hz).abs() <= u && (f - t.centre_hz).abs() >= dc)));
        }
        sc.end_pass();
    }
    sc
}

fn print(name: &str, c: &Counts, total: usize) {
    println!(
        "{name}: present {} found {} split {} merged {} false {} | artefacts flagged {} unflagged {} | weak (< thr+3 dB) found {}/{} | entries {}",
        c.present, c.found, c.split, c.merged, c.false_entries, c.artefacts_flagged, c.artefacts_unflagged, c.weak_found, c.weak_present, total
    );
}

fn fm_band(seed: u64, shape: Shape) -> Scene {
    let mut rng = Rng(seed);
    let mut emissions = Vec::new();
    let mut f = 87.6e6;
    while f < 107.95e6 {
        // Stations on the 100 kHz raster, 200-500 kHz apart, levels such that
        // most are strong, some are weak.
        let level = -80.0 + 45.0 * rng.u();
        emissions.push(Emission::on(f, level, shape));
        let step = [200_000.0, 200_000.0, 300_000.0, 400_000.0, 500_000.0][(rng.u() * 5.0) as usize % 5];
        f += step;
    }
    Scene { emissions, artefact_lines: vec![], centre_spurs: vec![(3_456_700.0, -72.0)], image_rejection_db: 40.0 }
}

fn sparse_band() -> Scene {
    let mut e = vec![
        // The board's list, as TETRA carriers on the 25 kHz raster.
        Emission::on(390_997_500.0, -39.0, Shape::Tetra), // strong
        Emission::on(391_022_500.0, -62.0, Shape::Tetra), // weak, adjacent to the strong one
        Emission::on(390_372_500.0, -50.0, Shape::Tetra), // two adjacent equal carriers (the 43.9 kHz entry)
        Emission::on(390_397_500.0, -51.0, Shape::Tetra),
        Emission::on(390_172_500.0, -60.5, Shape::Tetra),
        Emission::on(390_272_500.0, -70.5, Shape::Tetra), // weak (14.5 dB)
        Emission::on(385_772_500.0, -72.0, Shape::Tetra), // weak (13 dB)
        Emission::on(395_012_500.0, -73.0, Shape::Tetra), // weak (12 dB)
        Emission::on(399_622_500.0, -72.5, Shape::Tetra),
        Emission { f: 381_162_500.0, level: -66.0, shape: Shape::Nfm, passes: 0b101 }, // intermittent NFM
        // Real narrow lines: an always-on beacon, and a strong carrier that is
        // on in only one pass of three (an ATC-like channel; must survive).
        Emission::on(386_500_000.0, -68.0, Shape::Line),
        Emission { f: 388_250_000.0, level: -56.0, shape: Shape::Line, passes: 0b010 },
    ];
    let _ = &mut e;
    Scene {
        emissions: e,
        // Board-like receiver lines: multiples of fs/2 (20 MS/s), lines on
        // 0.5 MHz multiples and the persistent internal family off round values.
        artefact_lines: vec![380e6, 390e6, 400e6, 395_005_000.0, 397_500_000.0, 384_168_900.0, 393_393_600.0],
        centre_spurs: vec![(1_234_500.0, -70.0), (-4_321_000.0, -72.0)],
        image_rejection_db: 35.0,
    }
}

fn spur_freqs() -> [f64; 3] {
    [380e6, 390e6, 400e6]
}

/// The application's re-observation of a persistent narrow line: internal
/// lines move or vanish with another sample rate, real ones stay.
fn reobserve(sc: &mut Scanner, scene: &Scene) -> (usize, usize) {
    let ids = sc.log().internal_check_candidates(&InternalCheckCriteria::default());
    let (mut internal, mut real) = (0, 0);
    for id in ids {
        let f = sc.log().get(id).unwrap().peak_hz;
        let is_internal = scene.artefact_lines.iter().any(|&a| (a - f).abs() < 10_000.0);
        let outcome = if is_internal { InternalCheck::Internal } else { InternalCheck::VerifiedReal };
        if is_internal {
            internal += 1;
        } else {
            real += 1;
        }
        sc.log_mut().set_internal_check(id, outcome);
    }
    (internal, real)
}

#[test]
fn sparse_band_one_entry_per_emission() {
    let scene = sparse_band();
    let mut cfg = ScanConfig::new(380e6, 400e6, FS);
    cfg.frames_averaged = K as u32;
    let passes = 3;
    for (label, old) in [("phase-2 detector", true), ("new detector", false)] {
        let mut sc = run(&scene, cfg, passes, 7, old);
        let (internal, verified) = reobserve(&mut sc, &scene);
        println!("  re-observation proposed {} entries: {internal} internal, {verified} verified real", internal + verified);
        let real = Scene {
            emissions: scene.emissions.clone(),
            artefact_lines: scene.artefact_lines.clone(),
            centre_spurs: vec![],
            image_rejection_db: 0.0,
        };
        let c = score(&real, sc.log(), cfg.threshold_db as f64, (380e6, 400e6), passes);
        print(&format!("380-400 MHz, {label}, all entries"), &c, sc.log().entries().len());
        let cc = score_where(&real, sc.log(), cfg.threshold_db as f64, (380e6, 400e6), passes, |e| e.confidence() == Confidence::Confirmed);
        print(&format!("380-400 MHz, {label}, confirmed only"), &cc, sc.log().entries().iter().filter(|e| e.confidence() == Confidence::Confirmed).count());
        if !old {
            for e in sc.log().entries() {
                println!(
                    "  {:>13.6} MHz  width {:>5.1} kHz (6 dB {:>5.1})  snr {:>5.1}  passes {}/{}  obs {}/{}  {:?}  {:?}",
                    e.centre_hz / 1e6,
                    e.width_hz / 1e3,
                    e.width_6db_hz / 1e3,
                    e.snr_db,
                    e.hits,
                    passes,
                    e.observations,
                    e.looked,
                    e.confidence(),
                    e.artefact()
                );
            }
            let spurs_flagged = spur_freqs()
                .iter()
                .filter(|&&f| sc.log().entries().iter().any(|e| (e.peak_hz - f).abs() < 3_000.0 && matches!(e.artefact(), Some(Artefact::SampleRateMultiple { .. }))))
                .count();
            let spurs_seen = spur_freqs().iter().filter(|&&f| sc.log().entries().iter().any(|e| (e.peak_hz - f).abs() < 3_000.0)).count();
            println!("  reference spurs: {spurs_seen} listed, {spurs_flagged} flagged");
            assert_eq!(c.split, 0);
            assert_eq!(c.merged, 0);
            assert_eq!(c.false_entries, 0);
            // Every confirmed entry that is not a real emission is flagged.
            assert_eq!(cc.artefacts_unflagged, 0, "{cc:?}");
            assert_eq!(cc.false_entries, 0, "{cc:?}");
            // The intermittent strong carrier (on in 1 pass of 3) and the
            // beacon survive. Cross-tuning rule (round 4): the beacon is
            // corroborated in every pass and confirmed; the one-pass carrier,
            // corroborated once by the other tuning, stays listed as
            // unconfirmed (a single event is never "confirmed"), not an artefact.
            for (f, confirmed) in [(388_250_000.0, false), (386_500_000.0, true)] {
                let e = sc.log().entries().iter().find(|e| (e.peak_hz - f).abs() < 2_000.0).expect("real narrow signal lost");
                assert_eq!(e.confidence() == Confidence::Confirmed, confirmed, "{e:?}");
                assert!(e.artefact().is_none(), "{e:?}");
                assert!(e.corroborated >= 1 && e.contradicted == 0, "{e:?}");
            }
            assert!(c.found >= c.present - 1, "{c:?}");
            assert_eq!(spurs_flagged, spurs_seen);
            // TETRA widths are peak-relative (~22.9 kHz at -15 dB for any level).
            for e in sc.log().entries().iter().filter(|e| e.artefact().is_none() && e.snr_db > 25.0 && e.width_6db_hz > 10_000.0) {
                assert!((19_000.0..=26_000.0).contains(&e.width_hz), "{e:?}");
            }
            // Dwell selection includes the strong carriers and the adjacent pair.
            let ids = sc.log().dwell_candidates(sc.passes_completed(), &DwellCriteria::default());
            let picked: Vec<f64> = ids.iter().map(|&i| sc.log().get(i).unwrap().peak_hz).collect();
            println!("  dwell candidates: {:?}", picked.iter().map(|f| format!("{:.4}", f / 1e6)).collect::<Vec<_>>());
            for f in [390_997_500.0, 390_372_500.0, 390_397_500.0, 390_172_500.0] {
                assert!(picked.iter().any(|p| (p - f).abs() < 12_500.0), "{f} not selected for a dwell");
            }
            assert!(!picked.iter().any(|p| (p - 381_162_500.0).abs() < 10_000.0), "intermittent NFM selected");
        }
    }
}

#[test]
fn fm_band_one_entry_per_station() {
    for shape in [Shape::WfmSteep, Shape::Wfm] {
        let mut totals = [Counts::default(), Counts::default(), Counts::default()];
        for seed in 1..=3 {
            let scene = fm_band(seed, shape);
            let mut cfg = ScanConfig::new(87.5e6, 108e6, FS);
            cfg.frames_averaged = K as u32;
            let passes = 2;
            for (j, old, confirmed) in [(0, true, false), (1, false, false), (2, false, true)] {
                let sc = run(&scene, cfg, passes, seed + 100, old);
                let c = score_where(&scene, sc.log(), cfg.threshold_db as f64, (87.5e6, 108e6), passes, |e| {
                    !confirmed || e.confidence() == Confidence::Confirmed
                });
                let t = &mut totals[j];
                t.present += c.present;
                t.found += c.found;
                t.split += c.split;
                t.merged += c.merged;
                t.false_entries += c.false_entries;
                t.artefacts_flagged += c.artefacts_flagged;
                t.artefacts_unflagged += c.artefacts_unflagged;
                t.weak_present += c.weak_present;
                t.weak_found += c.weak_found;
                t.entries += sc.log().entries().iter().filter(|e| !confirmed || e.confidence() == Confidence::Confirmed).count();
            }
        }
        print(&format!("FM band {shape:?}, 3 scenes x 2 passes, phase-2 detector"), &totals[0], totals[0].entries);
        print(&format!("FM band {shape:?}, 3 scenes x 2 passes, new detector, all"), &totals[1], totals[1].entries);
        print(&format!("FM band {shape:?}, 3 scenes x 2 passes, new detector, confirmed"), &totals[2], totals[2].entries);
        let c = &totals[1];
        assert!(c.split <= 1, "{c:?}");
        assert_eq!(c.false_entries, 0, "{c:?}");
        assert_eq!(c.artefacts_unflagged, 0, "{c:?}");
        if shape == Shape::WfmSteep {
            assert!(c.found as f64 >= 0.95 * c.present as f64, "{c:?}");
            assert!(c.merged <= 2, "{c:?}");
        }
    }
}

/// Item 5 finding: a scan at too low a gain. Stuck quantizer (noise 0.1 LSB,
/// DC 3 LSB), one strong signal (20 LSB) and one weak one (0.4 LSB).
#[test]
fn low_gain_scan_finding() {
    use etere_dsp::spectrum::{Spectrum, Window};
    let n = 4096 * 8;
    let mut x = 0x1234_5678u64;
    let mut u = || {
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        ((x >> 11) as f64 + 0.5) / (1u64 << 53) as f64
    };
    let mut iq = Vec::with_capacity(2 * n);
    for i in 0..n {
        let (r, t) = ((-2.0 * u().ln()).sqrt(), 2.0 * std::f64::consts::PI * u());
        let w1 = 2.0 * std::f64::consts::PI * 0.1 * i as f64;
        let w2 = 2.0 * std::f64::consts::PI * -0.2 * i as f64;
        let re = 3.0 + 0.1 * r * t.cos() + 20.0 * w1.cos() + 0.4 * w2.cos();
        let im = -3.8 + 0.1 * r * t.sin() + 20.0 * w1.sin() + 0.4 * w2.sin();
        iq.push(re.round() as i8);
        iq.push(im.round() as i8);
    }
    let mut sp = Spectrum::new(4096, Window::BlackmanHarris);
    let mut frame = Vec::new();
    let mut avg = vec![0.0f64; 4096];
    for f in 0..8 {
        sp.compute(&iq[2 * f * 4096..2 * (f + 1) * 4096], &mut frame);
        for (a, &d) in avg.iter_mut().zip(&frame) {
            *a += 10f64.powf(d as f64 / 10.0) / 8.0;
        }
    }
    let db: Vec<f32> = avg.iter().map(|&p| (10.0 * p.log10()) as f32).collect();
    let mut sorted = db.clone();
    sorted.sort_by(|a, b| a.total_cmp(b));
    let sigma = sp.noise_sigma_lsb(sorted[2048], 8);
    let mut cfg = ScanConfig::new(100e6, 101e6, 4096.0 * 1_000.0);
    cfg.usable_fraction = 0.9;
    let mut out = Vec::new();
    let mut scratch = Default::default();
    etere_dsp::scan::detect(100.5e6, &db, &cfg, &mut scratch, &mut out);
    let weak_bin = (-0.2f64 * 4096.0).round() as i64 + 2048;
    let weak_found = out.iter().any(|d| ((d.peak_hz - 100.5e6) / 1_000.0 - (weak_bin - 2048) as f64).abs() < 3.0);
    println!(
        "low-gain scan: noise {sigma:.3} LSB (stuck quantizer), {} detections (1 real strong, 1 real weak, the rest quantization products); weak signal found: {weak_found}",
        out.len()
    );
    for d in &out {
        println!("  {:+8.1} kHz  snr {:5.1}  width {:5.1} kHz", (d.peak_hz - 100.5e6) / 1e3, d.snr_db, d.width_hz / 1e3);
    }
    assert!(sigma < 0.5, "the application can detect this case from the floor: {sigma}");
}


/// A long scan must not slow down: with ~300 entries after ~700 passes, the
/// log's work for one pass (merging that pass's detections, closing it) stays
/// well under the 20 ms budget (board: the late passes of a long airband scan
/// dropped blocks; the replay shows no growth, this guards it).
#[test]
fn log_pass_cost_stays_flat_after_700_passes() {
    use etere_dsp::scan::SignalLog;
    let mut log = SignalLog::new(5_000.0);
    log.set_max_emission(Some(25_000.0));
    log.set_channel_raster(Some(25_000.0 / 3.0));
    let det = |f: f64, w: f64, snr: f32| Detection {
        centre_hz: f,
        lo_hz: f - w / 2.0,
        hi_hz: f + w / 2.0,
        width_hz: w,
        width_6db_hz: w * 0.8,
        peak_hz: f,
        peak_dbfs: snr - 90.0,
        snr_db: snr,
        floor_dbfs: -90.0,
        flatness_db: -3.0,
        truncated: false,
        image_suspect: false,
        pedestal: false,
    };
    let freq = |i: usize| 118e6 + i as f64 * 61_000.0;
    let mut chunk = 0u64;
    let mut run_pass = |log: &mut SignalLog, pass: u32| {
        for i in 0..300usize {
            // Persistent lines, intermittent channels and a comb-like set.
            if i.is_multiple_of(3) || (i + pass as usize).is_multiple_of(7) {
                let w = if i % 30 == 0 { 45_000.0 } else { 6_000.0 };
                log.add_seen(&det(freq(i) + (pass % 5) as f64 * 300.0, w, 20.0), pass, Some((i % 2) as u8), chunk, 54.0);
            }
            chunk += 1;
        }
        log.note_looked(Some(0), |_| true);
        log.end_pass(pass, |_, _| true);
    };
    for pass in 0..700 {
        run_pass(&mut log, pass);
    }
    assert!(log.entries().len() >= 250, "{} entries", log.entries().len());
    let t = std::time::Instant::now();
    run_pass(&mut log, 700);
    let ms = t.elapsed().as_secs_f64() * 1e3;
    println!("pass 700: {ms:.2} ms with {} entries", log.entries().len());
    assert!(ms < 20.0, "{ms:.1} ms");
}

/// Round 4 confirmation rule (cross-tuning), on the log alone: an ATC
/// transmission seen over a few passes and corroborated by the other tuning
/// is confirmed; one strong single sighting is not; a peak the other tuning
/// keeps contradicting is tied to the tuning (an artefact), never confirmed.
#[test]
fn cross_tuning_confirmation_rule() {
    use etere_dsp::scan::SignalLog;
    let det = |f: f64, snr: f32| Detection {
        centre_hz: f,
        lo_hz: f - 3_000.0,
        hi_hz: f + 3_000.0,
        width_hz: 6_000.0,
        width_6db_hz: 4_000.0,
        peak_hz: f,
        peak_dbfs: snr - 90.0,
        snr_db: snr,
        floor_dbfs: -90.0,
        flatness_db: -3.0,
        truncated: false,
        image_suspect: false,
        pedestal: false,
    };
    let mut log = SignalLog::new(5_000.0);
    log.set_max_emission(Some(25_000.0));
    log.set_channel_raster(Some(25_000.0 / 3.0));
    log.set_cross_tuning(true);
    let mut chunk = 0;
    for pass in 0..20u32 {
        log.note_looked(Some(0), |_| true);
        log.note_looked(Some(1), |_| true);
        // A 5-pass transmission: one sighting per sweep, corroborated (one
        // contradiction where it keyed up mid-pass).
        if (3..8).contains(&pass) {
            let a = log.add_seen(&det(124.730e6, 20.0), pass, Some(0), chunk, 54.0);
            log.add_seen(&det(124.730e6, 19.0), pass, Some(1), chunk + 1, 54.0);
            log.note_cross_look(a, Some(pass != 3));
        }
        // One strong sighting.
        if pass == 10 {
            let b = log.add_seen(&det(126.300e6, 30.0), pass, Some(0), chunk + 2, 54.0);
            log.note_cross_look(b, Some(true));
        }
        // Hump texture: seen by one tuning, the other shows only the hump.
        if pass % 3 == 0 {
            let c = log.add_seen(&det(127.300e6, 18.0), pass, Some(0), chunk + 3, 54.0);
            log.note_cross_look(c, Some(false));
        }
        // A strong burst (board: DMR 460.5375 MHz, +45.6 dB, 3 looks of
        // 19): on in one tuning's look, over by the other's.
        if pass % 6 == 1 {
            let d = log.add_seen(&det(128.500e6, 45.0), pass, Some(1), chunk + 4, 54.0);
            log.note_cross_look(d, Some(false));
            // Never corroborated: not proposed for the re-observation.
            let ic = etere_dsp::scan::IntermittentCheckCriteria::default();
            assert!(!log.intermittent_check_candidates(pass, &ic).contains(&d));
        }
        chunk += 5;
        log.end_pass(pass, |_, _| true);
    }
    let at = |f: f64| log.entries().iter().find(|e| (e.peak_hz - f).abs() < 1_000.0).unwrap();
    // Not called a receiver artefact on same-pass looks; not confirmed either.
    let d = at(128.500e6);
    assert_eq!((d.corroborated, d.contradicted), (0, 4));
    assert!(d.strong_burst() && d.artefact().is_none(), "{d:?}");
    assert_ne!(d.confidence(), Confidence::Confirmed);
    let a = at(124.730e6);
    assert_eq!((a.corroborated, a.contradicted), (4, 1));
    assert_eq!(a.confidence(), Confidence::Confirmed, "{a:?}");
    assert!(a.artefact().is_none());
    let b = at(126.300e6);
    assert_eq!(b.confidence(), Confidence::Unconfirmed, "{b:?}");
    assert!(b.artefact().is_none());
    let c = at(127.300e6);
    assert_eq!(c.contradicted, 7);
    assert_ne!(c.confidence(), Confidence::Confirmed);
    assert_eq!(c.artefact(), Some(Artefact::CentreRelative), "{c:?}");
}

/// Board, 455-470 MHz (2026-12-08): one TETRA carrier listed twice, both
/// rows "confermato (verificato) TETRA". The peak of its flat top wanders
/// over 10 kHz; a sighting whose -6 dB centre and peak are both off opens a
/// second entry, a snapshot identifies it within the same pass, and two
/// entries each proven by a measurement of its own were never folded. Two
/// flat-topped extents that mostly coincide are one emission.
#[test]
fn one_flat_topped_carrier_identified_twice_is_one_row() {
    use etere_dsp::scan::{Identification, SignalLog};
    use etere_dsp::SignalKind;
    let f0 = 460.775e6;
    // -6 dB centre `c`, peak `p`, extent always the whole 22 kHz carrier.
    let det = |c: f64, p: f64, w6: f64| Detection {
        centre_hz: c,
        lo_hz: f0 - 11_000.0,
        hi_hz: f0 + 11_000.0,
        width_hz: 22_000.0,
        width_6db_hz: w6,
        peak_hz: p,
        peak_dbfs: -72.0,
        snr_db: 18.0,
        floor_dbfs: -90.0,
        flatness_db: -1.0,
        truncated: false,
        image_suspect: false,
        pedestal: false,
    };
    let tetra = Identification { kind: SignalKind::Tetra, confidence: 0.9, measured: true };
    let mut log = SignalLog::new(5_000.0);
    log.set_max_emission(Some(25_000.0));
    log.set_channel_raster(Some(12_500.0));
    let mut chunk = 0u64;
    let near = |log: &SignalLog| log.entries().iter().filter(|e| (e.centre_hz - f0).abs() < 15_000.0).count();
    for pass in 0..3 {
        for sweep in 0..2u8 {
            log.add_seen(&det(f0, f0 + 2_000.0, 18_000.0), pass, Some(sweep), chunk, 54.0);
            chunk += 1;
        }
        log.note_looked(Some(0), |_| true);
        log.end_pass(pass, |_, _| true);
    }
    assert_eq!(near(&log), 1);
    let first = log.entries().iter().find(|e| (e.centre_hz - f0).abs() < 15_000.0).unwrap().id;
    assert!(log.set_identification(first, tetra));
    // A faded sighting: half the top, centre and peak 6 kHz low.
    let a = log.add_seen(&det(f0, f0 + 2_000.0, 18_000.0), 3, Some(0), chunk, 54.0);
    let b = log.add_seen(&det(f0 - 6_000.0, f0 - 6_500.0, 8_000.0), 3, Some(1), chunk + 1, 54.0);
    chunk += 2;
    assert_eq!(a, first);
    if b != first {
        // The scene as on the board: the second entry gets its own snapshot
        // verdict before the pass closes.
        assert!(log.set_identification(b, tetra));
    }
    log.note_looked(Some(0), |_| true);
    log.end_pass(3, |_, _| true);
    assert_eq!(near(&log), 1, "one carrier, one row");
    // Later sightings with the peak anywhere on the top stay on that row.
    for pass in 4..12u32 {
        for sweep in 0..2u8 {
            let p = f0 + ((pass * 2 + sweep as u32) % 5) as f64 * 2_400.0 - 4_800.0;
            let id = log.add_seen(&det(f0 + (p - f0) * 0.3, p, 16_000.0), pass, Some(sweep), chunk, 54.0);
            if log.get(id).is_some_and(|e| e.identification.is_none()) {
                assert!(log.set_identification(id, tetra));
            }
            chunk += 1;
        }
        log.note_looked(Some(0), |_| true);
        log.end_pass(pass, |_, _| true);
        assert_eq!(near(&log), 1, "pass {pass}");
    }
    let e = log.entries().iter().find(|e| (e.centre_hz - f0).abs() < 15_000.0).unwrap();
    assert!(e.observations >= 22, "{} sightings on the one row", e.observations);

    // Two identified carriers on neighbouring 25 kHz channels stay two rows.
    let mut log = SignalLog::new(5_000.0);
    log.set_max_emission(Some(25_000.0));
    log.set_channel_raster(Some(12_500.0));
    let shifted = |d: Detection, by: f64| Detection { centre_hz: d.centre_hz + by, lo_hz: d.lo_hz + by, hi_hz: d.hi_hz + by, peak_hz: d.peak_hz + by, ..d };
    let mut chunk = 0u64;
    for pass in 0..6u32 {
        for (k, by) in [0.0, 25_000.0].into_iter().enumerate() {
            let p = f0 + (pass % 3) as f64 * 4_000.0 - 4_000.0;
            let id = log.add_seen(&shifted(det(f0, p, 18_000.0), by), pass, Some(k as u8), chunk, 54.0);
            if pass == 1 {
                assert!(log.set_identification(id, tetra));
            }
            chunk += 1;
        }
        log.note_looked(Some(0), |_| true);
        log.end_pass(pass, |_, _| true);
    }
    assert_eq!(log.entries().iter().filter(|e| (e.centre_hz - f0).abs() < 40_000.0).count(), 2);
}

/// Board, airband (2026-12-08): a 3.1 kHz row at 126.299 MHz, verified real,
/// was listed as "radio FM": the snapshot had read the copy of a broadcast
/// station lying over it as a 130 kHz hump. Broadcast content is not
/// attributed to an entry narrower than a broadcast emission.
#[test]
fn broadcast_content_is_not_given_to_a_narrow_row() {
    use etere_dsp::ident::{Ident, Snap};
    use etere_dsp::scan::SignalLog;
    use etere_dsp::SignalKind;
    let det = |f: f64, w: f64| Detection {
        centre_hz: f,
        lo_hz: f - w / 2.0,
        hi_hz: f + w / 2.0,
        width_hz: w,
        width_6db_hz: w * 0.8,
        peak_hz: f,
        peak_dbfs: -60.0,
        snr_db: 30.0,
        floor_dbfs: -90.0,
        flatness_db: -3.0,
        truncated: false,
        image_suspect: false,
        pedestal: false,
    };
    let mut log = SignalLog::new(5_000.0);
    log.set_max_emission(Some(25_000.0));
    let narrow = log.add_seen(&det(126.299e6, 3_100.0), 0, Some(0), 0, 44.0);
    let mut log_fm = SignalLog::new(5_000.0);
    let station = log_fm.add_seen(&det(103.7e6, 140_000.0), 0, Some(0), 0, 44.0);
    let fm = Snap { ident: Ident::BroadcastFm, confidence: 95, extra: 0 };
    for _ in 0..3 {
        assert!(log.add_snapshot(narrow, 126.299e6, fm));
        assert!(log_fm.add_snapshot(station, 103.7e6, fm));
    }
    assert!(log.get(narrow).unwrap().identification.is_none(), "{:?}", log.get(narrow).unwrap().identification);
    assert_eq!(log_fm.get(station).unwrap().identification.map(|i| i.kind), Some(SignalKind::Wfm));
    // Its own content is still read.
    let am = Snap { ident: Ident::VoiceAm, confidence: 95, extra: 0 };
    assert!(log.add_snapshot(narrow, 126.299e6, am));
    assert_eq!(log.get(narrow).unwrap().identification.map(|i| i.kind), Some(SignalKind::Am));
}

/// A weak entry one sample rate away from a much stronger emission is
/// marked as that emission's copy (`copy_of_hz`); one not 10 dB under its
/// would-be source, or with nothing there, is not.
#[test]
fn copies_one_sample_rate_away_are_marked() {
    use etere_dsp::scan::SignalLog;
    let rate = 20e6;
    let det = |f: f64, snr: f32| Detection {
        centre_hz: f,
        lo_hz: f - 4_000.0,
        hi_hz: f + 4_000.0,
        width_hz: 8_000.0,
        width_6db_hz: 6_000.0,
        peak_hz: f,
        peak_dbfs: snr - 90.0,
        snr_db: snr,
        floor_dbfs: -90.0,
        flatness_db: -3.0,
        truncated: false,
        image_suspect: false,
        pedestal: false,
    };
    let mut log = SignalLog::new(5_000.0);
    let station = 462_537_500.0;
    // Copy 20 MHz below, 30 dB under; a near-equal row 20 MHz above
    // (only 5 dB under); an isolated weak row.
    for (f, snr) in [(station, 45.0), (station - rate + 600.0, 15.0), (station + rate, 40.0), (455_100_000.0, 15.0)] {
        log.add_seen(&det(f, snr), 0, Some(0), 0, 54.0);
    }
    log.note_looked(Some(0), |_| true);
    log.end_pass(0, |_, _| true);
    log.mark_copies(rate);
    let of = |f: f64| log.entries().iter().find(|e| (e.centre_hz - f).abs() < 5_000.0).unwrap().copy_of_hz;
    assert_eq!(of(station - rate + 600.0), Some(station));
    assert_eq!(of(station + rate), None, "only 5 dB under: not a copy");
    assert_eq!(of(455_100_000.0), None);
    assert_eq!(of(station), None);
}
