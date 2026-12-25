use etere_dsp::scan::{
    noise_floor, plan, Composite, DwellCriteria, Identification, ScanConfig, Scanner, SignalKind, Trace, MAX_BINS,
};

const N: usize = 16_384;
const FS: f64 = 8_000_000.0;
const FLOOR: f32 = -100.0;

/// A synthetic signal in the composite (shape in the averaged spectrum).
#[derive(Clone, Copy)]
struct Sig {
    freq: f64,
    width: f64,
    level: f32,
    /// true: flat top with steep edges (digital); false: peaked (triangle in dB).
    flat: bool,
}

struct Rng(u64);
impl Rng {
    fn f(&mut self) -> f32 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        ((self.0 >> 40) as f32 / (1u64 << 24) as f32) - 0.5
    }
}

/// Spectrum of one chunk as `Spectrum::compute` would give it after averaging:
/// floor +- ~1 dB, a DC spike, filter roll-off beyond 80% of the band.
fn chunk(centre: f64, sigs: &[Sig], rng: &mut Rng) -> Vec<f32> {
    let bin = FS / N as f64;
    (0..N)
        .map(|i| {
            let off = (i as f64 - N as f64 / 2.0) * bin;
            let f = centre + off;
            let mut p = 10f64.powf((FLOOR + 2.0 * rng.f()) as f64 / 10.0);
            for s in sigs {
                let d = (f - s.freq).abs();
                let half = s.width / 2.0;
                let lvl = if s.flat {
                    if d <= half { s.level as f64 } else { s.level as f64 - 60.0 * (d - half) / 2_000.0 }
                } else if d <= half {
                    s.level as f64 - 30.0 * d / half
                } else {
                    -300.0
                };
                p += 10f64.powf(lvl / 10.0);
            }
            if i.abs_diff(N / 2) <= 2 {
                p += 10f64.powf(-60.0 / 10.0); // DC spike
            }
            // Baseband filter roll-off at the band edges.
            let edge = off.abs() / (FS / 2.0);
            let roll = if edge > 0.8 { -80.0 * (edge - 0.8) } else { 0.0 };
            (10.0 * p.log10() + roll) as f32
        })
        .collect()
}

fn cfg(start: f64, stop: f64) -> ScanConfig {
    let mut c = ScanConfig::new(start, stop, FS);
    c.bin_hz = 1_000.0;
    c
}

fn run_pass(sc: &mut Scanner, sigs: &[Sig], rng: &mut Rng) {
    let tunes = sc.tunes().to_vec();
    for t in tunes {
        let sp = chunk(t.centre_hz, sigs, rng);
        sc.add_chunk(t.centre_hz, &sp);
    }
    sc.end_pass();
}

#[test]
fn plan_covers_range_and_dc_gaps() {
    let c = cfg(100e6, 150e6);
    let tunes = plan(&c);
    let u = c.usable_hz();
    // Correction round: the staggered sweep has one extra tuning so that every
    // frequency is seen by both sweeps (cross-sweep artefact test).
    assert_eq!(tunes.iter().filter(|t| t.sweep == 0).count() + 1, tunes.iter().filter(|t| t.sweep == 1).count());
    let covered = |f: f64, sweep: u8| {
        tunes.iter().filter(|t| t.sweep == sweep).any(|t| {
            let d = (f - t.centre_hz).abs();
            d <= u / 2.0 && d >= c.dc_exclude_hz / 2.0
        })
    };
    let mut f = c.start_hz;
    while f <= c.stop_hz {
        assert!(covered(f, 0) || covered(f, 1), "{f} not covered");
        // Both sweeps, except within a DC gap.
        let in_gap = tunes.iter().any(|t| (f - t.centre_hz).abs() < c.dc_exclude_hz / 2.0);
        assert!(in_gap || (covered(f, 0) && covered(f, 1)), "{f} seen by one sweep only");
        f += 5_000.0;
    }
    for t in tunes.iter().filter(|t| t.sweep == 0) {
        assert!(covered(t.centre_hz, 1), "DC gap at {} not covered by the staggered sweep", t.centre_hz);
    }
    println!("50 MHz at 8 MS/s: {} tunings per pass", tunes.len());
}

#[test]
fn signals_found_within_one_bin_and_dc_never_reported() {
    let sigs = [
        Sig { freq: 101_234_000.0, width: 1_000.0, level: -70.0, flat: false },
        Sig { freq: 104_000_000.0, width: 12_000.0, level: -80.0, flat: false },
        Sig { freq: 117_500_000.0, width: 25_000.0, level: -75.0, flat: true },
    ];
    let mut sc = Scanner::new(cfg(100e6, 120e6));
    let mut rng = Rng(7);
    run_pass(&mut sc, &sigs, &mut rng);
    let bin = FS / N as f64;
    let log = sc.log().entries();
    for e in log {
        println!("{:.0} Hz width {:.0} peak {:.1} snr {:.1} hits {}", e.centre_hz, e.width_hz, e.peak_dbfs, e.snr_db, e.hits);
    }
    assert_eq!(log.len(), sigs.len(), "spurious or missing entries");
    for s in &sigs {
        let e = log.iter().find(|e| (e.centre_hz - s.freq).abs() < s.width.max(bin)).expect("signal not found");
        assert!((e.centre_hz - s.freq).abs() <= bin, "{} vs {}", e.centre_hz, s.freq);
    }
    // No entry at a chunk centre (DC spike), apart from real signals.
    for t in sc.tunes() {
        assert!(!log.iter().any(|e| (e.centre_hz - t.centre_hz).abs() < 5_000.0 && !sigs.iter().any(|s| (s.freq - t.centre_hz).abs() < 20_000.0)));
    }
}

#[test]
fn signal_straddling_chunk_boundary_reported_once() {
    let c = cfg(100e6, 120e6);
    let tunes = plan(&c);
    // Usable edge between the first two main-sweep chunks.
    let edge = tunes[0].centre_hz + c.usable_hz() / 2.0;
    let sigs = [Sig { freq: edge + 2_000.0, width: 40_000.0, level: -70.0, flat: true }];
    let mut sc = Scanner::new(c);
    let mut rng = Rng(9);
    for _ in 0..3 {
        run_pass(&mut sc, &sigs, &mut rng);
    }
    let log = sc.log().entries();
    assert_eq!(log.len(), 1, "{log:?}");
    let e = log[0];
    assert!((e.centre_hz - sigs[0].freq).abs() < 1_500.0, "{e:?}");
    assert!((e.width_hz - 40_000.0).abs() < 3_000.0, "{e:?}");
    assert_eq!(e.hits, 3);
}

#[test]
fn signal_on_a_dc_gap_is_found_by_the_staggered_sweep() {
    let c = cfg(100e6, 120e6);
    let tunes = plan(&c);
    let sigs = [Sig { freq: tunes[2].centre_hz + 1_000.0, width: 2_000.0, level: -75.0, flat: false }];
    let mut sc = Scanner::new(c);
    let mut rng = Rng(11);
    run_pass(&mut sc, &sigs, &mut rng);
    let log = sc.log().entries();
    assert_eq!(log.len(), 1, "{log:?}");
    assert!((log[0].centre_hz - sigs[0].freq).abs() < 1_000.0);
}

#[test]
fn intermittent_signal_hit_count() {
    let steady = Sig { freq: 105e6, width: 10_000.0, level: -80.0, flat: false };
    let inter = Sig { freq: 110e6, width: 10_000.0, level: -80.0, flat: false };
    let mut sc = Scanner::new(cfg(100e6, 120e6));
    let mut rng = Rng(3);
    for pass in 0..5 {
        if [0, 2, 3].contains(&pass) {
            run_pass(&mut sc, &[steady, inter], &mut rng);
        } else {
            run_pass(&mut sc, &[steady], &mut rng);
        }
    }
    assert_eq!(sc.passes_completed(), 5);
    let log = sc.log().entries();
    assert_eq!(log.len(), 2);
    let s = log.iter().find(|e| (e.centre_hz - 105e6).abs() < 5e3).unwrap();
    let i = log.iter().find(|e| (e.centre_hz - 110e6).abs() < 5e3).unwrap();
    assert_eq!((s.hits, s.first_pass, s.last_pass), (5, 0, 4));
    assert_eq!((i.hits, i.first_pass, i.last_pass), (3, 0, 3));
}

#[test]
fn crowded_chunk_does_not_hide_its_floor() {
    // FM broadcast band: a station every 200-400 kHz, 180 kHz wide, ~65% occupied.
    let mut sigs = Vec::new();
    let mut f = 88.1e6;
    let mut k = 0;
    while f < 108e6 {
        sigs.push(Sig { freq: f, width: 180_000.0, level: -60.0 - (k % 5) as f32 * 6.0, flat: true });
        f += if k % 3 == 0 { 400_000.0 } else { 200_000.0 };
        k += 1;
    }
    let mut rng = Rng(5);
    let centre = 98e6;
    let sp = chunk(centre, &sigs, &mut rng);
    let c = cfg(88e6, 108e6);
    let u = c.usable_hz();
    let a = N / 2 - (u / 2.0 / (FS / N as f64)) as usize;
    let b = N / 2 + (u / 2.0 / (FS / N as f64)) as usize;
    let mut scratch = Vec::new();
    let floor = noise_floor(&sp[a..b], &mut scratch);
    let occupied = sp[a..b].iter().filter(|&&v| v > FLOOR + 10.0).count() as f64 / (b - a) as f64;
    println!("occupancy {:.0}%, floor {floor:.1} dBFS (true {FLOOR} +- 1)", occupied * 100.0);
    assert!(occupied > 0.6);
    assert!((floor - FLOOR).abs() < 2.0, "floor {floor}");
    // All stations inside the usable band are detected.
    let mut sc = Scanner::new(c);
    let dets = sc.add_chunk(centre, &sp).to_vec();
    let inside = sigs.iter().filter(|s| (s.freq - centre).abs() < u / 2.0 - 100_000.0).count();
    assert!(dets.len() >= inside, "{} detections for {inside} stations", dets.len());
}

#[test]
fn dwell_candidates_select_continuous_flat_carriers() {
    let tetra = Sig { freq: 392_512_500.0, width: 22_000.0, level: -80.0, flat: true };
    let nfm = Sig { freq: 393_000_000.0, width: 11_000.0, level: -70.0, flat: false };
    let wide_peaky = Sig { freq: 394_000_000.0, width: 22_000.0, level: -70.0, flat: false };
    let inter = Sig { freq: 395_012_500.0, width: 22_000.0, level: -80.0, flat: true };
    let mut sc = Scanner::new(cfg(390e6, 400e6));
    let mut rng = Rng(13);
    for pass in 0..3 {
        let mut s = vec![tetra, nfm, wide_peaky];
        if pass != 1 {
            s.push(inter);
        }
        run_pass(&mut sc, &s, &mut rng);
    }
    let crit = DwellCriteria::default();
    let ids = sc.log().dwell_candidates(sc.passes_completed(), &crit);
    let freqs: Vec<f64> = ids.iter().map(|&id| sc.log().get(id).unwrap().centre_hz).collect();
    for e in sc.log().entries() {
        println!("{:.0} width {:.0} flatness {:.1} hits {}", e.centre_hz, e.width_hz, e.flatness_db, e.hits);
    }
    assert_eq!(freqs.len(), 1, "{freqs:?}");
    assert!((freqs[0] - tetra.freq).abs() < 2_000.0);
    // Once identified by measurement it is no longer proposed.
    let mut log = sc.log().clone();
    assert!(log.set_identification(ids[0], Identification { kind: SignalKind::Tetra, confidence: 0.9, measured: true }));
    assert!(log.dwell_candidates(3, &crit).is_empty());
}

#[test]
fn composite_last_and_max_hold() {
    let mut comp = Composite::new(100e6, 110e6, 1_000.0);
    let mut rng = Rng(1);
    let strong = [Sig { freq: 103e6, width: 5_000.0, level: -60.0, flat: true }];
    // The composite stores the level over the local floor (here -100 dBFS).
    let over = |sp: Vec<f32>| sp.into_iter().map(|d| d + 100.0).collect::<Vec<f32>>();
    let sp1 = over(chunk(103.5e6, &strong, &mut rng));
    comp.add(103.5e6, FS, &sp1, 6e6, 60e3, -100.0);
    let sp2 = over(chunk(103.5e6, &[], &mut rng));
    comp.add(103.5e6, FS, &sp2, 6e6, 60e3, -100.0);
    let i = ((103e6 - 100e6) / 1_000.0) as usize;
    assert!(comp.max_db(i).unwrap() > 38.0);
    assert!(comp.last_db(i).unwrap() < 5.0);
    // Never written: no data.
    assert!(comp.last_db(comp.len() - 1).is_none());
    let mut cols = vec![0.0f32; 100];
    comp.render(102e6, 104e6, Trace::MaxHold, &mut cols);
    assert!(cols.iter().any(|&v| v > 38.0));
}

#[test]
fn full_range_memory() {
    let comp = Composite::new(1e6, 6e9, 1_000.0);
    println!("1 MHz - 6 GHz at {} Hz: {} bins, {:.1} MB", comp.bin_hz(), comp.len(), comp.memory_bytes() as f64 / 1e6);
    assert!(comp.len() <= MAX_BINS);
    assert!(comp.memory_bytes() < 13_000_000);
}
