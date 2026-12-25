//! Mode S / ADS-B: published example frames, CPR, synthetic detection.

use etere_dsp::adsb::frame::{decode, Content};
use etere_dsp::adsb::synth::{self, Placed, Rng};
use etere_dsp::adsb::{cpr, AdsbConfig, AdsbDecoder, RawFrame};

const KNOWN: [&str; 5] = [
    "8D4840D6202CC371C32CE0576098",
    "8D40621D58C382D690C8AC2863A7",
    "8D40621D58C386435CC412692AD6",
    "8D485020994409940838175B284F",
    "8DA05F219B06B6AF189400CBC33F",
];

fn f(hex: &str) -> RawFrame {
    RawFrame::from_hex(hex).expect("hex")
}

#[test]
fn known_frames_parity_zero_and_single_bit_flips_detected() {
    for h in KNOWN {
        let fr = f(h);
        assert_eq!(fr.remainder(), 0, "{h}");
        for bit in 0..112 {
            let mut g = fr;
            g.flip(bit);
            assert_ne!(g.remainder(), 0, "{h} bit {bit}");
        }
    }
}

#[test]
fn known_identification_klm1023() {
    let fr = f(KNOWN[0]);
    assert_eq!(fr.df(), 17);
    assert_eq!(fr.aa(), 0x4840D6);
    match decode(&fr) {
        Content::Identification { callsign, .. } => assert_eq!(callsign, "KLM1023 "),
        c => panic!("{c:?}"),
    }
}

fn pos_raw(h: &str) -> (Option<i32>, bool, u32, u32) {
    match decode(&f(h)) {
        Content::AirbornePosition { altitude_ft, odd, lat_cpr, lon_cpr, .. } => (altitude_ft, odd, lat_cpr, lon_cpr),
        c => panic!("{c:?}"),
    }
}

#[test]
fn known_airborne_position_40621d() {
    let (alt_e, odd_e, la_e, lo_e) = pos_raw(KNOWN[1]);
    let (alt_o, odd_o, la_o, lo_o) = pos_raw(KNOWN[2]);
    assert_eq!(f(KNOWN[1]).aa(), 0x40621D);
    assert_eq!((alt_e, alt_o), (Some(38000), Some(38000)));
    assert!(!odd_e && odd_o);
    // Even frame newest (as in the published example): 52.2572, 3.91937.
    let (lat, lon) = cpr::global_airborne((la_e, lo_e), (la_o, lo_o), false).expect("pair");
    eprintln!("even: {lat:.6} {lon:.6}");
    assert!((lat - 52.2572).abs() < 1e-4 && (lon - 3.91937).abs() < 1e-4, "{lat} {lon}");
    // Position of the odd frame, when it is the newest.
    let (lat1, lon1) = cpr::global_airborne((la_e, lo_e), (la_o, lo_o), true).expect("pair");
    eprintln!("odd: {lat1:.6} {lon1:.6}");
    assert!((lat1 - 52.26578).abs() < 1e-4 && (lon1 - 3.93891).abs() < 1e-4, "{lat1} {lon1}");
    // Local decoding of each frame against the other's position gives it back.
    let (l2, o2) = cpr::local((lat1, lon1), (la_e, lo_e), false, false);
    assert!((l2 - lat).abs() < 1e-9 && (o2 - lon).abs() < 1e-9);
}

#[test]
fn known_ground_velocity_485020() {
    let fr = f(KNOWN[3]);
    assert_eq!(fr.aa(), 0x485020);
    match decode(&fr) {
        Content::GroundVelocity { speed_kt, track_deg, vertical_rate_fpm, .. } => {
            assert!((speed_kt.unwrap() - 159.2).abs() < 0.05, "{speed_kt:?}");
            assert!((track_deg.unwrap() - 182.88).abs() < 0.01, "{track_deg:?}");
            assert_eq!(vertical_rate_fpm, Some(-832));
        }
        c => panic!("{c:?}"),
    }
}

#[test]
fn known_air_velocity_a05f21() {
    let fr = f(KNOWN[4]);
    assert_eq!(fr.aa(), 0xA05F21);
    match decode(&fr) {
        Content::AirVelocity { airspeed_kt, true_airspeed, heading_deg, vertical_rate_fpm, .. } => {
            assert_eq!(airspeed_kt, Some(375.0));
            assert!(true_airspeed);
            assert!((heading_deg.unwrap() - 243.98).abs() < 0.01, "{heading_deg:?}");
            assert_eq!(vertical_rate_fpm, Some(-2304));
        }
        c => panic!("{c:?}"),
    }
}

#[test]
fn decoder_table_from_known_frames() {
    let mut d = AdsbDecoder::new(AdsbConfig::new(2e6, 0.0));
    for (i, h) in KNOWN.iter().enumerate() {
        assert!(d.feed_frame(&f(h), i as f64).is_some(), "{h}");
    }
    let a = d.aircraft().find(|a| a.address == 0x40621D).expect("40621D");
    let p = a.position.expect("position");
    assert_eq!(a.altitude_ft, Some(38000));
    // The odd frame was fed last.
    assert!((p.lat - 52.26578).abs() < 1e-4 && (p.lon - 3.93891).abs() < 1e-4, "{p:?}");
    let k = d.aircraft().find(|a| a.address == 0x4840D6).expect("4840D6");
    assert_eq!(k.callsign.as_deref(), Some("KLM1023 "));
    // A DF4 with the address of a known aircraft is accepted, an unknown one not.
    let df4 = |addr: u32| {
        let mut b = [0u8; 7];
        b[0] = 4 << 3;
        b[2] = 0x0C; // altitude code with Q bit
        b[3] = 0x38;
        let p = etere_dsp::adsb::frame::crc24(&b[..4]) ^ addr;
        b[4] = (p >> 16) as u8;
        b[5] = (p >> 8) as u8;
        b[6] = p as u8;
        RawFrame::new(&b).unwrap()
    };
    assert!(d.feed_frame(&df4(0x4840D6), 5.0).is_some());
    assert!(d.feed_frame(&df4(0x123456), 5.0).is_none());
    // A frame with one bit wrong is refused without the correction option.
    let mut bad = f(KNOWN[0]);
    bad.flip(60);
    assert!(d.feed_frame(&bad, 6.0).is_none());
}

#[test]
fn single_bit_correction_option() {
    let mut d = AdsbDecoder::new(AdsbConfig { fix_single_bit: true, ..AdsbConfig::new(2e6, 0.0) });
    let mut bad = f(KNOWN[0]);
    bad.flip(60);
    let got = d.feed_frame(&bad, 0.0).expect("corrected");
    assert_eq!(got.corrected, 1);
    assert_eq!(got.frame, f(KNOWN[0]));
}

#[test]
fn cpr_nl_table_edges() {
    assert_eq!(cpr::nl(0.0), 59);
    assert_eq!(cpr::nl(10.4704713), 58);
    assert_eq!(cpr::nl(10.47), 59);
    assert_eq!(cpr::nl(86.9), 2);
    assert_eq!(cpr::nl(87.5), 1);
    assert_eq!(cpr::nl(52.2572), 36);
}

/// Clean frames at every rate, one at a time, exact.
#[test]
fn synthetic_clean_frames_every_rate() {
    for rate in [2e6, 4e6, 8e6, 10e6, 12.5e6, 16e6, 20e6] {
        let mut rng = Rng(7);
        let frames: Vec<Placed> = (0..20)
            .map(|i| Placed { frame: synth::random_df17(&mut rng), start: 200e-6 + i as f64 * 317.3e-6, amplitude: 0.3, offset_hz: 7.6e3, phase: i as f64 })
            .collect();
        let iq = synth::generate(rate, (7e-3 * rate) as usize, &frames, 0.0, 1);
        let got = synth::run(rate, &iq);
        for p in &frames { if !got.iter().any(|g| (g.time - p.start).abs() < 1e-6) { eprintln!("rate {rate}: missed start {:.7} frac {:.3}", p.start, (p.start * rate).fract()); } }
        assert_eq!(got.len(), 20, "rate {rate}");
        for (g, p) in got.iter().zip(&frames) {
            assert_eq!(g.frame, p.frame, "rate {rate}");
            assert!((g.time - p.start).abs() < 0.2e-6, "rate {rate}: {} vs {}", g.time, p.start);
        }
    }
}

/// Targets (200 random DF17 frames, random arrival phase, offsets 0 and
/// +-8 kHz): 8-20 MS/s >= 90 % at 12 dB; 4 MS/s >= 80 % at 12 dB and >= 95 %
/// at 15 dB; 2 MS/s >= 90 % at 20 dB (at 2 MS/s a frame arriving half a
/// sample off loses the pulse position inside each bit). Every decoded frame
/// bit-exact, nothing spurious.
#[test]
fn synthetic_detection_targets() {
    let checks: [(f64, f64, usize); 9] = [
        (2e6, 20.0, 180),
        (4e6, 12.0, 160),
        (4e6, 15.0, 190),
        (8e6, 12.0, 180),
        (10e6, 12.0, 180),
        (12.5e6, 12.0, 180),
        (16e6, 12.0, 180),
        (20e6, 12.0, 180),
        (12.5e6, 15.0, 180),
    ];
    for (rate, snr, min) in checks {
        for off in [0.0, 8e3, -8e3] {
            let d = synth::measure(rate, off, snr, 200, 11 + snr as u64);
            eprintln!("{rate} {snr} dB {off}: {d:?}");
            assert!(d.decoded >= min, "rate {rate} {snr} dB offset {off}: {d:?}");
            assert_eq!(d.exact, d.decoded, "rate {rate} {snr} dB offset {off}");
            assert_eq!(d.spurious, 0, "rate {rate} {snr} dB offset {off}");
        }
    }
}

#[test]
fn decoder_position_even_newest() {
    let mut d = AdsbDecoder::new(AdsbConfig::new(2e6, 0.0));
    d.feed_frame(&f(KNOWN[2]), 0.0).expect("odd");
    let got = d.feed_frame(&f(KNOWN[1]), 1.0).expect("even");
    let p = got.position.expect("global fix");
    assert!((p.lat - 52.2572).abs() < 1e-4 && (p.lon - 3.91937).abs() < 1e-4, "{p:?}");
}

/// Frames with a valid parity found in Gaussian noise: none.
#[test]
fn noise_only_no_frames() {
    use etere_dsp::adsb::demod::Gate;
    for rate in [2e6, 12.5e6] {
        let (st, out) = synth::noise_only(rate, 3.0, Gate::default(), false, 5);
        assert!(out.is_empty(), "{rate}: {out:?}");
        assert_eq!(st.demod.long_failed + st.demod.short_failed, 0, "{rate}: {st:?}");
    }
}

/// Prints the detection table (run with --ignored --nocapture).
#[test]
#[ignore]
fn synthetic_table_print() {
    let rates: Vec<f64> = std::env::var("ADSB_RATES").ok().map(|v| v.split(',').map(|x| x.parse::<f64>().unwrap() * 1e6).collect()).unwrap_or(vec![2e6, 4e6, 8e6, 10e6, 12.5e6, 16e6, 20e6]);
    for rate in rates {
        for snr in [8.0, 10.0, 12.0, 15.0, 20.0] {
            let d = synth::measure(rate, 0.0, snr, 200, 3);
            eprintln!("{:5.1} MS/s {snr:4.0} dB: {:3}/200 exact {:3} spurious {} preambles {} failed112 {}", rate / 1e6, d.decoded, d.exact, d.spurious, d.preambles, d.long_failed);
        }
    }
}

#[test]
#[ignore]
fn diag_phase() {
    let rate: f64 = std::env::var("ADSB_RATE").ok().map(|v| v.parse::<f64>().unwrap() * 1e6).unwrap_or(2e6);
    let snr: f64 = std::env::var("ADSB_SNR").ok().map(|v| v.parse().unwrap()).unwrap_or(20.0);
    let mut rng = Rng(5);
    for k in 0..16 {
        let ph = k as f64 / 16.0;
        let mut ok = 0;
        let mut errs = Vec::new();
        for r in 0..20 {
            let fr = synth::random_df17(&mut rng);
            let start = (400.0 + ph) / rate;
            let p = Placed { frame: fr, start, amplitude: 0.3, offset_hz: 0.0, phase: r as f64 };
            let iq = synth::generate(rate, (1e-3 * rate) as usize, &[p], synth::noise_for_snr(0.3, rate, snr), 100 + r);
            let mut dm = etere_dsp::adsb::demod::Demod::new(rate, 0.0);
            let mut best = 999;
            let mut found = false;
            dm.process_iq(&iq, &mut |c| {
                if (c.time - start).abs() < 2e-6 && c.frame.len == 14 {
                    let e: u32 = c.frame.bytes.iter().zip(fr.bytes.iter()).map(|(a, b)| (a ^ b).count_ones()).sum();
                    best = best.min(e);
                    if e == 0 { found = true; }
                }
                false
            });
            dm.flush(&mut |c| {
                if (c.time - start).abs() < 2e-6 && c.frame.len == 14 {
                    let e: u32 = c.frame.bytes.iter().zip(fr.bytes.iter()).map(|(a, b)| (a ^ b).count_ones()).sum();
                    best = best.min(e);
                    if e == 0 { found = true; }
                }
                false
            });
            if found { ok += 1 } else { errs.push(best) }
        }
        eprintln!("phase {ph:.3}: {ok}/20 failures (best bit errors) {errs:?}");
    }
}

/// Gate tuning grid (run with --ignored --nocapture; ADSB_GRID="pre,snr,corr,fit;...").
#[test]
#[ignore]
fn gate_grid() {
    use etere_dsp::adsb::demod::Gate;
    let grid = std::env::var("ADSB_GRID").unwrap_or("1.6,1.7,0.5,0.0".into());
    let rates: Vec<f64> = std::env::var("ADSB_RATES").ok().map(|v| v.split(',').map(|x| x.parse::<f64>().unwrap() * 1e6).collect()).unwrap_or(vec![2e6, 12.5e6]);
    for g in grid.split(';') {
        let v: Vec<f64> = g.split(',').map(|x| x.parse().unwrap()).collect();
        let gate = Gate { pre: v[0] as f32, snr: v[1], corr: v[2], fit: v[3], quiet: v.get(4).copied().unwrap_or(0.0) as f32, strict: v.get(5).is_some_and(|&x| x > 0.0), ..Gate::default() };
        for &rate in &rates {
            let front = if std::env::var("ADSB_FRONT").is_ok_and(|v| v == "box") { etere_dsp::adsb::demod::FrontEnd::Boxcar } else { etere_dsp::adsb::demod::FrontEnd::Fir };
            let d10 = synth::measure_with(rate, 0.0, 10.0, 200, 3, gate, front);
            let d12 = synth::measure_with(rate, 0.0, 12.0, 200, 4, gate, front);
            let (st, _) = synth::noise_only(rate, 5.0, gate, false, 9);
            let d = st.demod;
            eprintln!("{g:>20} {:5.1} MS/s: 10 dB {:3} 12 dB {:3} | noise 5 s: preambles {} crc-checked {} (long {} short {} overlay {}) poorfit {}",
                rate / 1e6, d10.decoded, d12.decoded, d.preambles, d.long_failed + d.short_failed, d.long_failed, d.short_failed, st.unknown_address, d.poor_fit);
        }
    }
}

/// Front-end cost (run with --ignored --nocapture).
#[test]
#[ignore]
fn speed_front_end() {
    use etere_dsp::adsb::demod::{Demod, Gate};
    for rate in [2e6, 4e6, 8e6, 12.5e6, 20e6] {
        let mut rng = Rng(3);
        let iq: Vec<i8> = (0..(2 * (1 << 17))).map(|_| (rng.gauss().0 * 10.0) as i8).collect();
        for (name, pre) in [("no preambles", 1000.0f32), ("default", Gate::default().pre)] {
            let mut d = Demod::new(rate, 0.0);
            d.gate.pre = pre;
            let blocks = (2.0 * rate / (1 << 17) as f64) as usize;
            let t = std::time::Instant::now();
            for _ in 0..blocks {
                d.process_iq(&iq, &mut |_| false);
            }
            let s = blocks as f64 * (1 << 17) as f64 / rate;
            eprintln!("{:5.1} MS/s {name}: {:.1} % of real time (preambles {})", rate / 1e6, 100.0 * t.elapsed().as_secs_f64() / s, d.stats.preambles);
        }
    }
}

/// Overlap diagnosis (run with --ignored --nocapture).
#[test]
#[ignore]
fn overlap_diag() {
    use etere_dsp::adsb::demod::Gate;
    for rate in [2e6, 8e6, 12.5e6, 16e6] {
        for (name, g) in [
            ("default", Gate::default()),
            ("no strong", Gate { corr_strong: 0.6, ..Gate::default() }),
            ("strong 3", Gate { strong: 3.0, ..Gate::default() }),
            ("quiet off", Gate { quiet: 0.0, ..Gate::default() }),
            ("corr 0.4", Gate { corr: 0.4, ..Gate::default() }),
            ("fit 0.3", Gate { fit: 0.3, ..Gate::default() }),
            ("all loose", Gate { quiet: 0.0, corr: 0.4, fit: 0.3, ..Gate::default() }),
        ] {
            let a = synth::measure_overlap_gate(rate, 20.0, 200, 77, g, 1);
            let b = synth::measure_overlap_gate(rate, 20.0, 200, 78, g, 2);
            eprintln!("{:5.1} MS/s {name:>10}: strong first {:3}/200, strong second {:3}/200 (preambles {} {})", rate / 1e6, a.decoded, b.decoded, a.preambles, b.preambles);
        }
    }
}

/// The same stream fed in different chunk sizes gives the same frames
/// (bit-identical, same times): nothing depends on where the blocks are cut.
#[test]
fn chunk_size_does_not_matter() {
    let rate = 12.5e6;
    let mut rng = Rng(21);
    let frames: Vec<Placed> = (0..150)
        .map(|i| Placed { frame: synth::random_df17(&mut rng), start: 1e-3 + i as f64 * 3.31e-3, amplitude: 0.1 + 0.02 * (i % 7) as f64, offset_hz: 5e3, phase: i as f64 })
        .collect();
    let mut iq = synth::generate(rate, (0.5 * rate) as usize, &frames, synth::noise_for_snr(0.1, rate, 10.0), 9);
    // A DC offset as the board has (about 4 counts).
    for v in iq.as_chunks_mut::<2>().0 {
        v[0] = v[0].saturating_add(4);
        v[1] = v[1].saturating_sub(4);
    }
    let run = |chunk: usize| {
        let mut dec = AdsbDecoder::new(AdsbConfig::new(rate, 0.0));
        let mut out = Vec::new();
        for b in iq.chunks(2 * chunk) {
            dec.process_iq(b, &mut out);
        }
        dec.flush(&mut out);
        out.iter().map(|f| (f.frame, f.time.to_bits())).collect::<Vec<_>>()
    };
    let a = run(262_144);
    assert!(a.len() >= 100, "{} frames", a.len());
    assert_eq!(a, run(100_000), "chunks of 100000 samples");
    assert_eq!(a, run(4_096), "chunks of 4096 samples");
}
