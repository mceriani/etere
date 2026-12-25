//! RS41 radiosonde decoder on synthetic frames (invented serials and
//! coordinates only).

use etere_dsp::sonde::calib::{CalStatus, Calibration};
use etere_dsp::sonde::frame::{self, Check, RsOutcome, FRAME_LEN};
use etere_dsp::sonde::synth::{air_bits, Flight, Modulator, Rng};
use etere_dsp::sonde::{Rs41Receiver, SondeFrame};
use etere_dsp::Complex32;

#[test]
fn synthetic_frame_decodes_with_its_content() {
    let fl = Flight::invented(4242);
    let f = fl.frame(3);
    let d = frame::decode(&f, FRAME_LEN);
    assert!(d.all_valid && d.all_valid_raw);
    assert_eq!(d.rs, [RsOutcome::Clean, RsOutcome::Clean]);
    assert_eq!(d.header_bit_errors, 0);
    let st = d.status.as_ref().expect("status");
    assert_eq!(st.serial, fl.serial);
    assert_eq!(st.frame_no, fl.first_frame + 3);
    let p = d.position.as_ref().expect("position");
    assert!((p.alt_m - (fl.alt + 3.0 * fl.climb)).abs() < 0.1, "altitude {}", p.alt_m);
    assert!((p.climb_ms - fl.climb).abs() < 0.05);
    let kmh = fl.east.hypot(fl.north) * 3.6;
    assert!((p.speed_kmh - kmh).abs() < 0.3, "speed {} vs {kmh}", p.speed_kmh);
    let heading = fl.east.atan2(fl.north).to_degrees().rem_euclid(360.0);
    assert!((p.heading_deg - heading).abs() < 1.0);
    assert!(d.blocks.iter().all(|b| b.check == Some(Check::Crc)));
}

#[test]
fn reed_solomon_repairs_ten_bytes_per_codeword() {
    let fl = Flight::invented(77);
    let mut rng = Rng(5);
    for i in 0..30 {
        let clean = fl.frame(i);
        let mut f = clean.clone();
        for k in 0..2 {
            let pos = frame::codeword_positions(FRAME_LEN, k);
            let mut chosen = Vec::new();
            while chosen.len() < 10 {
                let p = pos[rng.below(pos.len())];
                if !chosen.contains(&p) {
                    chosen.push(p);
                }
            }
            for p in chosen {
                f[p] ^= 1 + rng.below(255) as u8;
            }
        }
        let d = frame::decode(&f, FRAME_LEN);
        assert!(d.all_valid, "frame {i}");
        assert_eq!(d.rs, [RsOutcome::Corrected(10), RsOutcome::Corrected(10)]);
        assert_eq!(d.bytes[8..], clean[8..]);
    }
}

#[test]
fn ecef_round_trip() {
    for &(la, lo, h) in &[(38.1, 15.2, 12_000.0), (-33.0, -70.5, 25.0), (60.0, 179.9, 30_000.0)] {
        let (x, y, z) = frame::geodetic_to_ecef(la, lo, h);
        let (a, b, c) = frame::ecef_to_geodetic(x, y, z);
        assert!((a - la).abs() < 1e-9 && (b - lo).abs() < 1e-9 && (c - h).abs() < 1e-4);
    }
}

/// Complex baseband at `rate` of `n` frames of an invented flight, with
/// complex Gaussian noise (`snr_db` in 10 kHz).
fn stream(rate: f64, n: u32, carrier: f64, snr_db: f64, seed: u64) -> (Vec<Complex32>, Flight) {
    let fl = Flight::invented(seed);
    let mut m = Modulator::new(rate, carrier);
    let mut x = Vec::new();
    m.modulate(&[], 0.4, &mut x);
    let mut bits = Vec::new();
    for i in 0..n {
        air_bits(&fl.frame(i), &mut bits);
        m.modulate(&bits, 1.0 - bits.len() as f64 / 4800.0, &mut x);
    }
    let mut rng = Rng(seed ^ 0xABCD);
    // Noise power per sample so that the power in 10 kHz is S/R below the
    // unit signal.
    let sigma = (rate / 1e4 / 10f64.powf(snr_db / 10.0) / 2.0).sqrt();
    for v in &mut x {
        let (a, b) = rng.gauss();
        *v += Complex32::new((a * sigma) as f32, (b * sigma) as f32);
    }
    (x, fl)
}

fn run(x: &[Complex32], rate: f64, chunk: usize) -> Vec<SondeFrame> {
    let mut rx = Rs41Receiver::new(rate);
    let mut out = Vec::new();
    for c in x.chunks(chunk.max(1)) {
        rx.process(c, &mut out);
    }
    rx.flush(&mut out);
    out
}

#[test]
fn receiver_decodes_a_synthetic_flight() {
    let rate = 50_000.0;
    let (x, fl) = stream(rate, 6, 1_300.0, 15.0, 9);
    let out = run(&x, rate, 4096);
    assert_eq!(out.len(), 6, "frames {}", out.len());
    for (i, f) in out.iter().enumerate() {
        assert!(f.decoded.all_valid, "frame {i}");
        assert_eq!(f.decoded.bytes[..], fl.frame(i as u32)[..]);
        assert!((f.time_s - (0.4 + i as f64 + 320.0 / 4800.0)).abs() < 0.002, "time {}", f.time_s);
    }
}

#[test]
fn chunking_does_not_matter() {
    let rate = 50_000.0;
    let (x, _) = stream(rate, 3, -700.0, 11.0, 21);
    let whole = run(&x, rate, x.len());
    assert!(!whole.is_empty());
    for chunk in [1usize, 37, 4096] {
        assert_eq!(run(&x, rate, chunk), whole, "chunk {chunk}");
    }
}

/// Invented calibration with its own CRC valid: references 750 / 1100 ohm,
/// a linear sensor.
fn invented_calibration() -> Vec<u8> {
    let mut cal = vec![0u8; 816];
    let put = |c: &mut Vec<u8>, off: usize, v: f32| c[off..off + 4].copy_from_slice(&v.to_le_bytes());
    put(&mut cal, 0x3D, 750.0);
    put(&mut cal, 0x41, 1100.0);
    put(&mut cal, 0x45, 10.0); // capacitance references
    put(&mut cal, 0x49, 20.0);
    for (k, v) in [-250.0f32, 0.25, 0.0].iter().enumerate() {
        put(&mut cal, 0x4D + 4 * k, *v);
        put(&mut cal, 0x125 + 4 * k, *v);
    }
    for (k, v) in [1.0f32, 0.0, 0.0].iter().enumerate() {
        put(&mut cal, 0x59 + 4 * k, *v);
        put(&mut cal, 0x131 + 4 * k, *v);
    }
    put(&mut cal, 0x75, 15.0);
    put(&mut cal, 0x79, 1.0);
    // Humidity matrix: rh = 50 + 100 * Cp.
    put(&mut cal, 0x7D, 50.0);
    put(&mut cal, 0x7D + 4 * 6, 100.0);
    let c = frame::crc16(&cal[2..800]);
    cal[0..2].copy_from_slice(&c.to_le_bytes());
    cal
}

// Counts: f1 = 750 ohm, f2 = 1100 ohm, f at 1000 ohm -> T = 0 °C.
const MEAS: frame::Meas = frame::Meas { values: [1_000_000, 750_000, 1_100_000, 150, 100, 200, 1_000_000, 750_000, 1_100_000, 0, 0, 0], pressure_temp_c: 0.0 };

/// Calibration holding every piece of `bytes` except `skip`.
fn calibration_without(bytes: &[u8], skip: &[usize]) -> Calibration {
    let mut c = Calibration::new();
    let (pieces, _) = bytes.as_chunks::<16>();
    for (i, piece) in pieces.iter().enumerate() {
        if !skip.contains(&i) {
            c.add(i as u8, piece);
        }
    }
    c
}

#[test]
fn calibration_gives_values_when_verified() {
    let mut fl = Flight::invented(5);
    fl.calibration = invented_calibration();
    let mut c = Calibration::new();
    for i in 0..51u32 {
        let d = frame::decode(&fl.frame(i), FRAME_LEN);
        let st = d.status.expect("status");
        c.add(st.calib_index, &st.calib_bytes);
    }
    assert!(c.verified());
    let p = c.ptu(&MEAS).expect("values");
    assert_eq!(p.status, CalStatus::Verified);
    let t = p.temp_c.expect("temperature");
    assert!(t.abs() < 1e-3, "T {t}");
    // cap = 15 -> Cp = 0 -> rh 50 % (same temperature for both sensors).
    let u = p.humidity_pct.expect("humidity");
    assert!((u - 50.0).abs() < 1e-3, "U {u}");
}

#[test]
fn partial_calibration_missing_an_unused_piece_gives_the_same_values() {
    let bytes = invented_calibration();
    let full = calibration_without(&bytes, &[]).ptu(&MEAS).expect("values");
    let (_, used) = Calibration::new().pieces_used();
    let unused = (0..51).rev().find(|p| !used.contains(p)).unwrap();
    let p = calibration_without(&bytes, &[unused]).ptu(&MEAS).expect("values");
    assert_eq!(p.status, CalStatus::Partial { missing: vec![unused] });
    assert!(p.temp_c.is_some() && p.humidity_pct.is_some());
    assert_eq!((p.temp_c, p.humidity_pct, p.humidity_sensor_c), (full.temp_c, full.humidity_pct, full.humidity_sensor_c));
    assert!(p.temp_missing.is_empty() && p.humidity_missing.is_empty());
}

#[test]
fn partial_calibration_missing_a_used_piece_gives_no_value() {
    let bytes = invented_calibration();
    let (temp, hum) = Calibration::new().pieces_used();
    // A piece only the humidity reads: temperature stays, humidity goes.
    let only_h = *hum.iter().find(|p| !temp.contains(p)).unwrap();
    let p = calibration_without(&bytes, &[only_h]).ptu(&MEAS).expect("partial");
    assert!(p.temp_c.is_some());
    assert!(p.humidity_pct.is_none() && p.humidity_sensor_c.is_none());
    assert_eq!(p.humidity_missing, vec![only_h]);
    // A piece of the temperature: neither value.
    let p = calibration_without(&bytes, &[temp[0]]).ptu(&MEAS).expect("partial");
    assert!(p.temp_c.is_none() && p.humidity_pct.is_none());
    assert_eq!(p.temp_missing, vec![temp[0]]);
    assert_eq!(p.humidity_missing, vec![temp[0]]);
}

#[test]
fn complete_calibration_with_a_wrong_table_crc_gives_no_value() {
    let mut bytes = invented_calibration();
    // Change a byte no formula reads: only the table CRC notices.
    bytes[0x300] ^= 0x5A;
    let c = calibration_without(&bytes, &[]);
    assert!(c.complete() && !c.verified());
    assert!(c.ptu(&MEAS).is_none());
}
