//! ISM burst detector and generic analysis on synthetic bursts.

use etere_dsp::ism::analyse::{LineCode, ModClass};
use etere_dsp::ism::bits::Bits;
use etere_dsp::ism::synth::{self, Rng, Scene};
use etere_dsp::ism::{BurstReport, IsmConfig, IsmReceiver};

const RATE: f64 = 2e6;

fn run(iq: &[i8], chunk: usize) -> Vec<BurstReport> {
    run_at(iq, chunk, 433.92e6)
}

fn run_at(iq: &[i8], chunk: usize, centre_hz: f64) -> Vec<BurstReport> {
    let mut rx = IsmReceiver::new(IsmConfig::new(RATE, centre_hz));
    let mut out = Vec::new();
    for c in iq.chunks(2 * chunk) {
        rx.process_iq(c, &mut out);
    }
    rx.flush(&mut out);
    out
}

fn bits_of(hex: &str, n: usize) -> Vec<u8> {
    let v: Vec<u8> = hex.chars().flat_map(|c| {
        let d = c.to_digit(16).expect("hex") as u8;
        (0..4).rev().map(move |k| (d >> k) & 1)
    }).collect();
    v[..n].to_vec()
}

#[test]
fn pwm_train_is_found_and_read() {
    let bits = bits_of("A5C3F00F1", 36);
    let mut sc = Scene::new(RATE, 0.4);
    let mut tl = Vec::new();
    for _ in 0..4 {
        tl.extend(synth::pwm_timeline(&bits, 500, 1000, 1500));
        *tl.last_mut().expect("gap") = -4000;
    }
    let amp = synth::amplitude_for(20.0, 10.0, 20e3, RATE);
    sc.ook(0.1, -60e3, amp, &tl);
    let out = run(&sc.to_iq(10.0, &mut Rng(7)), 262_144);
    assert_eq!(out.len(), 1, "{out:?}");
    let a = out[0].analysis.as_ref().expect("analysed");
    assert_eq!(a.class, ModClass::Ook);
    assert_eq!(a.code, LineCode::Pwm);
    assert!((out[0].freq_hz - (433.92e6 - 60e3)).abs() < 2e3, "{}", out[0].freq_hz);
    assert_eq!(a.rows.len(), 4);
    for r in &a.rows {
        assert_eq!(r.bits, Bits::from_bits(&bits), "{}", r.bits);
    }
}

#[test]
fn ook_manchester_is_read() {
    let bits = bits_of("FFF0A55A3C", 40);
    let mut sc = Scene::new(RATE, 0.3);
    let amp = synth::amplitude_for(20.0, 10.0, 20e3, RATE);
    sc.ook(0.1, 150e3, amp, &synth::manchester_timeline(&bits, 250));
    let out = run(&sc.to_iq(10.0, &mut Rng(8)), 100_000);
    assert_eq!(out.len(), 1);
    let a = out[0].analysis.as_ref().expect("analysed");
    assert_eq!(a.class, ModClass::Ook);
    assert_eq!(a.code, LineCode::Manchester, "{a:?}");
    // The first half bit of a leading 1 is merged with nothing before it; the decode can start one bit late.
    let got = a.rows[0].bits.to_vec();
    let want = &bits[bits.len() - got.len()..];
    assert!(got.len() >= 38, "{}", a.rows[0].bits);
    assert_eq!(got, want);
}

#[test]
fn fsk_nrz_is_read() {
    let mut bits: Vec<u8> = (0..32).map(|i| (i % 2) as u8).collect();
    bits.extend(bits_of("2DD4C0FFEE1234", 56));
    let mut sc = Scene::new(RATE, 0.2);
    let amp = synth::amplitude_for(20.0, 10.0, 60e3, RATE);
    sc.fsk(0.08, 300e3, 20e3, 20e3, amp, &bits);
    let out = run(&sc.to_iq(10.0, &mut Rng(9)), 4096);
    assert_eq!(out.len(), 1);
    let a = out[0].analysis.as_ref().expect("analysed");
    assert_eq!(a.class, ModClass::Fsk);
    assert!((a.deviation_hz - 20e3).abs() < 2e3, "{}", a.deviation_hz);
    assert!((a.baud() - 20e3).abs() < 400.0, "{}", a.baud());
    let s = a.rows[0].bits.to_vec();
    let sync = bits_of("2DD4C0FFEE1234", 56);
    let found = (0..s.len().saturating_sub(55)).any(|i| s[i..i + 56] == sync[..]);
    assert!(found, "{}", a.rows[0].bits);
}

#[test]
fn noise_gives_no_bursts() {
    let sc = Scene::new(RATE, 2.0);
    let out = run(&sc.to_iq(10.0, &mut Rng(10)), 262_144);
    assert!(out.is_empty(), "{out:?}");
}

#[test]
fn block_size_does_not_matter() {
    let mut sc = Scene::new(RATE, 0.6);
    let amp = synth::amplitude_for(15.0, 10.0, 20e3, RATE);
    let bits = bits_of("123456789", 36);
    sc.ook(0.05, -300e3, amp, &synth::pwm_timeline(&bits, 400, 800, 1200));
    sc.ook(0.3, 200e3, amp, &synth::manchester_timeline(&bits, 300));
    let iq = sc.to_iq(10.0, &mut Rng(11));
    let key = |v: &[BurstReport]| v.iter().map(|b| format!("{:.6} {:.0} {:?}", b.time, b.freq_hz, b.analysis.as_ref().map(|a| a.rows.iter().map(|r| r.bits.to_string()).collect::<Vec<_>>()))).collect::<Vec<_>>();
    let a = key(&run(&iq, 262_144));
    assert_eq!(a.len(), 2);
    assert_eq!(a, key(&run(&iq, 100_000)));
    assert_eq!(a, key(&run(&iq, 4096)));
}

fn decode_one(name: &str, seed: u64, snr_db: f64, chunk: usize) -> (String, Vec<String>) {
    let mut rng = Rng(seed);
    let f = etere_dsp::ism::gen::make(name, &mut rng).expect("generator");
    let mut sc = Scene::new(RATE, f.secs + 0.25);
    // Mode N: on its own channel, the capture centred at 169.7 MHz.
    let (centre, offset) = match f.at_hz {
        Some(at) => (169.7e6, at - 169.7e6),
        None => (433.92e6, 230e3),
    };
    let bw = if f.at_hz.is_some() { f.bw_hz } else { f.bw_hz.max(20e3) };
    let amp = synth::amplitude_for(snr_db, 10.0, bw, RATE);
    etere_dsp::ism::gen::place(&mut sc, &f, 0.1, offset, amp);
    let out = run_at(&sc.to_iq(10.0, &mut rng), chunk, centre);
    let got = out.iter().flat_map(|b| b.messages.iter().map(|m| format!("{} | {} | {:?} | {}", m.protocol, m.id, m.fields, m.validation))).collect();
    (format!("{} | {}", f.protocol, f.id), got)
}

#[test]
fn every_format_is_decoded_at_20_db() {
    let mut bad = Vec::new();
    for name in etere_dsp::ism::gen::NAMES {
        for seed in 1..4 {
            let (want, got) = decode_one(name, seed, 20.0, 262_144);
            let ok = got.iter().any(|g| g.starts_with(&want)) && got.iter().all(|g| g.starts_with(&want));
            if !ok {
                bad.push(format!("{name} seed {seed}: want {want}, got {got:?}"));
            }
        }
    }
    assert!(bad.is_empty(), "{}", bad.join("\n"));
}

/// Mode N behind its gate: the same messages whatever the block size.
#[test]
fn mode_n_does_not_depend_on_block_size() {
    for name in ["wmbus-n-a4800", "wmbus-n-b2400"] {
        let (want, a) = decode_one(name, 5, 12.0, 262_144);
        assert!(a.iter().any(|g| g.starts_with(&want)), "{name}: {a:?}");
        assert_eq!(a, decode_one(name, 5, 12.0, 4096).1, "{name}");
        assert_eq!(a, decode_one(name, 5, 12.0, 100_001).1, "{name}");
    }
}

/// Several formats in one stream: the same messages whatever the block size.
#[test]
fn messages_do_not_depend_on_block_size() {
    let names = ["oregon1", "jack", "cc1101", "keeloq", "nexus", "wmbus-c1", "ev1527", "wh2"];
    let mut rng = Rng(77);
    let frames: Vec<_> = names.iter().map(|n| etere_dsp::ism::gen::make(n, &mut rng).expect("gen")).collect();
    let total: f64 = frames.iter().map(|f| f.secs + 0.1).sum::<f64>() + 0.2;
    let mut sc = Scene::new(RATE, total);
    let mut t = 0.1;
    for (k, f) in frames.iter().enumerate() {
        let amp = synth::amplitude_for(18.0, 10.0, f.bw_hz.max(20e3), RATE);
        etere_dsp::ism::gen::place(&mut sc, f, t, -500e3 + 130e3 * k as f64, amp);
        t += f.secs + 0.1;
    }
    let iq = sc.to_iq(10.0, &mut rng);
    let key = |v: &[BurstReport]| -> Vec<String> {
        v.iter().flat_map(|b| b.messages.iter().map(|m| format!("{:.6} {:.0} {} {} {:?} {}", m.time, m.freq_hz, m.protocol, m.id, m.fields, m.validation))).collect()
    };
    let a = key(&run(&iq, 262_144));
    for f in &frames {
        assert!(a.iter().any(|m| m.contains(f.protocol) && m.contains(&f.id)), "{} {} not in {a:#?}", f.protocol, f.id);
    }
    assert_eq!(a.len(), frames.len(), "{a:#?}");
    assert_eq!(a, key(&run(&iq, 100_000)));
    assert_eq!(a, key(&run(&iq, 4096)));
}

/// Two minutes of noise: no message.
#[test]
fn noise_gives_no_messages() {
    let mut rng = Rng(99);
    let mut rx = IsmReceiver::new(IsmConfig::new(RATE, 868.3e6));
    let mut out = Vec::new();
    for _ in 0..60 {
        let sc = Scene::new(RATE, 1.0);
        rx.process_iq(&sc.to_iq(10.0, &mut rng), &mut out);
    }
    rx.flush(&mut out);
    let m: Vec<_> = out.iter().flat_map(|b| b.messages.iter()).collect();
    assert!(m.is_empty(), "{m:?}");
}

/// One burst carrying several CC1101-format frames back to back: every frame
/// is a message; two frames that differ only after the bytes shown are two
/// messages, a true repeat is one ("sent 2 times").
#[test]
fn back_to_back_cc1101_frames_are_all_kept() {
    let frame = |tail: u8| {
        let mut d = vec![12u8, 0x11, 0x22, 0x33, 0x44, 0x55, 0x66, 0x77, 0x88, 0x99, 0xA0, 0xB0, tail];
        let c = etere_dsp::ism::proto::crc16(&d, 0x8005, 0xFFFF);
        d.extend(c.to_be_bytes());
        d
    };
    let mut bits: Vec<u8> = (0..32).map(|i| (i % 2) as u8).collect();
    for tail in [0x01u8, 0x02, 0x01] {
        bits.extend(bits_of("D391D391", 32));
        for b in frame(tail) {
            bits.extend((0..8).rev().map(|k| (b >> k) & 1));
        }
        bits.extend((0..16).map(|i| (i % 2) as u8));
    }
    let mut sc = Scene::new(RATE, 0.3);
    let amp = synth::amplitude_for(20.0, 10.0, 100e3, RATE);
    sc.fsk(0.08, 250e3, 25e3, 38_400.0, amp, &bits);
    let out = run(&sc.to_iq(10.0, &mut Rng(21)), 65_536);
    let m: Vec<_> = out.iter().flat_map(|b| b.messages.iter()).collect();
    assert_eq!(m.len(), 2, "{m:?}");
    assert!(m.iter().all(|x| x.protocol == etere_dsp::ism::proto::cc1101::NAME));
    assert_eq!(m.iter().filter(|x| x.validation.contains("sent 2 times")).count(), 1, "{m:?}");
    assert_eq!(m.iter().map(|x| x.raw[12]).collect::<std::collections::BTreeSet<_>>().len(), 2);
}
