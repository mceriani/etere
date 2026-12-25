//! Morse decoder on synthetic signals (invented text and call signs only).

use etere_dsp::cw::synth::{align, keying, random_text, signs, KeyedTone, Rng};
use etere_dsp::cw::{CwDecoder, Spotter, DEFAULT_WINDOW_HZ};
use etere_dsp::Complex32;

const FS: f64 = 4000.0;

fn run(seg: Vec<(bool, f64)>, snr: Option<f64>, tone: f64, seed: u64, block: usize) -> (String, CwDecoder) {
    let mut gen = KeyedTone::new(seg, FS, tone, snr, seed);
    let mut dec = CwDecoder::new(FS, 0.0, DEFAULT_WINDOW_HZ);
    let mut buf = Vec::new();
    let mut out = String::new();
    while gen.fill(&mut buf, block) {
        dec.process(&buf, &mut out);
    }
    dec.flush(&mut out);
    (out, dec)
}

fn accuracy(sent: &str, got: &str) -> f64 {
    let a = signs(sent);
    let b = signs(got);
    let (_, right) = align(&a, &b);
    right.iter().filter(|&&r| r).count() as f64 / a.len() as f64
}

#[test]
fn clean_message_reads_with_word_spaces() {
    let text = "CQ CQ DE N0CALL N0CALL K = TEST 5NN 123 ? / + CQ DE N0CALL";
    let mut rng = Rng(1);
    let seg = keying(text, &|_| 25.0, 0.0, &mut rng);
    let (got, dec) = run(seg, Some(25.0), 120.0, 2, 4096);
    assert!(got.contains("DE N0CALL N0CALL K = TEST 5NN 123 ? / + CQ DE N0CALL"), "got {got:?}");
    let st = dec.current().expect("channel");
    assert!((st.wpm_shown - 25.0).abs() < 2.5, "wpm {}", st.wpm_shown);
    assert!((st.freq_hz - 120.0).abs() < 8.0, "freq {}", st.freq_hz);
    assert!((st.snr_shown - 25.0).abs() < 3.0, "snr {}", st.snr_shown);
}

#[test]
fn unknown_pattern_is_a_marker_not_a_guess() {
    // "..--" is no sign: it must come out as the marker.
    let text = "TEST TEST PARIS PARIS TEST";
    let mut rng = Rng(3);
    let mut seg = keying(text, &|_| 20.0, 0.0, &mut rng);
    let unit = 0.06;
    seg.pop();
    for (i, d) in [1.0, 1.0, 3.0, 3.0].iter().enumerate() {
        seg.push((false, if i == 0 { 7.0 * unit } else { unit }));
        seg.push((true, d * unit));
    }
    seg.push((false, 7.0 * unit));
    let more = keying("PARIS TEST", &|_| 20.0, 0.0, &mut rng);
    seg.extend(more.into_iter().skip(1));
    let (got, _) = run(seg, Some(25.0), -80.0, 4, 1000);
    assert!(got.contains("TEST * PARIS"), "got {got:?}");
}

#[test]
fn hand_keying_and_speeds_read_right() {
    for (k, &wpm) in [10.0, 18.0, 30.0, 42.0].iter().enumerate() {
        let mut rng = Rng(100 + k as u64);
        let text = random_text(&mut rng, 200);
        let seg = keying(&text, &|_| wpm, 0.15, &mut rng);
        let (got, _) = run(seg, Some(15.0), 200.0 - 100.0 * k as f64, 7 + k as u64, 4096);
        let acc = accuracy(&text, &got);
        assert!(acc > 0.95, "{wpm} wpm: {acc}");
    }
}

#[test]
fn output_does_not_depend_on_block_size() {
    let mut rng = Rng(9);
    let text = random_text(&mut rng, 80);
    let seg = keying(&text, &|_| 22.0, 0.05, &mut rng);
    let (a, _) = run(seg.clone(), Some(14.0), 50.0, 11, 1);
    let (b, _) = run(seg.clone(), Some(14.0), 50.0, 11, 37);
    let (c, _) = run(seg, Some(14.0), 50.0, 11, 100_000);
    assert_eq!(a, b);
    assert_eq!(a, c);
}

#[test]
fn noise_carrier_and_fsk_stay_silent() {
    // 120 s of noise.
    let mut dec = CwDecoder::new(FS, 0.0, DEFAULT_WINDOW_HZ);
    let mut rng = Rng(42);
    let mut out = String::new();
    let mut buf = Vec::with_capacity(4000);
    for _ in 0..120 {
        buf.clear();
        for _ in 0..4000 {
            let (a, b) = rng.gauss();
            buf.push(Complex32::new(a as f32 * 0.01, b as f32 * 0.01));
        }
        dec.process(&buf, &mut out);
    }
    dec.flush(&mut out);
    assert!(signs(&out).is_empty(), "noise: {out:?}");

    // Steady carrier with noise.
    let seg = vec![(false, 0.2), (true, 60.0), (false, 0.2)];
    let (got, _) = run(seg, Some(15.0), 100.0, 5, 4096);
    assert!(signs(&got).is_empty(), "carrier: {got:?}");

    // FSK at 45.45 Bd / 170 Hz: two tones keyed in opposition.
    let mut dec = CwDecoder::new(FS, 0.0, DEFAULT_WINDOW_HZ);
    let mut out = String::new();
    let mut rng = Rng(77);
    let bit = (FS / 45.45) as usize;
    let mut phase = 0.0f64;
    for _ in 0..(60.0 * 45.45) as usize {
        let mark = rng.below(2) == 1;
        let f = if mark { 85.0 } else { -85.0 };
        buf.clear();
        for _ in 0..bit {
            phase += 2.0 * std::f64::consts::PI * f / FS;
            let (a, b) = rng.gauss();
            buf.push(Complex32::new((0.1 * phase.cos() + a * 0.05) as f32, (0.1 * phase.sin() + b * 0.05) as f32));
        }
        dec.process(&buf, &mut out);
    }
    dec.flush(&mut out);
    assert!(signs(&out).is_empty(), "fsk: {out:?}");
}

#[test]
fn spotter_finds_the_keyed_tone_beside_a_carrier() {
    let mut rng = Rng(5);
    let text = random_text(&mut rng, 60);
    let seg = keying(&text, &|_| 20.0, 0.0, &mut rng);
    let mut gen = KeyedTone::new(seg, FS, -210.0, Some(15.0), 6);
    let mut sp = Spotter::new(FS, -400.0, 400.0);
    let mut buf = Vec::new();
    let mut t = 0.0;
    while gen.fill(&mut buf, 4000) {
        // Add a steady carrier at +150 Hz.
        for (i, v) in buf.iter_mut().enumerate() {
            let ph = 2.0 * std::f64::consts::PI * 150.0 * (t + i as f64 / FS);
            *v += Complex32::new((0.2 * ph.cos()) as f32, (0.2 * ph.sin()) as f32);
        }
        t += buf.len() as f64 / FS;
        sp.process(&buf);
    }
    let s = sp.spots();
    assert_eq!(s.len(), 1, "{s:?}");
    assert!((s[0].offset_hz + 210.0).abs() < 8.0, "{s:?}");
}
