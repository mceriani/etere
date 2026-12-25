//! RTTY decoder on synthetic signals (invented text only).

use etere_dsp::cw::synth::{align, Rng};
use etere_dsp::rtty::synth::{codes, half_bits, random_text, Fsk};
use etere_dsp::rtty::{RttyDecoder, Status};
use etere_dsp::Complex32;

const FS: f64 = 4000.0;

fn run(gen: &mut Fsk, block: usize) -> (String, RttyDecoder) {
    let mut dec = RttyDecoder::new(FS, 0.0, 300.0, false);
    let mut buf = Vec::new();
    let mut out = String::new();
    while gen.fill(&mut buf, block) {
        dec.process(&buf, &mut out);
    }
    (out, dec)
}

fn accuracy(sent: &str, got: &str) -> f64 {
    let a: Vec<char> = sent.chars().filter(|c| !c.is_whitespace()).collect();
    let b: Vec<char> = got.chars().filter(|c| !c.is_whitespace()).collect();
    let (_, right) = align(&a, &b);
    right.iter().filter(|&&r| r).count() as f64 / a.len() as f64
}

#[test]
fn reads_both_formats_and_measures_them() {
    for (k, &(baud, shift, stop)) in [(45.45, 170.0, 1.5), (50.0, 450.0, 1.5), (75.0, 850.0, 1.0), (100.0, 425.0, 2.0)].iter().enumerate() {
        let mut rng = Rng(10 + k as u64);
        let text = random_text(&mut rng, 300);
        let mut gen = Fsk::new(half_bits(&codes(&text), stop, 10), FS, baud, 20.0 - shift / 2.0, 20.0 + shift / 2.0, Some(16.0), 3 + k as u64);
        let (got, dec) = run(&mut gen, 4096);
        let acc = accuracy(&text, &got);
        assert!(acc > 0.97, "{baud} Bd: {acc} {got:?}");
        match dec.status() {
            Status::Reading(a) | Status::TooWeak(a) => {
                assert_eq!(a.baud, baud);
                assert!((a.shift() - shift).abs() < 10.0, "shift {}", a.shift());
            }
            s => panic!("{baud} Bd: {s:?}"),
        }
        let sb = dec.stop_bits().expect("stop bits");
        assert!((sb - stop).abs() < 0.25, "{baud} Bd: stop {sb}");
    }
}

#[test]
fn noise_and_a_single_tone_show_nothing() {
    let mut dec = RttyDecoder::new(FS, 0.0, 300.0, false);
    let mut rng = Rng(5);
    let mut out = String::new();
    let mut buf = Vec::with_capacity(4000);
    for s in 0..120 {
        buf.clear();
        for i in 0..4000 {
            let (a, b) = rng.gauss();
            // A keyed tone (Morse-like on/off) at +100 Hz in the second minute.
            let t = s as f64 + i as f64 / FS;
            let on = s >= 60 && ((t * 8.0) as i64 % 3 != 0);
            let ph = 2.0 * std::f64::consts::PI * 100.0 * t;
            let k = if on { 0.1 } else { 0.0 };
            buf.push(Complex32::new((a * 0.01 + k * ph.cos()) as f32, (b * 0.01 + k * ph.sin()) as f32));
        }
        dec.process(&buf, &mut out);
    }
    assert!(out.chars().all(char::is_whitespace), "{out:?}");
    assert!(matches!(dec.status(), Status::Nothing), "{:?}", dec.status());
}

#[test]
fn reverse_polarity_option_reads_an_inverted_signal() {
    let mut rng = Rng(21);
    let text = random_text(&mut rng, 200);
    // Mark on the lower tone: swap the tones.
    let mut gen = Fsk::new(half_bits(&codes(&text), 1.5, 10), FS, 45.45, 85.0, -85.0, Some(16.0), 4);
    let mut dec = RttyDecoder::new(FS, 0.0, 300.0, true);
    let mut buf = Vec::new();
    let mut out = String::new();
    while gen.fill(&mut buf, 1000) {
        dec.process(&buf, &mut out);
    }
    assert!(accuracy(&text, &out) > 0.97, "{out:?}");
}

#[test]
fn output_does_not_depend_on_block_size() {
    let mut rng = Rng(8);
    let text = random_text(&mut rng, 120);
    let half = half_bits(&codes(&text), 1.5, 10);
    let mut a = Fsk::new(half.clone(), FS, 45.45, -85.0, 85.0, Some(12.0), 9);
    let mut b = Fsk::new(half.clone(), FS, 45.45, -85.0, 85.0, Some(12.0), 9);
    let mut c = Fsk::new(half, FS, 45.45, -85.0, 85.0, Some(12.0), 9);
    let (x, _) = run(&mut a, 1);
    let (y, _) = run(&mut b, 37);
    let (z, _) = run(&mut c, 1 << 20);
    assert_eq!(x, y);
    assert_eq!(x, z);
}
