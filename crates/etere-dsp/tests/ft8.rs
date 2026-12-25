//! FT8 decoder on synthetic slots at the slice rate (invented call signs
//! only). The full chain from an i8 recording through the DDC is measured
//! by `etere --ft8-test --synth`.

use etere_dsp::ft8::message::{pack_free_text, pack_nonstandard, pack_standard, pack_telemetry};
use etere_dsp::ft8::synth::{Modulator, Transmission};
use etere_dsp::ft8::{self, Ft8Decode, Ft8Receiver};
use etere_dsp::sonde::synth::Rng;
use etere_dsp::Complex32;
const RATE: f64 = 5_000.0;
const CENTRE: f64 = 1_500.0;
const BASE: f64 = 1_797_000_000.0;

struct Sent {
    slot: i64,
    payload: u128,
    audio: f64,
    dt: f64,
}

fn messages() -> Vec<u128> {
    vec![
        pack_standard("CQ Q1ABC JN45").unwrap(),
        pack_standard("Q2XYZ Q1ABC -12").unwrap(),
        pack_standard("Q1ABC Q2XYZ R-07").unwrap(),
        pack_standard("Q2XYZ Q1ABC RR73").unwrap(),
        pack_standard("CQ DX Q3K/R IO91").unwrap(),
        pack_standard("Q4AB/P Q5CDE 73").unwrap(),
        pack_free_text("TNX QSO 73").unwrap(),
        pack_telemetry("0123456789ABCDEF01").unwrap(),
        pack_nonstandard("", "QX9/Q1ABC", false, 0, true).unwrap(),
        pack_nonstandard("Q2XYZ", "QX9/Q1ABC", true, 2, false).unwrap(),
    ]
}

/// Slice samples of `slots` slots (stream starts 2.5 s before the first
/// slot) with the given signals and white noise of power 1.
fn make_stream(slots: usize, snr_db: f64, dt_span: f64, drift: f64, seed: u64) -> (Vec<Complex32>, Vec<Sent>) {
    let mut rng = Rng(seed);
    let n = ((2.5 + 15.0 * slots as f64 + 3.0) * RATE) as usize;
    let mut x: Vec<Complex32> = (0..n)
        .map(|_| {
            let (a, b) = rng.gauss();
            Complex32::new((a * 0.5f64.sqrt()) as f32, (b * 0.5f64.sqrt()) as f32)
        })
        .collect();
    let amp = (10f64.powf(snr_db / 10.0) * 2500.0 / RATE).sqrt();
    let m = Modulator::new(RATE);
    let msgs = messages();
    let mut sent = Vec::new();
    for s in 0..slots {
        for (i, &p) in msgs.iter().enumerate() {
            let audio = 250.0 + 280.0 * i as f64 + rng.uniform() * 40.0;
            let dt = (rng.uniform() - 0.5) * 2.0 * dt_span;
            let start = 2.5 + 15.0 * s as f64 + ft8::START_S + dt;
            let d = if drift == 0.0 { 0.0 } else if i % 2 == 0 { drift } else { -drift };
            let tx = Transmission { tones: ft8::tones(p), freq_hz: audio - CENTRE, start_s: start, amp, drift_hz: d, phase: rng.uniform() * 6.0 };
            m.add(&mut x, 0.0, &tx);
            sent.push(Sent { slot: BASE as i64 + 15 * s as i64, payload: p, audio, dt });
        }
    }
    (x, sent)
}

fn decode(x: &[Complex32], chunk: usize) -> Vec<Ft8Decode> {
    let mut rx = Ft8Receiver::new(RATE, BASE - 2.5, CENTRE);
    let mut out = Vec::new();
    for c in x.chunks(chunk) {
        rx.process(c, &mut out);
    }
    rx.flush(&mut out);
    out
}

fn check(sent: &[Sent], got: &[Ft8Decode]) -> usize {
    for d in got {
        assert!(sent.iter().any(|s| s.slot == d.slot_unix && s.payload == d.payload), "message not sent: {}", d.message.text);
    }
    sent.iter()
        .filter(|s| got.iter().any(|d| d.slot_unix == s.slot && d.payload == s.payload && (d.freq_hz - s.audio).abs() < 1.5 && (d.dt_s - s.dt).abs() < 0.04))
        .count()
}

#[test]
fn every_message_type_decodes_at_minus_14_db() {
    let (x, sent) = make_stream(2, -14.0, 0.5, 0.0, 11);
    let got = decode(&x, 4096);
    assert_eq!(check(&sent, &got), sent.len(), "{:?}", got.iter().map(|d| d.message.text.clone()).collect::<Vec<_>>());
    // Hashed call learned from the plain i3 = 4 message of the same run,
    // and from the standard message "Q2XYZ Q1ABC -12".
    assert!(got.iter().any(|d| d.message.text == "QX9/Q1ABC <Q2XYZ> RR73"));
    assert!(got.iter().any(|d| d.message.text == "TNX QSO 73"));
    assert!(got.iter().any(|d| d.message.text == "telemetry 0123456789ABCDEF01"));
    // Signal-to-noise estimate within 2 dB.
    let mean = got.iter().map(|d| d.snr_db).sum::<f64>() / got.len() as f64;
    assert!((mean + 14.0).abs() < 2.0, "mean snr {mean}");
}

#[test]
fn time_offsets_of_two_seconds_and_drift_decode() {
    let (x, sent) = make_stream(2, -12.0, 2.0, 1.0, 12);
    let got = decode(&x, 777);
    let ok = sent.iter()
        .filter(|s| got.iter().any(|d| d.slot_unix == s.slot && d.payload == s.payload))
        .count();
    assert_eq!(ok, sent.len());
}

#[test]
fn chunk_size_does_not_change_the_result() {
    let (x, _) = make_stream(1, -15.0, 0.5, 0.0, 13);
    let a: Vec<u128> = decode(&x, 100_000).iter().map(|d| d.payload).collect();
    let b: Vec<u128> = decode(&x, 333).iter().map(|d| d.payload).collect();
    assert_eq!(a, b);
    assert!(a.len() >= 8);
}

#[test]
fn noise_gives_no_message() {
    let (x, _) = make_stream(30, -100.0, 0.0, 0.0, 14);
    assert!(decode(&x, 5000).is_empty());
}
