//! What a receiver gain step (Auto's gain visits) does to the AM audio
//! level after the AM normalisation: the level 30-50 ms and 300-340 ms
//! after the step against the level before it. Decides whether AM visits
//! can be heard through a short fade (within +-2 dB after 30 ms) or must
//! stay muted.

use etere_dsp::synth::{generate, Modulation, SignalSpec};
use etere_dsp::{Mode, Receiver, AUDIO_RATE};

const FS: u32 = 2_000_000;
const OFFSET: f64 = 200_000.0;

fn segment(amplitude: f64, noise: f64, secs: f64) -> Vec<i8> {
    let s = SignalSpec {
        sample_rate: FS as f64,
        offset_hz: OFFSET,
        amplitude,
        modulation: Modulation::Am { depth: 0.6 },
        tone_hz: 1_000.0,
        noise_rms: noise,
        seed: 7,
    };
    generate(&s, (FS as f64 * secs) as usize)
}

fn rms(a: &[f32]) -> f64 {
    (a.iter().map(|&x| (x as f64).powi(2)).sum::<f64>() / a.len().max(1) as f64).sqrt()
}

/// (dB after 30-50 ms, dB after 300-340 ms) against before the step.
fn step(amplitude: f64, noise: f64, step_db: f64) -> (f64, f64) {
    let g = 10f64.powf(step_db / 20.0);
    let mut iq = segment(amplitude, noise, 1.5);
    iq.extend(segment(amplitude * g, noise * g, 0.6));
    let mut rx = Receiver::new(FS);
    rx.set_mode(Mode::Am);
    rx.set_bandwidth(8_330.0);
    rx.set_offset(OFFSET);
    let mut audio = Vec::new();
    for b in iq.chunks(65_536) {
        rx.process(b, &mut audio);
    }
    let at = |s: f64| (s * AUDIO_RATE) as usize;
    let before = rms(&audio[at(1.42)..at(1.48)]);
    let early = rms(&audio[at(1.53)..at(1.55)]);
    let late = rms(&audio[at(1.80)..at(1.84)]);
    (20.0 * (early / before).log10(), 20.0 * (late / before).log10())
}

#[test]
fn am_level_after_a_gain_step() {
    let mut strong_within = true;
    for (name, amp, noise) in [("strong (S/N ~30 dB)", 0.3, 0.003), ("weak (S/N ~10 dB)", 0.05, 0.01)] {
        for db in [-12.0, -6.0, -3.0, 3.0, 6.0, 12.0] {
            let (e, l) = step(amp, noise, db);
            println!("AM {name}, step {db:+.0} dB: after 30-50 ms {e:+.1} dB, after 300-340 ms {l:+.1} dB");
            if amp > 0.1 && db.abs() <= 6.0 {
                strong_within &= e.abs() <= 2.0;
            }
        }
    }
    println!("strong, steps up to 6 dB within +-2 dB after 30 ms: {strong_within}");
}
