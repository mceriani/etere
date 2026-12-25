//! Width changes while the audio runs (round 6, width follower): no click,
//! and for NFM no change of loudness with the width.

use etere_dsp::synth::{analyze_tone, generate_modulated, power_for_snr, Audio, ModulatedSpec, Modulation};
use etere_dsp::{Mode, Receiver, AUDIO_RATE};

const FS: f64 = 2_000_000.0;
const OFFSET: f64 = 300_000.0;
const NOISE: f64 = 0.01;

fn signal(m: Modulation, audio: Audio, secs: f64, seed: u64) -> Vec<i8> {
    let s = ModulatedSpec {
        sample_rate: FS,
        offset_hz: OFFSET,
        power: power_for_snr(NOISE, FS, 12_500.0, 30.0),
        modulation: m,
        audio,
        noise_rms: NOISE,
        seed,
    };
    generate_modulated(&s, (FS * secs) as usize)
}

/// Demodulates `iq`, changing the width at the given times (s); returns the
/// audio and the audio sample index of each change.
fn render(mode: Mode, iq: &[i8], w0: f32, steps: &[(f64, f32)]) -> (Vec<f32>, Vec<usize>) {
    let mut rx = Receiver::new(FS as u32);
    rx.set_mode(mode);
    rx.set_offset(OFFSET);
    rx.set_bandwidth(w0);
    let mut audio = Vec::new();
    let mut marks = Vec::new();
    let block = 4_096usize; // 1 ms
    let mut next = 0;
    for (k, b) in iq.chunks(block).enumerate() {
        let t = (k * block / 2) as f64 / FS;
        while next < steps.len() && t >= steps[next].0 {
            rx.set_bandwidth(steps[next].1);
            marks.push(audio.len());
            next += 1;
        }
        rx.process(b, &mut audio);
    }
    (audio, marks)
}

fn max_step(a: &[f32], from: usize, to: usize) -> f32 {
    (from.max(1)..to.min(a.len())).map(|i| (a[i] - a[i - 1]).abs()).fold(0.0, f32::max)
}

/// The largest sample-to-sample step within 20 ms of each change is within
/// twice the largest in the surrounding second.
fn assert_click_free(label: &str, a: &[f32], marks: &[usize]) {
    let sr = AUDIO_RATE as usize;
    let w = sr / 50;
    for &i in marks {
        let at = max_step(a, i, i + w);
        let around = max_step(a, i.saturating_sub(sr / 2), i).max(max_step(a, i + w, i + sr / 2));
        println!("{label}: change at {:.3} s: step {at:.4} vs {around:.4}", i as f64 / sr as f64);
        assert!(at <= 2.0 * around, "{label}: step {at} at the change vs {around} around it");
    }
}

fn rms_db(a: &[f32]) -> f64 {
    10.0 * (a.iter().map(|v| (*v as f64).powi(2)).sum::<f64>() / a.len() as f64).log10()
}

fn tone_at(a: &[f32], from_s: f64) -> (f64, f32, f64) {
    let t = &a[(from_s * AUDIO_RATE) as usize..];
    let peak = t.iter().fold(0f32, |m, v| m.max(v.abs()));
    (rms_db(t), peak, analyze_tone(t, AUDIO_RATE).snr_db)
}

/// The NFM level does not follow the width; the audio gain follows the
/// station's deviation instead: a 2.5 kHz station keeps the default level, a
/// 5 kHz station is turned down within its first seconds and is then as clean
/// as the 2.5 kHz one, and a narrow station after a wide one (carrier gap
/// between) is back at full level.
#[test]
fn nfm_level_does_not_follow_the_width() {
    let tone = Audio::Tone { hz: 1_000.0 };
    let narrow = signal(Modulation::Fm { deviation_hz: 2_500.0 }, tone, 3.0, 3);
    let mut base = None;
    for w in [10_000.0, 12_500.0, 15_000.0] {
        let (a, _) = render(Mode::Nfm, &narrow, w, &[]);
        let early = tone_at(&a[..(0.6 * AUDIO_RATE) as usize], 0.2);
        let late = tone_at(&a, 1.5);
        println!("NFM 2500 Hz at {w}: first 0.6 s {:.2} dBFS, after 1.5 s {:.2} dBFS, peak {:.3}, SNR {:.1} dB", early.0, late.0, late.1, late.2);
        assert!((late.0 - early.0).abs() < 0.2, "2.5 kHz station level moved: {early:?} -> {late:?}");
        let b = *base.get_or_insert(late.0);
        assert!((late.0 - b).abs() < 0.2, "level follows the width: {} vs {b}", late.0);
    }
    let (a25, _) = render(Mode::Nfm, &narrow, 12_500.0, &[]);
    let (_, _, snr25) = tone_at(&a25, 1.5);
    let wide = signal(Modulation::Fm { deviation_hz: 5_000.0 }, tone, 3.0, 4);
    for w in [12_500.0, 15_000.0, 20_000.0] {
        let (a, _) = render(Mode::Nfm, &wide, w, &[]);
        let (rms, peak, snr) = tone_at(&a, 1.5);
        println!("NFM 5000 Hz at {w}: after 1.5 s {rms:.2} dBFS, peak {peak:.3}, SNR {snr:.1} dB (2.5 kHz station: {snr25:.1} dB)");
        assert!(peak < 1.0, "hard clip");
        if w >= 15_000.0 {
            // (12.5 kHz is too narrow for 5 kHz deviation: Carson 12 kHz, flat to 11.25.)
            assert!(snr >= snr25 - 2.0, "5 kHz station not clean: {snr:.1} vs {snr25:.1} dB");
        }
    }
    // Wide speech, then 1.5 s without carrier, then the narrow station.
    let mut iq = signal(Modulation::Fm { deviation_hz: 5_000.0 }, Audio::Speech, 3.0, 8);
    let gap = ModulatedSpec { sample_rate: FS, offset_hz: OFFSET, power: 0.0, modulation: Modulation::None, audio: tone, noise_rms: NOISE, seed: 9 };
    iq.extend(generate_modulated(&gap, (FS * 1.5) as usize));
    iq.extend(signal(Modulation::Fm { deviation_hz: 2_500.0 }, tone, 3.0, 10));
    let (a, _) = render(Mode::Nfm, &iq, 15_000.0, &[]);
    let (rms, _, _) = tone_at(&a, 4.5 + 1.0);
    let (alone, _, _) = tone_at(&a25, 1.0);
    println!("narrow after wide: {rms:.2} dBFS, alone {alone:.2} dBFS");
    assert!((rms - alone).abs() < 0.2, "narrow station left quiet: {rms:.2} vs {alone:.2}");
    // The gain moving on wide speech: no step larger than speech steps.
    let sr = AUDIO_RATE as usize;
    let steps = |f: usize, t: usize| (f.max(1)..t.min(a.len())).map(|i| (a[i] - a[i - 1]).abs()).fold(0f32, f32::max);
    let during = steps(sr / 2, 2 * sr);
    let later = steps(2 * sr, 3 * sr);
    println!("wide speech: largest step while the gain settles {during:.4}, afterwards {later:.4}");
    assert!(during <= 2.0 * later, "gain change audible as a step");
}

#[test]
fn width_changes_are_click_free() {
    let fm = signal(Modulation::Fm { deviation_hz: 2_500.0 }, Audio::Speech, 3.0, 5);
    let steps = [(0.8, 12_000.0), (1.4, 14_500.0), (2.0, 10_000.0)];
    let (a, marks) = render(Mode::Nfm, &fm, 10_000.0, &steps);
    assert_click_free("NFM", &a, &marks);
    let am = signal(Modulation::Am { depth: 0.8 }, Audio::Speech, 3.0, 6);
    let steps = [(0.8, 8_330.0), (1.6, 10_000.0), (2.2, 6_000.0)];
    let (a, marks) = render(Mode::Am, &am, 6_000.0, &steps);
    assert_click_free("AM", &a, &marks);
    // No carrier-step mute: the 20 ms after a change are not silenced.
    let sr = AUDIO_RATE as usize;
    for &i in &marks {
        let after = rms_db(&a[i..i + sr / 50]);
        let before = rms_db(&a[i - sr / 10..i]);
        assert!(after > before - 10.0, "AM muted after a change: {after:.1} vs {before:.1} dB");
    }
    let usb = signal(Modulation::Usb, Audio::Speech, 3.0, 7);
    let steps = [(0.8, 2_400.0), (1.6, 3_000.0)];
    let (a, marks) = render(Mode::Usb, &usb, 2_700.0, &steps);
    assert_click_free("USB", &a, &marks);
}
