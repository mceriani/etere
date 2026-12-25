//! Classifier evaluation: confusion matrix versus SNR on synthetic signals.
//!
//! `cargo run -p etere-dsp --release --example classify_eval [rate_msps] [seeds] [verbose]`
//!
//! SNR is the signal power over the noise in a nominal bandwidth per class
//! (WFM 180 kHz, NFM 11 kHz, AM 5.4 kHz, SSB 2.4 kHz, digital 1.35 x symbol rate).
//! Each run uses the streaming classifier (1 s of active signal needed) and
//! gives up after 4 s of signal ("none" column).

use etere_dsp::classify::{Classifier, ClassifierState, SignalKind};
use etere_dsp::synth::{
    generate_digital, generate_modulated, power_for_snr, Audio, DigitalKind, DigitalSpec, ModulatedSpec, Modulation,
};

#[derive(Clone, Copy, Debug)]
enum Class {
    Wfm,
    Nfm,
    Am,
    Usb,
    Lsb,
    Tetra,
    Psk9600,
    Psk24000,
    Carrier,
    Noise,
}

const CLASSES: [Class; 10] = [Class::Wfm, Class::Nfm, Class::Am, Class::Usb, Class::Lsb, Class::Tetra, Class::Psk9600, Class::Psk24000, Class::Carrier, Class::Noise];
const KINDS: [SignalKind; 10] = [
    SignalKind::Wfm,
    SignalKind::Nfm,
    SignalKind::Am,
    SignalKind::Usb,
    SignalKind::Lsb,
    SignalKind::Tetra,
    SignalKind::Digital,
    SignalKind::Carrier,
    SignalKind::Unknown,
    SignalKind::NoSignal,
];
const NOISE: f64 = 0.05;

fn signal(c: Class, fs: f64, snr: f64, seed: u64, hw_offset: f64, mistune: f64) -> (Vec<i8>, f64) {
    let n = (fs * 4.2) as usize;
    let vfo = hw_offset;
    let carrier = hw_offset + mistune;
    let m = |modulation, audio, bw: f64| {
        let s = ModulatedSpec {
            sample_rate: fs,
            offset_hz: carrier,
            power: power_for_snr(NOISE, fs, bw, snr),
            modulation,
            audio,
            noise_rms: NOISE,
            seed,
        };
        generate_modulated(&s, n)
    };
    let d = |kind, rate: f64| {
        let s = DigitalSpec {
            sample_rate: fs,
            offset_hz: carrier,
            power: power_for_snr(NOISE, fs, 1.35 * rate, snr),
            kind,
            symbol_rate: rate,
            rolloff: 0.35,
            noise_rms: NOISE,
            seed,
        };
        generate_digital(&s, n)
    };
    let iq = match c {
        Class::Wfm => m(Modulation::Fm { deviation_hz: 75_000.0 }, Audio::Programme, 180_000.0),
        Class::Nfm => m(Modulation::Fm { deviation_hz: 2_500.0 }, Audio::Speech, 11_000.0),
        Class::Am => m(Modulation::Am { depth: 0.8 }, Audio::Speech, 5_400.0),
        Class::Usb => m(Modulation::Usb, Audio::Speech, 2_400.0),
        Class::Lsb => m(Modulation::Lsb, Audio::Speech, 2_400.0),
        Class::Tetra => d(DigitalKind::Pi4Dqpsk, 18_000.0),
        Class::Psk9600 => d(DigitalKind::Qpsk, 9_600.0),
        Class::Psk24000 => d(DigitalKind::Qpsk, 24_000.0),
        Class::Carrier => m(Modulation::None, Audio::Speech, 1_000.0),
        Class::Noise => m(Modulation::None, Audio::Speech, 1e-12),
    };
    (iq, vfo)
}

fn run(iq: &[i8], fs: u32, vfo: f64) -> Option<etere_dsp::classify::Classification> {
    let mut c = Classifier::new(fs, vfo, None);
    for b in iq.chunks(262_144) {
        if let ClassifierState::Done(r) = c.push(b) {
            return Some(r);
        }
    }
    None
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let fs: u32 = args.get(1).and_then(|v| v.parse::<f64>().ok()).map(|v| (v * 1e6) as u32).unwrap_or(8_000_000);
    let seeds: u64 = args.get(2).and_then(|v| v.parse().ok()).unwrap_or(4);
    let verbose = args.get(3).is_some_and(|v| v == "v");
    let only: Option<String> = args.get(4).cloned();
    let snrs = [30.0, 20.0, 15.0, 12.0, 10.0, 8.0, 6.0, 4.0];
    println!("classifier evaluation at {} MS/s, {seeds} seeds per cell, noise rms {NOISE}", fs as f64 / 1e6);
    print!("{:>9} {:>5}", "class", "SNR");
    for k in KINDS {
        print!(" {:>8}", format!("{k:?}"));
    }
    println!(" {:>6}", "none");
    for c in CLASSES {
        if only.as_ref().is_some_and(|o| !o.split(',').any(|n| n == format!("{c:?}"))) {
            continue;
        }
        let cell_snrs: &[f64] = if matches!(c, Class::Noise) { &[0.0] } else { &snrs };
        for &snr in cell_snrs {
            let mut counts = [0usize; KINDS.len() + 1];
            for seed in 0..seeds {
                let hw = [1_234_567.0, -2_500_000.0, 333_000.0, -777_777.0][seed as usize % 4];
                let mistune = match c {
                    Class::Usb | Class::Lsb => 0.0,
                    _ => [0.0, 1_500.0, -2_200.0, 700.0][seed as usize % 4],
                };
                let (iq, vfo) = signal(c, fs as f64, snr, seed + 1, hw, mistune);
                let r = if matches!(c, Class::Noise) {
                    // Noise: 4 s streaming (must not finish), counted as its quick verdict.
                    assert!(run(&iq, fs, vfo).is_none(), "streaming classifier finished on noise");
                    let mut q = Classifier::quick(fs, vfo, None, 0.25);
                    let mut out = None;
                    for b in iq.chunks(262_144) {
                        if let ClassifierState::Done(r) = q.push(b) {
                            out = Some(r);
                            break;
                        }
                    }
                    out
                } else {
                    run(&iq, fs, vfo)
                };
                match r {
                    Some(r) => {
                        let i = KINDS.iter().position(|&k| k == r.kind).unwrap_or(KINDS.len());
                        counts[i] += 1;
                        if verbose {
                            println!("    {c:?} {snr} seed {seed}: {:?} conf {:.2} centre {:?} f {:?}", r.kind, r.confidence, r.centre_offset_hz.map(|v| v - mistune), r.features);
                        }
                    }
                    None => counts[KINDS.len()] += 1,
                }
            }
            print!("{:>9} {:>5}", format!("{c:?}"), snr);
            for v in counts {
                print!(" {v:>8}");
            }
            println!();
        }
    }
}
