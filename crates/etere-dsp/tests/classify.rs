use etere_dsp::classify::{Classification, Classifier, ClassifierState, SignalKind};
use etere_dsp::synth::{
    generate_digital, generate_modulated, power_for_snr, Audio, DigitalKind, DigitalSpec, ModulatedSpec, Modulation,
};
use etere_dsp::{Complex32, Mode};

const NOISE: f64 = 0.05;

#[derive(Clone, Copy, Debug)]
enum Sig {
    Wfm,
    Nfm,
    Am,
    Usb,
    Lsb,
    Carrier,
    Tetra,
    Qpsk(f64),
    Noise,
}

fn make(sig: Sig, fs: f64, snr: f64, carrier: f64, seconds: f64, seed: u64) -> Vec<i8> {
    let n = (fs * seconds) as usize;
    let m = |modulation, audio, bw: f64| {
        generate_modulated(
            &ModulatedSpec {
                sample_rate: fs,
                offset_hz: carrier,
                power: power_for_snr(NOISE, fs, bw, snr),
                modulation,
                audio,
                noise_rms: NOISE,
                seed,
            },
            n,
        )
    };
    let d = |kind, rate: f64| {
        generate_digital(
            &DigitalSpec {
                sample_rate: fs,
                offset_hz: carrier,
                power: power_for_snr(NOISE, fs, 1.35 * rate, snr),
                kind,
                symbol_rate: rate,
                rolloff: 0.35,
                noise_rms: NOISE,
                seed,
            },
            n,
        )
    };
    match sig {
        Sig::Wfm => m(Modulation::Fm { deviation_hz: 75_000.0 }, Audio::Programme, 180_000.0),
        Sig::Nfm => m(Modulation::Fm { deviation_hz: 2_500.0 }, Audio::Speech, 11_000.0),
        Sig::Am => m(Modulation::Am { depth: 0.8 }, Audio::Speech, 5_400.0),
        Sig::Usb => m(Modulation::Usb, Audio::Speech, 2_400.0),
        Sig::Lsb => m(Modulation::Lsb, Audio::Speech, 2_400.0),
        Sig::Carrier => m(Modulation::None, Audio::Speech, 1_000.0),
        Sig::Tetra => d(DigitalKind::Pi4Dqpsk, 18_000.0),
        Sig::Qpsk(r) => d(DigitalKind::Qpsk, r),
        Sig::Noise => generate_modulated(
            &ModulatedSpec { sample_rate: fs, power: 0.0, noise_rms: NOISE, seed, ..ModulatedSpec::default() },
            n,
        ),
    }
}

fn feed(c: &mut Classifier, iq: &[i8]) -> Option<Classification> {
    for b in iq.chunks(262_144) {
        if let ClassifierState::Done(r) = c.push(b) {
            return Some(r);
        }
    }
    None
}

fn classify(sig: Sig, fs: u32, snr: f64, vfo: f64, carrier: f64, seed: u64, hint: Option<Mode>) -> Option<Classification> {
    let iq = make(sig, fs as f64, snr, carrier, 3.0, seed);
    let mut c = Classifier::new(fs, vfo, hint);
    let r = feed(&mut c, &iq);
    if r.is_none() {
        println!("{sig:?} seed {seed}: no result; last rejected {:?}", c.debug_last_rejected());
    }
    r
}

fn expect(sig: Sig) -> SignalKind {
    match sig {
        Sig::Wfm => SignalKind::Wfm,
        Sig::Nfm => SignalKind::Nfm,
        Sig::Am => SignalKind::Am,
        Sig::Usb => SignalKind::Usb,
        Sig::Lsb => SignalKind::Lsb,
        Sig::Carrier => SignalKind::Carrier,
        Sig::Tetra => SignalKind::Tetra,
        Sig::Qpsk(_) => SignalKind::Digital,
        Sig::Noise => SignalKind::NoSignal,
    }
}

fn check_modes(fs: u32, seeds: &[u64]) {
    for &seed in seeds {
        for (i, sig) in [Sig::Wfm, Sig::Nfm, Sig::Am, Sig::Usb, Sig::Lsb].into_iter().enumerate() {
            let vfo = [1_234_567.0, -2_345_678.0, 456_789.0][(seed as usize + i) % 3];
            let r = classify(sig, fs, 15.0, vfo, vfo, seed, None).unwrap_or_else(|| panic!("{sig:?} seed {seed}: no result"));
            println!("{fs} {sig:?} seed {seed}: {:?} conf {:.2} snr {:.1}", r.kind, r.confidence, r.snr_db);
            assert_eq!(r.kind, expect(sig), "{sig:?} seed {seed} @ {fs}: {r:?}");
            assert_eq!(r.mode, expect(sig).mode());
            assert!(!r.decided_by_hint);
        }
    }
}

#[test]
fn five_modes_at_8_msps_snr_15() {
    check_modes(8_000_000, &[1, 2, 3]);
}

#[test]
fn five_modes_at_20_msps_snr_15() {
    check_modes(20_000_000, &[4]);
}

#[test]
fn tetra_recognised_and_quick_mode() {
    for seed in 1..=3 {
        let r = classify(Sig::Tetra, 8_000_000, 15.0, -1_500_000.0, -1_500_000.0, seed, Some(Mode::Nfm)).unwrap();
        println!("TETRA seed {seed}: {:?} conf {:.2} rate {:?} line {:.1} dB", r.kind, r.confidence, r.features.symbol_rate_hz, r.features.symbol_line_db);
        assert_eq!(r.kind, SignalKind::Tetra);
        assert_eq!(r.mode, None, "no listening mode for TETRA");
        assert!((r.features.symbol_rate_hz.unwrap() - 18_000.0).abs() < 100.0);
    }
    // Quick 0.25 s dwell on a continuous carrier.
    let iq = make(Sig::Tetra, 8_000_000.0, 20.0, 300_000.0, 0.5, 9);
    let mut q = Classifier::quick(8_000_000, 300_000.0, None, 0.25);
    let r = feed(&mut q, &iq).expect("quick mode must finish within its dwell");
    println!("quick TETRA: {:?} conf {:.2} after {:.2} s", r.kind, r.confidence, q.signal_time_s());
    assert_eq!(r.kind, SignalKind::Tetra);
    assert!(q.signal_time_s() < 0.4);
}

#[test]
fn other_symbol_rates_are_digital_not_tetra() {
    for (rate, seed) in [(9_600.0, 1), (24_000.0, 2)] {
        let r = classify(Sig::Qpsk(rate), 8_000_000, 20.0, 0.0, 0.0, seed, None).unwrap();
        println!("QPSK {rate}: {:?} rate {:?} line {:.1}", r.kind, r.features.symbol_rate_hz, r.features.symbol_line_db);
        assert_eq!(r.kind, SignalKind::Digital);
        assert!((r.features.symbol_rate_hz.unwrap() as f64 - rate).abs() < 100.0);
    }
}

#[test]
fn analog_voice_makes_no_symbol_rate_claim() {
    for seed in 1..=3 {
        for sig in [Sig::Nfm, Sig::Am, Sig::Usb, Sig::Lsb, Sig::Wfm] {
            let r = classify(sig, 8_000_000, 25.0, 0.0, 0.0, seed, None).unwrap();
            assert!(!r.kind.is_digital(), "{sig:?} seed {seed} labelled {:?}", r.kind);
        }
    }
}

#[test]
fn unmodulated_carrier_uses_hint_and_says_so() {
    // Second correction round: the streaming classifier no longer reports a
    // bare carrier (it is not a transmission starting; it keeps waiting), so
    // a continuous carrier is classified on request with the quick mode.
    let iq = make(Sig::Carrier, 8_000_000.0, 30.0, 100_350.0, 0.5, 1);
    let mut q = Classifier::quick(8_000_000, 100_000.0, Some(Mode::Am), 0.25);
    let r = feed(&mut q, &iq).unwrap();
    assert_eq!(r.kind, SignalKind::Carrier);
    assert_eq!(r.mode, Some(Mode::Am));
    assert!(r.decided_by_hint);
    assert!((r.centre_offset_hz.unwrap() - 350.0).abs() < 20.0, "{r:?}");
    let iq = make(Sig::Carrier, 8_000_000.0, 30.0, 100_000.0, 0.5, 2);
    let r = feed(&mut Classifier::quick(8_000_000, 100_000.0, None, 0.25), &iq).unwrap();
    assert_eq!(r.mode, None);
    assert!(!r.decided_by_hint);
    // Streaming: never finishes on a bare carrier.
    let iq = make(Sig::Carrier, 8_000_000.0, 30.0, 100_000.0, 4.0, 3);
    assert!(feed(&mut Classifier::new(8_000_000, 100_000.0, None), &iq).is_none());
}

#[test]
fn noise_never_finishes_and_quick_mode_says_no_signal() {
    let iq = make(Sig::Noise, 8_000_000.0, 0.0, 0.0, 4.0, 5);
    let mut c = Classifier::new(8_000_000, 0.0, Some(Mode::Nfm));
    assert!(feed(&mut c, &iq).is_none());
    assert!(matches!(c.state(), ClassifierState::Waiting { .. }), "{:?}", c.state());
    let mut q = Classifier::quick(8_000_000, 0.0, Some(Mode::Nfm), 0.25);
    let r = feed(&mut q, &iq).unwrap();
    assert_eq!(r.kind, SignalKind::NoSignal);
    assert!(r.decided_by_hint && r.mode == Some(Mode::Nfm));
}

/// Fast Gaussian-ish complex noise at the wide baseband (sum of 4 uniforms).
struct FastNoise(u64);
impl FastNoise {
    fn u(&mut self) -> f32 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        (self.0 >> 40) as f32 / (1u64 << 24) as f32 - 0.5
    }
    fn g(&mut self) -> f32 {
        (self.u() + self.u() + self.u() + self.u()) * 1.732
    }
}

#[test]
fn twenty_minutes_of_noise_with_impulses_never_finishes() {
    // Wide baseband directly (500 kHz), so 20 minutes of signal time is cheap.
    let mut c = Classifier::new(500_000, 0.0, None);
    let rate = c.wide_rate();
    let mut nz = FastNoise(0x9e37_79b9_7f4a_7c15);
    let block = 50_000;
    let mut buf = vec![Complex32::new(0.0, 0.0); block];
    let blocks = (20.0 * 60.0 * rate / block as f64) as usize;
    let mut max_progress = 0.0f32;
    for b in 0..blocks {
        for v in buf.iter_mut() {
            *v = Complex32::new(nz.g() * 0.01, nz.g() * 0.01);
        }
        if b % 20 == 0 {
            // A single strong impulse every 2 s.
            for v in buf[100..104].iter_mut() {
                *v = Complex32::new(0.9, -0.9);
            }
        }
        match c.push_wide_baseband(&buf) {
            ClassifierState::Done(r) => panic!("finished on noise after {:.0} s: {r:?}", c.signal_time_s()),
            ClassifierState::Collecting { progress, .. } => max_progress = max_progress.max(progress),
            ClassifierState::Waiting { .. } => {}
        }
    }
    println!("{:.0} s of noise: never done, max progress {max_progress:.2}", c.signal_time_s());
    assert!(c.signal_time_s() > 1_150.0);
}

#[test]
fn bursts_separated_by_long_gaps_accumulate() {
    let fs = 2_000_000.0;
    for (sig, expected) in [(Sig::Am, SignalKind::Am), (Sig::Nfm, SignalKind::Nfm)] {
        let mut c = Classifier::new(fs as u32, 50_000.0, None);
        let mut done_at = None;
        for burst in 0..5u64 {
            let gap = make(Sig::Noise, fs, 0.0, 0.0, 3.0, 100 + burst);
            assert!(feed(&mut c, &gap).is_none(), "finished during a gap");
            let on = make(sig, fs, 15.0, 50_000.0, 0.4, burst + 1);
            if let Some(r) = feed(&mut c, &on) {
                done_at = Some((burst, r));
                break;
            }
            println!("{sig:?} after burst {burst}: {:?}", c.state());
        }
        let (burst, r) = done_at.expect("never finished");
        println!("{sig:?}: done during burst {burst}: {:?} conf {:.2} {:?}", r.kind, r.confidence, r.features);
        assert!(burst >= 2, "1 s of signal cannot be ready before the third 0.4 s burst");
        assert_eq!(r.kind, expected);
    }
}

#[test]
fn signal_present_from_the_start() {
    // No idle period to learn the floor from.
    let iq = make(Sig::Nfm, 8_000_000.0, 20.0, -600_000.0, 1.6, 21);
    let r = feed(&mut Classifier::new(8_000_000, -600_000.0, None), &iq).expect("no result");
    assert_eq!(r.kind, SignalKind::Nfm);
}

#[test]
fn mistuned_vfo_is_recentred() {
    for (sig, mistune, tol) in [(Sig::Am, 3_100.0, 30.0), (Sig::Am, -4_200.0, 30.0), (Sig::Nfm, 2_700.0, 250.0), (Sig::Nfm, -3_500.0, 250.0)] {
        let vfo = 700_000.0;
        let r = classify(sig, 8_000_000, 20.0, vfo, vfo + mistune, 3, None).unwrap();
        let c = r.centre_offset_hz.unwrap();
        println!("{sig:?} mistuned {mistune}: correction {c:.1}");
        assert_eq!(r.kind, expect(sig));
        assert!((c - mistune).abs() < tol, "{sig:?}: correction {c} for {mistune}");
    }
}

// ---------------------------------------------------------------------------
// Correction round (board findings).
// ---------------------------------------------------------------------------

use etere_dsp::synth::{generate_mixture, Part};

fn quick(iq: &[i8], fs: u32, vfo: f64, dwell: f64) -> Classification {
    let mut q = Classifier::quick(fs, vfo, None, dwell);
    feed(&mut q, iq).expect("quick mode must finish")
}

/// Item 5: NFM modulated by a steady tone is a comb of lines with a constant
/// envelope, not a carrier.
#[test]
fn tonal_fm_is_nfm_not_carrier() {
    let fs = 8_000_000.0;
    for (tone, dev, seed) in [(700.0, 2_500.0, 1), (1_000.0, 5_000.0, 2), (1_750.0, 3_000.0, 3)] {
        let iq = generate_modulated(
            &ModulatedSpec {
                sample_rate: fs,
                offset_hz: 250_000.0,
                power: power_for_snr(NOISE, fs, 11_000.0, 20.0),
                modulation: Modulation::Fm { deviation_hz: dev },
                audio: Audio::Tone { hz: tone },
                noise_rms: NOISE,
                seed,
            },
            (fs * 2.0) as usize,
        );
        let r = feed(&mut Classifier::new(fs as u32, 250_000.0, None), &iq).expect("no result");
        println!("FM tone {tone} Hz dev {dev}: {:?} conf {:.2} occ {:.0} centre {:?}", r.kind, r.confidence, r.occupied_bw_hz, r.centre_offset_hz);
        assert_eq!(r.kind, SignalKind::Nfm, "{r:?}");
        assert!(r.centre_offset_hz.unwrap().abs() < 60.0, "{r:?}");
        assert!(r.occupied_bw_hz > 2.0 * dev as f32);
    }
}

#[test]
fn tonal_am_is_am() {
    let fs = 8_000_000.0;
    let iq = generate_modulated(
        &ModulatedSpec {
            sample_rate: fs,
            offset_hz: -400_000.0,
            power: power_for_snr(NOISE, fs, 5_400.0, 20.0),
            modulation: Modulation::Am { depth: 0.5 },
            audio: Audio::Tone { hz: 1_000.0 },
            noise_rms: NOISE,
            seed: 4,
        },
        (fs * 2.0) as usize,
    );
    let r = feed(&mut Classifier::new(fs as u32, -400_000.0, None), &iq).expect("no result");
    println!("AM tone: {:?} conf {:.2} centre {:?}", r.kind, r.confidence, r.centre_offset_hz);
    assert_eq!(r.kind, SignalKind::Am, "{r:?}");
}

fn tetra(fs: f64, off: f64, snr: f64, seed: u64) -> Part {
    let mut d = DigitalSpec::tetra(fs, off, power_for_snr(NOISE, fs, 24_300.0, snr), 0.0, seed);
    d.noise_rms = 0.0;
    Part::Digital(d)
}

/// Item 4: a weak TETRA carrier between two stronger ones on the 25 kHz
/// raster (the board's 385.77 MHz case came back "Wfm, confidence 0.01").
#[test]
fn weak_tetra_between_strong_neighbours_is_not_analog() {
    let fs = 8_000_000.0;
    let vfo = 600_000.0;
    for (snr, seed) in [(12.0, 1), (15.0, 2), (25.0, 3)] {
        let parts = [tetra(fs, vfo, snr, seed), tetra(fs, vfo - 25_000.0, 35.0, seed + 10), tetra(fs, vfo + 25_000.0, 30.0, seed + 20)];
        let iq = generate_mixture(fs, &parts, NOISE, seed, (fs * 0.4) as usize);
        let r = quick(&iq, fs as u32, vfo, 0.25);
        println!("weak TETRA {snr} dB between neighbours: {:?} conf {:.2} occ {:.0} rate {:?} line {:.1}", r.kind, r.confidence, r.occupied_bw_hz, r.features.symbol_rate_hz, r.features.symbol_line_db);
        assert!(matches!(r.kind, SignalKind::Tetra | SignalKind::Unknown), "{r:?}");
        assert!(r.occupied_bw_hz < 30_000.0, "neighbours merged: {r:?}");
    }
}

/// Item 4: a dwell between broadcast stations sees the flank of one of them
/// (the board returned "Nfm 0.99, 30.7 kHz" at 88.30 MHz).
#[test]
fn flank_of_a_broadcast_station_is_not_nfm() {
    let fs = 8_000_000.0;
    let vfo = 1_000_000.0;
    for (offset, seed) in [(110_000.0, 1), (-100_000.0, 2), (95_000.0, 3)] {
        let wfm = ModulatedSpec {
            sample_rate: fs,
            offset_hz: vfo + offset,
            power: power_for_snr(NOISE, fs, 180_000.0, 30.0),
            modulation: Modulation::Fm { deviation_hz: 75_000.0 },
            audio: Audio::Programme,
            noise_rms: 0.0,
            seed,
        };
        let iq = generate_mixture(fs, &[Part::Modulated(wfm)], NOISE, seed, (fs * 0.4) as usize);
        let r = quick(&iq, fs as u32, vfo, 0.25);
        println!("WFM flank at {offset}: {:?} conf {:.2} centre {:?} occ {:.0}", r.kind, r.confidence, r.centre_offset_hz, r.occupied_bw_hz);
        match r.kind {
            SignalKind::Wfm => assert!((r.centre_offset_hz.unwrap() - offset).abs() < 15_000.0, "{r:?}"),
            SignalKind::Unknown | SignalKind::NoSignal => {}
            k => panic!("flank of a WFM station labelled {k:?}: {r:?}"),
        }
    }
}

/// Item 4: a weak broadcast station whose skirts are under the noise.
#[test]
fn weak_broadcast_station_is_not_confident_nfm() {
    let fs = 8_000_000.0;
    for (snr, seed) in [(3.0, 1), (5.0, 2), (8.0, 3)] {
        let wfm = ModulatedSpec {
            sample_rate: fs,
            offset_hz: 0.0,
            power: power_for_snr(NOISE, fs, 180_000.0, snr),
            modulation: Modulation::Fm { deviation_hz: 75_000.0 },
            audio: Audio::Programme,
            noise_rms: 0.0,
            seed,
        };
        let iq = generate_mixture(fs, &[Part::Modulated(wfm)], NOISE, seed, (fs * 0.4) as usize);
        let r = quick(&iq, fs as u32, 0.0, 0.25);
        println!("weak WFM {snr} dB: {:?} conf {:.2} occ {:.0}", r.kind, r.confidence, r.occupied_bw_hz);
        assert!(!(r.kind == SignalKind::Nfm && r.confidence > 0.5), "{r:?}");
        assert!(!matches!(r.kind, SignalKind::Am | SignalKind::Usb | SignalKind::Lsb), "{r:?}");
    }
}

/// Item 4: analog verdicts with near-zero confidence become Unknown.
#[test]
fn no_analog_verdict_below_the_unknown_threshold() {
    use etere_dsp::classify::UNKNOWN_BELOW;
    let fs = 8_000_000.0;
    for (sig, snr) in [(Sig::Nfm, 3.0), (Sig::Am, 4.0), (Sig::Usb, 2.0), (Sig::Wfm, 2.0), (Sig::Tetra, 3.0)] {
        for seed in 1..=2 {
            let iq = make(sig, fs, snr, 0.0, 0.4, seed);
            let r = quick(&iq, fs as u32, 0.0, 0.3);
            if r.kind.mode().is_some() {
                assert!(r.confidence >= UNKNOWN_BELOW, "{sig:?} {snr} dB: {r:?}");
            }
        }
    }
}

/// Item 6: the noise density is reported even when the signal was there from
/// the start, estimated from the spectrum beside it.
#[test]
fn noise_density_reported_with_signal_from_the_start() {
    let fs = 8_000_000.0;
    // Complex noise power 2*sigma^2 spread over fs.
    let expected = 10.0 * (2.0 * NOISE * NOISE / fs).log10();
    for sig in [Sig::Nfm, Sig::Am, Sig::Tetra] {
        let iq = make(sig, fs, 25.0, 200_000.0, 1.6, 7);
        let mut c = Classifier::new(fs as u32, 200_000.0, None);
        let mut live = None;
        let mut result = None;
        for b in iq.chunks(262_144) {
            match c.push(b) {
                ClassifierState::Collecting { noise_dbfs_per_hz, .. } => live = noise_dbfs_per_hz,
                ClassifierState::Done(r) => {
                    result = Some(r);
                    break;
                }
                ClassifierState::Waiting { .. } => {}
            }
        }
        let r = result.expect("no result");
        let n = r.noise_dbfs_per_hz.expect("no noise estimate");
        println!("{sig:?}: noise {n:.2} dBFS/Hz (live {live:?}), expected {expected:.2}");
        assert!((n as f64 - expected).abs() < 1.0, "{sig:?}: {n} vs {expected}");
        assert!((live.expect("no live estimate") as f64 - expected).abs() < 2.0);
    }
}

// ---------------------------------------------------------------------------
// Second correction round.
// ---------------------------------------------------------------------------

/// Item 4: a dwell 3 kHz below a stereo broadcast station in a quiet passage
/// (board: 89.197 MHz came back USB 0.67).
#[test]
fn dwell_beside_a_broadcast_station_is_not_ssb() {
    let fs = 8_000_000.0;
    let station = 1_200_000.0;
    for (dvfo, quiet, seed) in [(-3_000.0, 0.9, 1), (-3_000.0, 0.5, 2), (-19_000.0, 0.9, 3), (25_000.0, 0.7, 4), (-60_000.0, 0.8, 5)] {
        let s = ModulatedSpec {
            sample_rate: fs,
            offset_hz: station,
            power: power_for_snr(NOISE, fs, 180_000.0, 35.0),
            modulation: Modulation::Fm { deviation_hz: 75_000.0 },
            audio: Audio::Broadcast { quiet_fraction: quiet },
            noise_rms: 0.0,
            seed,
        };
        let iq = generate_mixture(fs, &[Part::Modulated(s)], NOISE, seed, (fs * 0.4) as usize);
        for plausible in [false, true] {
            let mut q = Classifier::quick(fs as u32, station + dvfo, None, 0.25);
            if plausible {
                q.set_plausible(&[SignalKind::Wfm]);
            }
            let r = feed(&mut q, &iq).unwrap();
            println!("VFO {dvfo:+} from station, quiet {quiet}, plausible-set {plausible}: {:?} conf {:.2} runner-up {:?} centre {:?}", r.kind, r.confidence, r.runner_up, r.centre_offset_hz);
            assert!(!matches!(r.kind, SignalKind::Usb | SignalKind::Lsb | SignalKind::Am), "{r:?}");
            if r.kind == SignalKind::Wfm {
                assert!((r.centre_offset_hz.unwrap() + dvfo).abs() < 2_000.0, "WFM centred off the carrier: {r:?}");
            }
        }
    }
}

/// Item 4: a dwell between TETRA carriers (board: 390.9229 MHz came back LSB).
#[test]
fn dwell_between_tetra_carriers_is_not_ssb() {
    let fs = 8_000_000.0;
    let vfo = 700_000.0;
    for (lo_off, hi_off, seed) in [(-10_400.0, 14_600.0, 1), (-12_500.0, 12_500.0, 2), (-14_000.0, 11_000.0, 3)] {
        let parts = [tetra(fs, vfo + lo_off, 30.0, seed), tetra(fs, vfo + hi_off, 22.0, seed + 5)];
        let iq = generate_mixture(fs, &parts, NOISE, seed, (fs * 0.4) as usize);
        let r = quick(&iq, fs as u32, vfo, 0.25);
        println!("VFO between TETRA at {lo_off:+}/{hi_off:+}: {:?} conf {:.2} runner-up {:?}", r.kind, r.confidence, r.runner_up);
        assert!(!matches!(r.kind, SignalKind::Usb | SignalKind::Lsb), "{r:?}");
    }
}

/// Item 4: genuine SSB stays SSB (with nothing strong beside it), and an
/// implausible weak verdict becomes Unknown.
#[test]
fn ssb_still_recognised_and_plausible_set_applies() {
    let fs = 8_000_000.0;
    for (sig, kind) in [(Sig::Usb, SignalKind::Usb), (Sig::Lsb, SignalKind::Lsb)] {
        let iq = make(sig, fs, 15.0, -300_000.0, 3.0, 4);
        let r = feed(&mut Classifier::new(fs as u32, -300_000.0, None), &iq).unwrap();
        assert_eq!(r.kind, kind);
        // In a band where SSB is not plausible, a weak SSB-looking verdict is Unknown.
        let iq = make(sig, fs, 6.0, -300_000.0, 3.0, 5);
        let mut c = Classifier::new(fs as u32, -300_000.0, None);
        c.set_plausible(&[SignalKind::Nfm, SignalKind::Tetra]);
        if let Some(r) = feed(&mut c, &iq) {
            println!("{sig:?} at 6 dB, SSB not plausible: {:?} conf {:.2} runner-up {:?}", r.kind, r.confidence, r.runner_up);
            assert!(r.kind == SignalKind::Unknown || r.confidence >= 0.9, "{r:?}");
        }
    }
}

/// Item 5: a steady internal line 10.5 kHz from the VFO on an 8.33 kHz
/// channel (board: 122.1 MHz toggled Waiting/Collecting for 20 s). With the
/// channel width the classifier stays waiting, then classifies an AM burst.
#[test]
fn steady_line_beside_the_channel_does_not_trigger() {
    let fs = 2_000_000.0;
    let vfo = 300_000.0;
    let line = |seconds: f64, seed: u64| {
        let s = ModulatedSpec {
            sample_rate: fs,
            offset_hz: vfo + 10_500.0,
            power: power_for_snr(NOISE, fs, 1_000.0, 20.0),
            modulation: Modulation::None,
            audio: Audio::Speech,
            noise_rms: 0.0,
            seed,
        };
        generate_mixture(fs, &[Part::Modulated(s)], NOISE, seed, (fs * seconds) as usize)
    };
    for (label, width) in [("default window", None), ("8.33 kHz channel", Some(8_330.0))] {
        let mut c = Classifier::new(fs as u32, vfo, None);
        if let Some(w) = width {
            c.set_channel_width(w);
        }
        let mut toggles = 0;
        let mut was_collecting = false;
        let mut done = None;
        for k in 0..10 {
            let iq = line(2.0, 10 + k);
            for b in iq.chunks(65_536) {
                let st = c.push(b);
                let coll = matches!(st, ClassifierState::Collecting { .. });
                if coll != was_collecting {
                    toggles += 1;
                    was_collecting = coll;
                }
                if let ClassifierState::Done(r) = st {
                    done = Some(r);
                }
            }
        }
        println!("{label}: 20 s of a steady line 10.5 kHz away: {toggles} state changes, done: {:?}", done.map(|r| r.kind));
        assert!(done.is_none(), "{label}: finished on a steady line");
        if width.is_some() {
            assert_eq!(toggles, 0, "{label}");
            // Then an AM transmission on the channel (with the line still there).
            let am = ModulatedSpec {
                sample_rate: fs,
                offset_hz: vfo,
                power: power_for_snr(NOISE, fs, 5_400.0, 18.0),
                modulation: Modulation::Am { depth: 0.8 },
                audio: Audio::Speech,
                noise_rms: 0.0,
                seed: 77,
            };
            let ln = ModulatedSpec { offset_hz: vfo + 10_500.0, power: power_for_snr(NOISE, fs, 1_000.0, 20.0), modulation: Modulation::None, ..am };
            let iq = generate_mixture(fs, &[Part::Modulated(am), Part::Modulated(ln)], NOISE, 78, (fs * 2.0) as usize);
            let r = feed(&mut c, &iq).expect("AM burst not classified");
            println!("  then AM on the channel: {:?} conf {:.2}", r.kind, r.confidence);
            assert_eq!(r.kind, SignalKind::Am);
        } else {
            // Without the channel width, a line present from the start is
            // collected at most a few times, then masked: no endless toggling.
            assert!(toggles <= 6, "{label}: {toggles} toggles");
        }
    }
}

/// Round 6 (synthetic, always runs): a weak narrow FM signal with a strong
/// residual carrier (speech, 1.5 kHz deviation) never comes out as SSB or AM
/// with confidence >= 0.5, at 8 and 12.5 MS/s, with the VFO near the centre or
/// 1.39 MHz from it, streaming and quick. Weak means Unknown or NFM.
#[test]
fn weak_narrow_fm_never_flips_to_ssb_or_am() {
    use etere_dsp::synth::{generate_mixture, Audio, Modulation, ModulatedSpec, Part};
    let mut bad = Vec::new();
    for rate in [8e6, 12.5e6] {
        for vfo in [-250_000.0, -1_388_684.0] {
            for snr_db in [4.0, 7.0, 10.0] {
                for seed in 1..=2u64 {
                    for quick in [false, true] {
                        let sigma = 2.0 / 128.0;
                        let p = 2.0 * sigma * sigma * 12_500.0 / rate * 10f64.powf(snr_db / 10.0);
                        let part = Part::Modulated(ModulatedSpec {
                            sample_rate: rate,
                            offset_hz: vfo,
                            power: p,
                            modulation: Modulation::Fm { deviation_hz: 1_500.0 },
                            audio: Audio::Speech,
                            noise_rms: 0.0,
                            seed,
                        });
                        let secs = if quick { 0.6 } else { 2.2 };
                        let iq = generate_mixture(rate, &[part], sigma, seed + 40, (secs * rate) as usize);
                        let mut c = if quick { Classifier::quick(rate as u32, vfo, None, 0.5) } else { Classifier::new(rate as u32, vfo, None) };
                        if let Some(r) = feed(&mut c, &iq) {
                            if matches!(r.kind, SignalKind::Usb | SignalKind::Lsb | SignalKind::Am) && r.confidence >= 0.5 {
                                bad.push(format!("{rate} {vfo} {snr_db} dB seed {seed} quick {quick}: {:?} {:.2} m {:.3} cf {:.2}", r.kind, r.confidence, r.features.envelope_mod_index, r.features.carrier_fraction));
                            }
                        }
                    }
                }
            }
        }
    }
    assert!(bad.is_empty(), "{bad:#?}");
}
