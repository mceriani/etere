//! The scan's hint of the 300 Bd telemetry modem in snapshot-long pieces of
//! audio, and what a hinted snapshot is worth. Made-up frames only.

use etere_dsp::ident::{Ident, Snap, Tally};
use etere_dsp::snapshot::{Snapshotter, Target, SNAPSHOT_S};
use etere_dsp::synth::{self, generate_mixture, generate_modulated, noise_rms_for_snr, power_for_snr, Audio, Fsk4Frames, Fsk4Spec, ModulatedSpec, Modulation};
use etere_dsp::tlm300::synth::{frame, Burst, Gen};
use etere_dsp::tlm300::{channel_hint, Hint, Pair};
use etere_dsp::tones::synth::{transmit, Part, Tx};
use etere_dsp::tones::tables::SelcallStandard;
use etere_dsp::{Complex32, Mode};

/// The snapshots' baseband rate at 20 MS/s.
const FS: f64 = 500_000.0;
const N: usize = (FS * SNAPSHOT_S) as usize;

/// A transmission of 0.7 s (0.3 s of mark, a frame of 12 octets) with noise
/// at `snr_db` in 12.5 kHz, and optionally a CTCSS tone.
fn telemetry(pair: Pair, ctcss: Option<f64>, snr_db: f64, seed: u64) -> Vec<Complex32> {
    let mut g = Gen::new(FS, seed);
    g.burst(&Burst { pair, octets: frame(0x16, [0x5A, 0xC3], 0x21, &[0x10, 0x20, 0x30, 0x44, 0x55]), lead_s: 0.3, tail_s: 0.02 });
    if let Some(hz) = ctcss {
        g.under(hz, 500.0);
    }
    g.fm(900.0, Some(snr_db))
}

/// Consecutive snapshots of `x`, one every `step_s`.
fn snapshots(x: &[Complex32], step_s: f64) -> Vec<&[Complex32]> {
    x.windows(N).step_by((step_s * FS) as usize).collect()
}

fn target(id: u32) -> Target {
    Target { id, freq_hz: 0.0, width_hz: 6_000.0, hint: Some(Mode::Nfm), channel_hz: 12_500.0, plausible: vec![] }
}

#[test]
fn hint_on_telemetry_with_and_without_ctcss_and_at_low_level() {
    for pair in Pair::BOTH {
        for ctcss in [None, Some(88.5), Some(203.5)] {
            for snr in [30.0, 15.0, 10.0] {
                let x = telemetry(pair, ctcss, snr, 3);
                let got: Vec<Hint> = snapshots(&x, 0.05).iter().map(|s| channel_hint(s, FS)).collect();
                let modem = got.iter().filter(|&&h| h == Hint::Modem).count();
                assert!(got.len() >= 8 && !got.contains(&Hint::None), "{pair:?} CTCSS {ctcss:?} {snr} dB: {got:?}");
                // Every snapshot is kept from the speech meter; most ask for
                // a listening, at the threshold of the scan still half.
                let least = if snr > 10.0 { 2 * got.len() / 3 } else { got.len() / 2 };
                assert!(modem >= least, "{pair:?} CTCSS {ctcss:?} {snr} dB: {got:?}");
            }
        }
    }
}

#[test]
fn no_hint_on_speech_calls_dmr_and_noise() {
    let iq = |v: Vec<i8>| -> Vec<Complex32> { v.chunks(2).map(|p| Complex32::new(p[0] as f32 / 128.0, p[1] as f32 / 128.0)).collect() };
    let tx = |parts: &[Part], secs: f64, snr: f64, seed: u64| {
        let mut t = Tx::new(FS, secs);
        (t.snr_db, t.seed, t.lead_s, t.tail_s, t.offset_hz) = (Some(snr), seed, 0.05, 0.05, 600.0);
        transmit(&t, parts)
    };
    let call = |standard, symbols: &str, period_s| Part::Selcall { standard, symbols: symbols.into(), start_s: 0.05, period_s, dev: 2_000.0 };
    let mut scenes: Vec<(String, Vec<Complex32>)> = Vec::new();
    for snr in [25.0, 12.0] {
        for seed in 1..=4 {
            scenes.push((format!("speech {snr} dB"), tx(&[Part::Speech { peak_dev: 2_500.0 }], 3.0, snr, seed)));
            scenes.push((format!("speech and CTCSS {snr} dB"), tx(&[Part::Speech { peak_dev: 2_500.0 }, Part::Ctcss { hz: 123.0, dev: 500.0, reverse_s: 0.0 }], 3.0, snr, seed)));
        }
        scenes.push((format!("DTMF {snr} dB"), tx(&[Part::Dtmf { keys: "0123456789ABCD*#".into(), start_s: 0.05, on_s: 0.12, off_s: 0.06, dev: 1_500.0 }], 3.0, snr, 5)));
        // Every digit after every other: the tones near 1270 Hz included.
        for (k, digits) in ["01234567890", "13579024680", "22446688002", "9876543210E"].iter().enumerate() {
            for (standard, period) in [(SelcallStandard::Zvei1, 0.070), (SelcallStandard::Zvei2, 0.070), (SelcallStandard::Ccir1, 0.100)] {
                scenes.push((format!("{standard:?} {digits} {snr} dB"), tx(&[call(standard, digits, period)], 1.4, snr, 6 + k as u64)));
            }
        }
        let p = 0.05;
        for (name, f) in [("DMR repeater", Fsk4Frames::DmrBs { cc: 3 }), ("DMR handheld", Fsk4Frames::DmrMs { cc: 9 })] {
            let part = synth::Part::Fsk4(Fsk4Spec::new(FS, 0.0, p, f, 11));
            scenes.push((format!("{name} {snr} dB"), iq(generate_mixture(FS, &[part], noise_rms_for_snr(p, FS, 12_500.0, snr), 12, 2 * FS as usize))));
        }
    }
    let mut quiet = Gen::new(FS, 21);
    quiet.silence(5.0);
    scenes.push(("noise".into(), quiet.fm(0.0, Some(-30.0))));
    let mut tried = 0;
    for (name, x) in &scenes {
        for s in snapshots(x, 0.03) {
            tried += 1;
            assert_ne!(channel_hint(s, FS), Hint::Modem, "{name}");
        }
    }
    assert!(tried > 2_000, "{tried}");
}

/// AFSK at 1200 baud (APRS) begins with flags: a 2200 Hz tone broken every
/// 8 bits, whose strongest line falls on the high mark.
#[test]
fn no_hint_on_aprs_flags() {
    let mut ph = 0.0f64;
    let mut g = 0.0f64;
    let x: Vec<Complex32> = (0..FS as usize)
        .map(|i| {
            let bit = (i as f64 / FS * 1_200.0) as u64;
            let tone = if bit.is_multiple_of(8) { 1_200.0 } else { 2_200.0 };
            ph += std::f64::consts::TAU * tone / FS;
            g += std::f64::consts::TAU * 2_500.0 * ph.sin() / FS;
            Complex32::new(g.cos() as f32, g.sin() as f32)
        })
        .collect();
    for s in snapshots(&x, 0.01) {
        assert_eq!(channel_hint(s, FS), Hint::None);
    }
}

/// Snapshots of telemetry count as modulation: no speech however many, no
/// symbol rate; and they leave the row's evidence of real speech alone.
#[test]
fn a_hinted_snapshot_is_neither_speech_nor_a_symbol_rate() {
    let mut s = Snapshotter::new(20_000_000);
    assert_eq!(s.output_rate(), FS);
    let mut tally = Tally::default();
    let mut hints = 0;
    for seed in 0..6 {
        for pair in Pair::BOTH {
            let x = telemetry(pair, (seed % 2 == 0).then_some(114.8), 25.0, 40 + seed);
            for w in snapshots(&x, 0.1) {
                let o = s.analyse_baseband(w, &target(1));
                assert_ne!(o.tlm_hint, Hint::None);
                assert_eq!((o.snap.ident, o.snap.extra, o.speech), (Ident::ModulationFm, 0, None), "{o:?}");
                hints += (o.tlm_hint == Hint::Modem) as u32;
                tally.add(o.snap);
            }
        }
    }
    assert!(hints >= 36, "{hints}");
    assert_eq!(s.speech_rows(), 0, "no evidence was collected");
    assert_eq!(tally.settled().map(|t| t.ident), Some(Ident::ModulationFm));
    assert!(!tally.final_type(), "the row stays open: speech may still come");
    // The same row then carries speech.
    let noise = 0.03;
    for seed in 0..8 {
        let spec = ModulatedSpec { sample_rate: FS, power: power_for_snr(noise, FS, 12_500.0, 25.0), modulation: Modulation::Fm { deviation_hz: 2_500.0 }, audio: Audio::Speech, noise_rms: noise, seed: 500 + seed, ..ModulatedSpec::default() };
        let x: Vec<Complex32> = generate_modulated(&spec, N).chunks(2).map(|p| Complex32::new(p[0] as f32 / 128.0, p[1] as f32 / 128.0)).collect();
        tally.add(s.analyse_baseband(&x, &target(1)).snap);
    }
    assert_eq!(tally.settled().map(|t| t.ident), Some(Ident::VoiceFm));
}

/// The name comes from [`Tally::note_telemetry`] alone; it outranks generic
/// verdicts, not measured speech nor a system's sync words.
#[test]
fn telemetry_outranks_generic_verdicts_only() {
    let snap = |ident, confidence, extra| Snap { ident, confidence, extra };
    let settled = |t: &Tally| t.settled().map(|s| s.ident);
    for (s, before) in [
        (snap(Ident::ModulationFm, 95, 0), Ident::ModulationFm),
        (snap(Ident::Digital, 70, 4_440), Ident::Digital),
        (snap(Ident::Unknown, 60, 0), Ident::Unknown),
        (snap(Ident::Carrier, 100, 0), Ident::Carrier),
        (snap(Ident::VoiceSsb, 80, 0), Ident::VoiceSsb),
    ] {
        let mut t = Tally::default();
        for _ in 0..3 {
            t.add(s);
        }
        t.note_tlm_hint();
        assert_eq!(settled(&t), Some(before), "a hint is not a type");
        assert!(t.wants_tlm_listening() && !t.telemetry());
        t.note_telemetry();
        assert_eq!(settled(&t), Some(Ident::Telemetry));
        assert!(!t.wants_tlm_listening() && !Ident::Telemetry.listenable());
        // Still looked at: a DMR repeater may share the channel.
        assert!(!t.final_type());
        t.add(snap(Ident::Dmr, 95, 6));
        assert_eq!((settled(&t), t.final_type(), t.telemetry()), (Some(Ident::Dmr), true, true));
    }
    let mut v = Tally::default();
    v.note_tlm_hint();
    v.add(snap(Ident::VoiceFm, 100, 0));
    assert!(v.wants_tlm_listening(), "a voice row may carry it too");
    v.note_telemetry();
    assert_eq!(settled(&v), Some(Ident::VoiceFm));
    let mut d = Tally::default();
    d.note_tlm_hint();
    d.add(snap(Ident::Dmr, 95, 4));
    assert!(!d.wants_tlm_listening());
    // Both flags survive a merge, whichever tally is kept.
    let mut a = Tally::default();
    a.add(snap(Ident::Unknown, 50, 0));
    a.merge(&{
        let mut o = Tally::default();
        o.note_tlm_hint();
        o.note_telemetry();
        o
    });
    assert!(a.tlm_hint() && a.telemetry());
}
