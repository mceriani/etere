//! Identification snapshots (snapshot channelizer + quick classifier + 4FSK
//! detector) on synthetic mixtures at the scan rate.

use etere_dsp::ident::Ident;
use etere_dsp::snapshot::{Snapshotter, Target, SNAPSHOT_S};
use etere_dsp::synth::{generate_mixture, power_for_snr, Audio, DigitalSpec, Fsk4Frames, Fsk4Spec, ModulatedSpec, Modulation, Part};
use etere_dsp::{Mode, SignalKind};

const FS: f64 = 20_000_000.0;
const NOISE: f64 = 0.03;

struct Case {
    name: &'static str,
    offset: f64,
    width: f64,
    hint: Option<Mode>,
    part: Option<Part>,
    expect: &'static [Ident],
    /// Expected DMR colour code.
    cc: Option<u8>,
}

fn cases(snr: f64, seed: u64) -> Vec<Case> {
    let p = power_for_snr(NOISE, FS, 12_500.0, snr);
    let fsk = |off: f64, frames: Fsk4Frames, start: usize| {
        let mut s = Fsk4Spec::new(FS, off, p, frames, seed);
        s.start_symbol = start;
        Some(Part::Fsk4(s))
    };
    let modulated = |off: f64, m: Modulation| Some(Part::Modulated(ModulatedSpec { sample_rate: FS, offset_hz: off, power: p, modulation: m, audio: Audio::Speech, noise_rms: 0.0, seed: seed + 7 }));
    vec![
        Case { name: "DMR BS", offset: 1_200_000.0, width: 12_500.0, hint: Some(Mode::Nfm), part: fsk(1_200_000.0, Fsk4Frames::DmrBs { cc: 7 }, seed as usize * 37 % 2000), expect: &[Ident::Dmr], cc: Some(7) },
        Case { name: "DMR MS", offset: -2_500_000.0, width: 12_500.0, hint: Some(Mode::Nfm), part: fsk(-2_500_000.0, Fsk4Frames::DmrMs { cc: 3 }, seed as usize * 53 % 3000), expect: &[Ident::Dmr, Ident::Digital], cc: Some(3) },
        Case { name: "dPMR", offset: 3_100_000.0, width: 6_250.0, hint: Some(Mode::Nfm), part: fsk(3_100_000.0, Fsk4Frames::Dpmr, seed as usize * 29 % 1500), expect: &[Ident::Dpmr], cc: None },
        Case { name: "NXDN", offset: -4_000_000.0, width: 6_250.0, hint: Some(Mode::Nfm), part: fsk(-4_000_000.0, Fsk4Frames::Nxdn, seed as usize * 31 % 1500), expect: &[Ident::Nxdn], cc: None },
        Case { name: "NFM speech", offset: 5_300_000.0, width: 12_500.0, hint: Some(Mode::Nfm), part: modulated(5_300_000.0, Modulation::Fm { deviation_hz: 2_500.0 }), expect: &[Ident::ModulationFm], cc: None },
        Case { name: "AM speech", offset: -6_100_000.0, width: 8_000.0, hint: Some(Mode::Am), part: modulated(-6_100_000.0, Modulation::Am { depth: 0.8 }), expect: &[Ident::ModulationAm], cc: None },
        Case { name: "carrier", offset: 7_000_000.0, width: 1_000.0, hint: Some(Mode::Nfm), part: modulated(7_000_000.0, Modulation::None), expect: &[Ident::Carrier], cc: None },
        // pi/4-DQPSK at 18 ksymbols/s without TETRA training sequences: not
        // TETRA (only its synchronisation proves TETRA, see etere_dsp::tetra).
        Case { name: "pi/4-DQPSK without sync", offset: -900_000.0, width: 22_000.0, hint: Some(Mode::Nfm), part: Some(Part::Digital(DigitalSpec::tetra(FS, -900_000.0, power_for_snr(NOISE, FS, 25_000.0, snr), 0.0, seed + 11))), expect: &[Ident::Digital, Ident::Unknown], cc: None },
        Case { name: "noise", offset: -7_700_000.0, width: 12_500.0, hint: Some(Mode::Nfm), part: None, expect: &[Ident::None, Ident::Unknown], cc: None },
    ]
}

// One 0.25 s snapshot never holds the 1 s of audio speech needs: analogue
// voice shows as modulation until more snapshots of the row are analysed
// (`voice_needs_measured_speech`).
fn run(snr: f64, seed: u64) -> Vec<String> {
    let cs = cases(snr, seed);
    let parts: Vec<Part> = cs.iter().filter_map(|c| c.part).collect();
    let n = (FS * SNAPSHOT_S) as usize;
    let iq = generate_mixture(FS, &parts, NOISE, seed, n);
    let targets: Vec<Target> = cs
        .iter()
        .enumerate()
        .map(|(i, c)| Target {
            id: i as u32,
            freq_hz: 100e6 + c.offset,
            width_hz: c.width,
            hint: c.hint,
            channel_hz: 12_500.0,
            plausible: if c.hint == Some(Mode::Am) { vec![SignalKind::Am, SignalKind::Carrier] } else { vec![] },
        })
        .collect();
    let mut s = Snapshotter::new(FS as u32);
    let t0 = std::time::Instant::now();
    let out = s.analyse(&iq, 100e6, &targets);
    eprintln!("{snr} dB seed {seed}: {} targets in {:.0} ms", targets.len(), t0.elapsed().as_secs_f64() * 1e3);
    let mut bad = Vec::new();
    for (c, o) in cs.iter().zip(&out) {
        let cc = (o.snap.ident == Ident::Dmr && o.snap.extra & 0x1F != 0).then(|| (o.snap.extra & 0x1F) as u8 - 1);
        eprintln!("  {:<11} -> {:?} conf {} extra {:#x} cc {:?} class {:?} fsk {:?} four {:?} fm {:?}", c.name, o.snap.ident, o.snap.confidence, o.snap.extra, cc, o.class.map(|k| (k.kind, k.confidence)), o.fsk.map(|f| (f.sync, f.syncs, f.colour_reads, f.colour_agree)), o.four, o.fm_line);
        // A mobile's 0.25 s may hold no voice sync (one burst in six has
        // it): four-level FSK at 4800 symbols/s is then the right answer.
        // The pi/4-DQPSK case keeps its 18000 symbols/s.
        let rate = (o.snap.extra & 0x7FFF) as f64;
        let digital_ok = o.snap.ident != Ident::Digital || rate == 4800.0 || (c.name.starts_with("pi/4") && (rate - 18_000.0).abs() < 180.0);
        if !c.expect.contains(&o.snap.ident) || !digital_ok || (c.cc.is_some() && cc.is_some() && cc != c.cc) {
            bad.push(format!("{snr} dB seed {seed}: {} -> {:?} (cc {:?})", c.name, o.snap.ident, cc));
        }
        // A read colour code must be right; at 20 dB it must be read.
        if c.cc.is_some() && snr >= 20.0 && cc.is_none() && o.snap.ident == Ident::Dmr {
            bad.push(format!("{snr} dB seed {seed}: {} colour code not read", c.name));
        }
    }
    bad
}

#[test]
fn snapshot_identifies_synthetic_signals() {
    let mut bad = Vec::new();
    for seed in [1u64, 2] {
        for snr in [12.0, 20.0] {
            bad.extend(run(snr, seed));
        }
    }
    assert!(bad.is_empty(), "{bad:#?}");
}

/// No sync word and no four-level verdict on FM speech (several S/N, both
/// spectral senses through the detector's polarity search) or on noise.
/// `FA_MINUTES` sets the length per condition (default 1 minute; the
/// acceptance run used 10).
#[test]
fn no_false_alarms_on_speech_and_noise() {
    use etere_dsp::fsk4::Fsk4Detector;
    use etere_dsp::synth::generate_modulated;
    use etere_dsp::Complex32;
    let minutes: f64 = std::env::var("FA_MINUTES").ok().and_then(|v| v.parse().ok()).unwrap_or(1.0);
    let fs = 500_000.0;
    let n = (fs * SNAPSHOT_S) as usize;
    let windows = (minutes * 60.0 / SNAPSHOT_S) as usize;
    let mut det = Fsk4Detector::new(fs);
    let mut snap = Snapshotter::new(20_000_000);
    assert_eq!(snap.output_rate(), fs);
    let mut report = Vec::new();
    // (label, power: None = noise only, deviation)
    let conds: [(&str, Option<f64>, f64); 5] = [
        ("FM voice 12 dB", Some(12.0), 2_500.0),
        ("FM voice 20 dB", Some(20.0), 2_500.0),
        ("FM voice 30 dB, 4 kHz", Some(30.0), 4_000.0),
        ("FM voice 30 dB, 1.5 kHz", Some(30.0), 1_500.0),
        ("noise", None, 0.0),
    ];
    for (label, snr, dev) in conds {
        let (mut syncs, mut four, mut lines, mut tetra) = (0, 0, 0, 0);
        for w in 0..windows {
            let spec = ModulatedSpec {
                sample_rate: fs,
                offset_hz: 0.0,
                power: snr.map_or(0.0, |s| power_for_snr(NOISE, fs, 12_500.0, s)),
                modulation: Modulation::Fm { deviation_hz: dev },
                audio: Audio::Speech,
                noise_rms: NOISE,
                seed: 1000 + w as u64,
            };
            let iq = generate_modulated(&spec, n);
            let x: Vec<Complex32> = iq.chunks(2).map(|p| Complex32::new(p[0] as f32 / 128.0, p[1] as f32 / 128.0)).collect();
            if let Some(d) = det.detect(&x) {
                syncs += 1;
                eprintln!("{label} window {w}: {d:?}");
            } else if let Some(f) = det.four_level() {
                four += 1;
                eprintln!("{label} window {w}: {f:?}");
            }
            if let Some(l) = snap.fm_symbol_line(&x, 6_000.0) {
                lines += 1;
                eprintln!("{label} window {w}: symbol line {l:?}");
            }
            // The whole snapshot verdict, as wide as a TETRA carrier: never
            // TETRA (nor any digital type).
            let o = snap.analyse_baseband(&x, &Target { id: 0, freq_hz: 0.0, width_hz: 22_000.0, hint: Some(Mode::Nfm), channel_hz: 12_500.0, plausible: vec![] });
            if o.snap.ident.digital() {
                tetra += 1;
                eprintln!("{label} window {w}: verdict {:?} {}", o.snap.ident, o.snap.extra);
            }
        }
        report.push(format!("{label}: {windows} windows of 0.25 s, syncs {syncs}, four levels {four}, symbol lines {lines}, digital/TETRA verdicts {tetra}"));
        assert_eq!((syncs, four, lines, tetra), (0, 0, 0, 0), "{label}");
    }
    for r in report {
        eprintln!("{r}");
    }
}

/// Voice needs measured speech, accumulated over the snapshots of one row:
/// FM and AM speech become voice within eight snapshots (2 s), never
/// before the fifth (1 s of audio); an AM tone stays "modulation" with the
/// seconds analysed, and the analysis stops at the maximum.
#[test]
fn voice_needs_measured_speech() {
    use etere_dsp::speech::MAX_SECONDS;
    use etere_dsp::synth::generate_modulated;
    use etere_dsp::Complex32;
    let fs = 500_000.0;
    let n = (fs * SNAPSHOT_S) as usize;
    let mut snap = Snapshotter::new(20_000_000);
    assert_eq!(snap.output_rate(), fs);
    struct Row {
        label: &'static str,
        m: Modulation,
        audio: Audio,
        hint: Option<Mode>,
        chan: f64,
        /// Expected at the end (None: never voice).
        voice: Ident,
        modulation: Ident,
    }
    let rows = [
        Row { label: "FM speech", m: Modulation::Fm { deviation_hz: 2_500.0 }, audio: Audio::Speech, hint: Some(Mode::Nfm), chan: 12_500.0, voice: Ident::VoiceFm, modulation: Ident::ModulationFm },
        Row { label: "AM speech", m: Modulation::Am { depth: 0.8 }, audio: Audio::Speech, hint: Some(Mode::Am), chan: 8_000.0, voice: Ident::VoiceAm, modulation: Ident::ModulationAm },
        // An FM tone shows a line in the squared instantaneous frequency
        // (digital); an AM tone is the analogue case without speech.
        Row { label: "AM tone", m: Modulation::Am { depth: 0.8 }, audio: Audio::Tone { hz: 1_000.0 }, hint: Some(Mode::Am), chan: 8_000.0, voice: Ident::None, modulation: Ident::ModulationAm },
    ];
    for (row, Row { label, m, audio, hint, chan, voice, modulation }) in rows.into_iter().enumerate() {
        let target = Target { id: row as u32, freq_hz: 0.0, width_hz: chan, hint, channel_hz: chan, plausible: if hint == Some(Mode::Am) { vec![SignalKind::Am, SignalKind::Carrier] } else { vec![] } };
        let mut seen = Vec::new();
        let windows = if voice == Ident::None { (MAX_SECONDS / 0.2) as usize } else { 8 };
        let mut ms = 0f32;
        for w in 0..windows {
            let spec = ModulatedSpec { sample_rate: fs, offset_hz: 0.0, power: power_for_snr(NOISE, fs, 12_500.0, 25.0), modulation: m, audio, noise_rms: NOISE, seed: 500 + 17 * row as u64 + w as u64 };
            let iq = generate_modulated(&spec, n);
            let x: Vec<Complex32> = iq.chunks(2).map(|p| Complex32::new(p[0] as f32 / 128.0, p[1] as f32 / 128.0)).collect();
            let o = snap.analyse_baseband(&x, &target);
            ms = ms.max(o.speech_ms);
            seen.push((o.snap.ident, o.snap.extra, o.speech.map(|s| s.seconds)));
        }
        eprintln!("{label}: {seen:?}, at most {ms:.2} ms per snapshot");
        for (i, s) in seen.iter().enumerate() {
            if i < 4 {
                assert_eq!(s.0, modulation, "{label}: snapshot {i} before 1 s of audio");
            }
        }
        if voice != Ident::None {
            assert_eq!(seen.last().unwrap().0, voice, "{label}");
        } else {
            assert!(seen.iter().all(|s| s.0 == modulation), "{label}");
            let last = seen.last().unwrap();
            assert!(last.1 >= etere_dsp::ident::SPEECH_GIVEN_UP_TENTHS, "{label}: given up at the maximum");
        }
    }
    // Rows that left the log lose their evidence.
    assert_eq!(snap.speech_rows(), 3);
    snap.retain_speech(|id| id == 0);
    assert_eq!(snap.speech_rows(), 1);
}

/// Cost of the speech analysis per snapshot (demodulation + decimation,
/// then the speech meter), release build: `cargo test --release --test
/// snapshot speech_cost -- --ignored --nocapture`.
#[test]
#[ignore]
fn speech_cost() {
    use etere_dsp::speech::{SpeechEvidence, SpeechMeter};
    use etere_dsp::synth::generate_modulated;
    use etere_dsp::Complex32;
    use std::time::Instant;
    let fs = 500_000.0;
    let n = (fs * SNAPSHOT_S) as usize;
    let snap = Snapshotter::new(20_000_000);
    let mut meter = SpeechMeter::new(snap.speech_rate());
    for (label, chan) in [("NFM 12,5 kHz", 12_500.0), ("AM 8,33 kHz", 8_333.0), ("25 kHz", 25_000.0)] {
        let t = Target { id: 0, freq_hz: 0.0, width_hz: chan, hint: Some(Mode::Nfm), channel_hz: chan, plausible: vec![] };
        let spec = ModulatedSpec { sample_rate: fs, offset_hz: 0.0, power: power_for_snr(NOISE, fs, 12_500.0, 20.0), modulation: Modulation::Fm { deviation_hz: 2_500.0 }, audio: Audio::Speech, noise_rms: NOISE, seed: 3 };
        let iq = generate_modulated(&spec, n);
        let x: Vec<Complex32> = iq.chunks(2).map(|p| Complex32::new(p[0] as f32 / 128.0, p[1] as f32 / 128.0)).collect();
        let (mut d, mut m) = (Vec::new(), Vec::new());
        for _ in 0..60 {
            let t0 = Instant::now();
            let a = snap.speech_audio(&x, &t, false);
            let t1 = Instant::now();
            let mut ev = SpeechEvidence::default();
            meter.analyse(&a, &mut ev);
            d.push((t1 - t0).as_secs_f64() * 1e3);
            m.push(t1.elapsed().as_secs_f64() * 1e3);
        }
        d.sort_by(f64::total_cmp);
        m.sort_by(f64::total_cmp);
        eprintln!("{label}: demodulation {:.2} ms, analysis {:.2} ms, total {:.2} ms (medians of 60; audio at {:.0} Hz)", d[30], m[30], d[30] + m[30], snap.speech_rate());
    }
}
