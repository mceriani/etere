use etere_dsp::synth::{analyze_tone, generate, Modulation, SignalSpec};
use etere_dsp::{Mode, Receiver, AUDIO_RATE};

const SETTLE_S: f64 = 0.25;

fn run(rx: &mut Receiver, iq: &[i8], block: usize) -> Vec<f32> {
    let mut audio = Vec::new();
    for b in iq.chunks(block) {
        rx.process(b, &mut audio);
    }
    audio
}

fn spec(fs: f64, offset: f64, m: Modulation) -> SignalSpec {
    SignalSpec {
        sample_rate: fs,
        offset_hz: offset,
        amplitude: 0.3,
        modulation: m,
        tone_hz: 1_000.0,
        noise_rms: 0.02,
        seed: 7,
    }
}

/// Demodulates 0.8 s of `m` at `offset` with `mode`; returns (freq, snr, rms, level).
fn demod_tone(fs: u32, offset: f64, m: Modulation, mode: Mode) -> (f64, f64, f64, f32) {
    let iq = generate(&spec(fs as f64, offset, m), (fs as f64 * 0.8) as usize);
    let mut rx = Receiver::new(fs);
    rx.set_mode(mode);
    rx.set_offset(offset);
    let audio = run(&mut rx, &iq, 262_144);
    let skip = (SETTLE_S * AUDIO_RATE) as usize;
    let r = analyze_tone(&audio[skip..], AUDIO_RATE);
    println!(
        "{mode:?} @ {fs} offset {offset}: f = {:.2} Hz, SNR = {:.1} dB, rms = {:.3}, level = {:.1} dBFS, audio {} samples",
        r.freq_hz,
        r.snr_db,
        r.rms,
        rx.signal_level_dbfs(),
        audio.len()
    );
    (r.freq_hz, r.snr_db, r.rms, rx.signal_level_dbfs())
}

fn check(res: (f64, f64, f64, f32), min_snr: f64) {
    let (f, snr, rms, _) = res;
    assert!((f - 1000.0).abs() < 2.0, "dominant frequency {f}");
    assert!(snr > min_snr, "SNR {snr} dB");
    assert!(rms > 0.05, "audio too quiet: {rms}");
}

#[test]
fn wfm_demodulates_1khz() {
    let r = demod_tone(2_000_000, -400_000.0, Modulation::Fm { deviation_hz: 75_000.0 }, Mode::Wfm);
    check(r, 30.0);
}

#[test]
fn nfm_demodulates_1khz() {
    let r = demod_tone(2_000_000, 123_456.0, Modulation::Fm { deviation_hz: 2_500.0 }, Mode::Nfm);
    check(r, 30.0);
}

#[test]
fn am_demodulates_1khz() {
    let r = demod_tone(2_000_000, -250_000.0, Modulation::Am { depth: 0.5 }, Mode::Am);
    check(r, 30.0);
}

#[test]
fn usb_demodulates_1khz() {
    let r = demod_tone(2_000_000, 310_000.0, Modulation::Usb, Mode::Usb);
    check(r, 30.0);
}

#[test]
fn lsb_demodulates_1khz() {
    let r = demod_tone(2_000_000, -77_000.0, Modulation::Lsb, Mode::Lsb);
    check(r, 30.0);
}

#[test]
fn nfm_at_20msps() {
    let fs = 20_000_000;
    let iq = generate(&spec(fs as f64, 3_210_000.0, Modulation::Fm { deviation_hz: 2_500.0 }), 10_000_000);
    let mut rx = Receiver::new(fs);
    rx.set_mode(Mode::Nfm);
    rx.set_offset(3_210_000.0);
    let audio = run(&mut rx, &iq, 262_144);
    let r = analyze_tone(&audio[(SETTLE_S * AUDIO_RATE) as usize..], AUDIO_RATE);
    println!("NFM @ 20 MS/s: {r:?}");
    assert!((r.freq_hz - 1000.0).abs() < 2.0);
    assert!(r.snr_db > 30.0);
}

#[test]
fn sideband_selection_rejects_wrong_sideband() {
    let fs = 2_000_000;
    for (m, right, wrong) in [
        (Modulation::Usb, Mode::Usb, Mode::Lsb),
        (Modulation::Lsb, Mode::Lsb, Mode::Usb),
    ] {
        let mut s = spec(fs as f64, 200_000.0, m);
        s.noise_rms = 0.01;
        let iq = generate(&s, 800_000);
        let mut levels = [0.0f32; 2];
        let mut snr = [0.0f64; 2];
        for (i, mode) in [right, wrong].into_iter().enumerate() {
            let mut rx = Receiver::new(fs);
            rx.set_mode(mode);
            rx.set_offset(200_000.0);
            let audio = run(&mut rx, &iq, 100_000);
            levels[i] = rx.signal_level_dbfs();
            snr[i] = analyze_tone(&audio[12_000..], AUDIO_RATE).snr_db;
        }
        let rejection = levels[0] - levels[1];
        println!("{m:?}: right {:.1} dBFS, wrong {:.1} dBFS, rejection {rejection:.1} dB, snr right {:.1} wrong {:.1}", levels[0], levels[1], snr[0], snr[1]);
        assert!(rejection > 40.0, "sideband rejection only {rejection} dB");
        assert!(snr[0] > 30.0);
    }
}

#[test]
fn signal_level_reads_carrier_power() {
    let fs = 2_000_000;
    let mut s = spec(fs as f64, 100_000.0, Modulation::None);
    s.amplitude = 0.5;
    s.noise_rms = 0.0;
    let iq = generate(&s, 400_000);
    let mut rx = Receiver::new(fs);
    rx.set_mode(Mode::Am);
    rx.set_offset(100_000.0);
    run(&mut rx, &iq, 65_536);
    let l = rx.signal_level_dbfs();
    assert!((l - (-6.02)).abs() < 0.5, "level {l}");
}

#[test]
fn one_block_equals_many_odd_blocks() {
    let fs = 2_400_000;
    for (mode, m, off) in [
        (Mode::Nfm, Modulation::Fm { deviation_hz: 2_500.0 }, 101_000.0),
        (Mode::Wfm, Modulation::Fm { deviation_hz: 75_000.0 }, -333_333.0),
        (Mode::Am, Modulation::Am { depth: 0.6 }, 55_555.0),
        (Mode::Usb, Modulation::Usb, -12_345.0),
        (Mode::Lsb, Modulation::Lsb, 98_765.0),
    ] {
        let iq = generate(&spec(fs as f64, off, m), 500_000);
        let mut a = Receiver::new(fs);
        a.set_mode(mode);
        a.set_offset(off);
        a.set_squelch(Some(-60.0));
        let ya = run(&mut a, &iq, iq.len());

        let mut b = Receiver::new(fs);
        b.set_mode(mode);
        b.set_offset(off);
        b.set_squelch(Some(-60.0));
        let mut yb = Vec::new();
        let sizes = [1usize, 3, 7777, 2, 131_073, 12_345, 5, 65_537];
        let (mut pos, mut i) = (0, 0);
        while pos < iq.len() {
            let end = (pos + sizes[i % sizes.len()]).min(iq.len());
            b.process(&iq[pos..end], &mut yb);
            pos = end;
            i += 1;
        }
        assert_eq!(ya.len(), yb.len(), "{mode:?}: length differs");
        let maxdiff = ya.iter().zip(&yb).map(|(x, y)| (x - y).abs()).fold(0.0f32, f32::max);
        assert!(maxdiff <= 1e-6, "{mode:?}: max difference {maxdiff}");
        assert!(ya.iter().any(|&v| v.abs() > 0.01), "{mode:?}: silent");
    }
}

#[test]
fn squelch_closes_on_noise_and_opens_on_signal() {
    let fs = 2_000_000;
    // Noise only: about -36 dBFS in a 12.5 kHz channel would need rms 0.1;
    // with rms 0.02 the channel power is ~ -52 dBFS.
    let noise = SignalSpec {
        sample_rate: fs as f64,
        amplitude: 0.0,
        noise_rms: 0.02,
        ..SignalSpec::default()
    };
    let iq = generate(&noise, 400_000);
    let mut rx = Receiver::new(fs);
    rx.set_mode(Mode::Nfm);
    rx.set_offset(150_000.0);
    rx.set_squelch(Some(-40.0));
    let audio = run(&mut rx, &iq, 50_000);
    println!("noise level {:.1} dBFS", rx.signal_level_dbfs());
    assert!(rx.signal_level_dbfs() < -45.0);
    assert!(!rx.squelch_open());
    assert!(!audio.is_empty());
    assert!(audio.iter().all(|&v| v == 0.0), "squelch let noise through");

    // Without squelch the same noise is audible.
    let mut rx2 = Receiver::new(fs);
    rx2.set_offset(150_000.0);
    let audio2 = run(&mut rx2, &iq, 50_000);
    assert!(audio2[4800..].iter().any(|&v| v.abs() > 0.05));

    // A signal above the threshold opens it.
    let sig = generate(&spec(fs as f64, 150_000.0, Modulation::Fm { deviation_hz: 2_500.0 }), 400_000);
    let audio3 = run(&mut rx, &sig, 50_000);
    assert!(rx.squelch_open());
    let r = analyze_tone(&audio3[4_800..], AUDIO_RATE);
    assert!((r.freq_hz - 1000.0).abs() < 2.0 && r.snr_db > 25.0, "{r:?}");
}

#[test]
fn decimation_plan_covers_input_range() {
    for fs in [2_000_000u32, 2_400_000, 2_500_000, 3_200_000, 4_000_000, 7_777_777, 8_000_000, 10_000_000, 12_500_000, 16_000_000, 20_000_000] {
        let mut rx = Receiver::new(fs);
        for mode in Mode::ALL {
            rx.set_mode(mode);
            let r = rx.channel_rate();
            let info = rx.ddc_info();
            if mode.is_wide() {
                assert!((250_000.0..=400_000.0).contains(&r), "{fs} {mode:?} {r}");
            } else {
                assert!((48_000.0..=64_000.0).contains(&r), "{fs} {mode:?} {r}");
            }
            assert_eq!(info.decim1 * info.decim2, (fs as f64 / r).round() as usize);
        }
    }
}

#[test]
fn trim_changes_audio_rate() {
    let fs = 2_000_000;
    let iq = generate(&spec(fs as f64, 0.0, Modulation::Fm { deviation_hz: 2_500.0 }), 2_000_000);
    let mut rx = Receiver::new(fs);
    rx.set_resample_trim(1.01);
    let audio = run(&mut rx, &iq, 262_144);
    assert!((audio.len() as f64 - 48_480.0).abs() < 100.0, "{}", audio.len());
    rx.set_resample_trim(1.5);
    assert_eq!(rx.resample_trim(), 1.01);
}
