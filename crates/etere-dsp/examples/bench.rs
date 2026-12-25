//! Throughput benchmark: `cargo run -p etere-dsp --release --example bench`
//!
//! Reports seconds of processing per second of signal for `Receiver::process`
//! (single thread; wall time of a single-threaded loop on an otherwise idle
//! machine, best of several runs) and the cost of spectrum frames.

use etere_dsp::classify::{Classifier, ClassifierState};
use etere_dsp::level::AdcMeter;
use etere_dsp::scan::{Composite, ScanConfig, Scanner};
use etere_dsp::spectrum::{Spectrum, Window};
use etere_dsp::synth::{generate, generate_modulated, power_for_snr, Audio, ModulatedSpec, Modulation, SignalSpec};
use etere_dsp::{Complex32, Mode, Receiver};
use std::hint::black_box;
use std::time::{Duration, Instant};

const BLOCK_BYTES: usize = 262_144; // libhackrf transfer size
const RUNS: usize = 5;

fn main() {
    println!("etere-dsp bench (release={}, fma={})", !cfg!(debug_assertions), cfg!(target_feature = "fma"));
    println!("Receiver::process, 1 s of signal fed in {BLOCK_BYTES}-byte blocks, best of {RUNS}");
    println!(
        "{:>9} {:>5} {:>11} {:>16} {:>16} {:>8} {:>12}",
        "rate", "mode", "chan rate", "stage1 D/taps", "stage2 D/taps", "ch taps", "CPU s / s"
    );
    for &fs in &[2_000_000u32, 10_000_000, 20_000_000] {
        let spec = SignalSpec {
            sample_rate: fs as f64,
            offset_hz: 210_000.0,
            amplitude: 0.3,
            modulation: Modulation::Fm { deviation_hz: 5_000.0 },
            tone_hz: 1_000.0,
            noise_rms: 0.05,
            seed: 1,
        };
        let iq = generate(&spec, fs as usize);
        for mode in Mode::ALL {
            let mut rx = Receiver::new(fs);
            rx.set_mode(mode);
            rx.set_offset(210_000.0);
            let mut audio = Vec::with_capacity(1 << 16);
            // Warm-up.
            for b in iq[..BLOCK_BYTES * 4].chunks(BLOCK_BYTES) {
                audio.clear();
                rx.process(b, &mut audio);
            }
            let mut best = Duration::MAX;
            for _ in 0..RUNS {
                let t = Instant::now();
                for b in iq.chunks(BLOCK_BYTES) {
                    audio.clear();
                    rx.process(black_box(b), &mut audio);
                    black_box(&audio);
                }
                best = best.min(t.elapsed());
            }
            let info = rx.ddc_info();
            println!(
                "{:>6} MS/s {:>5} {:>8.0} Hz {:>9}/{:<6} {:>9}/{:<6} {:>8} {:>12.4}",
                fs / 1_000_000,
                format!("{mode:?}"),
                rx.channel_rate(),
                info.decim1,
                info.taps1,
                info.decim2,
                info.taps2,
                rx.channel_taps(),
                best.as_secs_f64()
            );
        }
    }

    println!();
    println!("Spectrum::compute (Blackman-Harris), per frame and CPU fraction at 60 frames/s");
    let spec = SignalSpec { sample_rate: 20e6, offset_hz: 1e6, noise_rms: 0.05, ..SignalSpec::default() };
    let iq = generate(&spec, 65_536);
    for &size in &[4096usize, 65536] {
        let mut sp = Spectrum::new(size, Window::BlackmanHarris);
        let mut out = Vec::with_capacity(size);
        for _ in 0..20 {
            sp.compute(&iq, &mut out);
        }
        let frames = if size <= 4096 { 5000 } else { 500 };
        let mut best = Duration::MAX;
        for _ in 0..RUNS {
            let t = Instant::now();
            for _ in 0..frames {
                sp.compute(black_box(&iq), &mut out);
                black_box(&out);
            }
            best = best.min(t.elapsed());
        }
        let per = best.as_secs_f64() / frames as f64;
        println!("{size:>6}-point: {:>8.1} us/frame, {:>6.4} CPU s/s at 60 fps", per * 1e6, per * 60.0);
    }

    // ADC meter and the classifier, on 1 s of signal at 8 and 20 MS/s.
    println!();
    println!("AdcMeter::process and Classifier (streaming), CPU s per s of signal, best of {RUNS}");
    for &fs in &[8_000_000u32, 20_000_000] {
        // Carrier at +210 kHz with noise; the classifier VFO is put on empty spectrum.
        let spec = SignalSpec { sample_rate: fs as f64, offset_hz: 210_000.0, amplitude: 0.3, noise_rms: 0.05, ..SignalSpec::default() };
        let iq = generate(&spec, fs as usize);
        for stride in [1usize, 8] {
            let mut m = AdcMeter::with_stride(stride);
            let best = best_of(|| {
                m.reset();
                for b in iq.chunks(BLOCK_BYTES) {
                    m.process(black_box(b));
                }
                black_box(m.reading());
            });
            println!("{:>6} MS/s  AdcMeter stride {stride}:             {:>8.5}", fs / 1_000_000, best);
        }
        let mut c = Classifier::new(fs, -3_000_000.0, None);
        let best = best_of(|| {
            for b in iq.chunks(BLOCK_BYTES) {
                black_box(c.push(black_box(b)));
            }
        });
        assert!(matches!(c.state(), ClassifierState::Waiting { .. }));
        println!("{:>6} MS/s  Classifier waiting (no signal):  {:>8.4}", fs / 1_000_000, best);
    }

    // One complete classification: NFM speech at 20 MS/s, SNR 15 dB.
    let fs = 20_000_000u32;
    let s = ModulatedSpec {
        sample_rate: fs as f64,
        offset_hz: 400_000.0,
        power: power_for_snr(0.05, fs as f64, 11_000.0, 15.0),
        modulation: Modulation::Fm { deviation_hz: 2_500.0 },
        audio: Audio::Speech,
        noise_rms: 0.05,
        seed: 3,
    };
    let iq = generate_modulated(&s, (fs as f64 * 1.6) as usize);
    let mut c = Classifier::new(fs, 400_000.0, None);
    let (mut total, mut worst) = (Duration::ZERO, Duration::ZERO);
    let mut result = None;
    for b in iq.chunks(BLOCK_BYTES) {
        let t = Instant::now();
        let st = c.push(b);
        let d = t.elapsed();
        total += d;
        worst = worst.max(d);
        if let ClassifierState::Done(r) = st {
            result = Some(r);
            break;
        }
    }
    let r = result.expect("classification did not finish");
    println!(
        "    20 MS/s  one classification (NFM speech, 15 dB): {:?} conf {:.2} after {:.2} s of signal, {:.3} s CPU total, worst single push {:.1} ms",
        r.kind,
        r.confidence,
        c.signal_time_s(),
        total.as_secs_f64(),
        worst.as_secs_f64() * 1e3
    );

    // Scan: one 65536-point chunk.
    println!();
    let cfg = ScanConfig::new(88e6, 108e6, 20e6);
    let mut sc = Scanner::new(cfg);
    // As the application does: an average of 8 frames.
    let spec = SignalSpec { sample_rate: 20e6, offset_hz: 1e6, noise_rms: 0.05, ..SignalSpec::default() };
    let iq = generate(&spec, 8 * 65_536);
    let mut sp = Spectrum::new(65_536, Window::BlackmanHarris);
    let mut one = Vec::new();
    let mut acc = vec![0.0f64; 65_536];
    for f in 0..8 {
        sp.compute(&iq[f * 131_072..(f + 1) * 131_072], &mut one);
        for (a, &d) in acc.iter_mut().zip(&one) {
            *a += 10f64.powf(d as f64 / 10.0) / 8.0;
        }
    }
    let frame: Vec<f32> = acc.iter().map(|&p| (10.0 * p.log10()) as f32).collect();
    let centre = sc.tunes()[0].centre_hz;
    let reps = 200;
    let t = Instant::now();
    for _ in 0..reps {
        black_box(sc.add_chunk(centre, black_box(&frame)).len());
    }
    let per = t.elapsed().as_secs_f64() / reps as f64;
    let full = Composite::new(1e6, 6e9, 1_000.0);
    println!(
        "Scanner::add_chunk (65536 bins): {:.0} us/chunk; composite 1 MHz-6 GHz at {:.0} Hz bins: {} bins, {:.1} MB",
        per * 1e6,
        full.bin_hz(),
        full.len(),
        full.memory_bytes() as f64 / 1e6
    );
    bench_width();
}

/// Running listening-width measurement (`WidthTracker`) on 10 s of
/// channel-rate signal (48 and 62.5 kHz): CPU seconds per second.
fn bench_width() {
    use etere_dsp::width::{WidthKind, WidthTracker};
    for rate in [48_000.0f64, 62_500.0] {
        let n = (10.0 * rate) as usize;
        let mut ph = 0.0f64;
        let x: Vec<Complex32> = (0..n)
            .map(|i| {
                ph += 2.0 * std::f64::consts::PI * 2_000.0 * (2.0 * std::f64::consts::PI * 700.0 * i as f64 / rate).cos() / rate;
                Complex32::new(ph.cos() as f32, ph.sin() as f32) * 0.1
            })
            .collect();
        for kind in [WidthKind::Fm, WidthKind::Am] {
            let t = best_of(|| {
                let mut w = WidthTracker::new(rate, kind, 0.0);
                for b in x.chunks(4096) {
                    w.push(black_box(b));
                }
                black_box(w.estimate());
            });
            println!("WidthTracker {kind:?} at {:.1} kHz: {:.4} CPU s/s", rate / 1e3, t / 10.0);
        }
    }
}

fn best_of(mut f: impl FnMut()) -> f64 {
    f();
    let mut best = Duration::MAX;
    for _ in 0..RUNS {
        let t = Instant::now();
        f();
        best = best.min(t.elapsed());
    }
    best.as_secs_f64()
}
