//! AutoGain against a front-end model fitted to the board measurements
//! (airband, 124.6 MHz, 8 MS/s; coordinator's table): real i8 samples with
//! Gaussian noise scaled by the gain, the HackRF DC offset and 8-bit
//! quantization, measured through `AdcMeter` and `Spectrum` exactly as the
//! application does.

use etere_dsp::autogain::{AutoGain, Gains, Measurement, Reason, Step, MAX_STEPS, NOISE_MAX_LSB, NOISE_MIN_LSB, PEAK_LIMIT_DBFS};
use etere_dsp::level::AdcMeter;
use etere_dsp::spectrum::{Spectrum, Window};

const FFT: usize = 4096;
const FRAMES: usize = 8;
const N: usize = FFT * FRAMES;

#[derive(Clone, Copy, Debug)]
struct Board {
    /// Analog noise at the ADC at LNA 0 / VGA 0, LSB RMS per component.
    sigma0: f64,
    /// Tone amplitude at LNA 0 / VGA 0, LSB (a strong signal), if any.
    tone0: Option<f64>,
    seed: u64,
}

impl Board {
    /// Fit to the table: ~7.5 dB of noise per 8 dB of LNA, ~0.95 dB per dB of VGA.
    fn gain_db(g: Gains) -> f64 {
        0.9375 * g.lna as f64 + 0.95 * g.vga as f64
    }

    fn quiet() -> Self {
        Board { sigma0: 0.01356, tone0: None, seed: 1 }
    }

    /// Quantized samples at `g`.
    fn samples(&self, g: Gains) -> Vec<i8> {
        let scale = 10f64.powf(Self::gain_db(g) / 20.0);
        let sigma = self.sigma0 * scale;
        let a = self.tone0.map(|t| t * scale).unwrap_or(0.0);
        let v = (g.vga.min(8)) as f64 / 8.0;
        let (dc_i, dc_q) = (3.0 + 1.5 * v, -3.8 - 1.0 * v);
        let mut x = self.seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ ((g.lna as u64) << 32 | g.vga as u64) | 1;
        let mut u = || {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            ((x >> 11) as f64 + 0.5) / (1u64 << 53) as f64
        };
        let q = |v: f64| v.round().clamp(-128.0, 127.0) as i8;
        let mut out = Vec::with_capacity(2 * N);
        for i in 0..N {
            let (r, t) = ((-2.0 * u().ln()).sqrt(), 2.0 * std::f64::consts::PI * u());
            let ph = 2.0 * std::f64::consts::PI * 0.1234 * i as f64;
            out.push(q(dc_i + sigma * r * t.cos() + a * ph.cos()));
            out.push(q(dc_q + sigma * r * t.sin() + a * ph.sin()));
        }
        out
    }

    /// What the application measures: AdcMeter + median of an 8-frame average.
    fn measure(&self, g: Gains) -> Measurement {
        let iq = self.samples(g);
        let mut meter = AdcMeter::new();
        meter.process(&iq);
        let mut sp = Spectrum::new(FFT, Window::BlackmanHarris);
        let mut frame = Vec::new();
        let mut avg = vec![0.0f64; FFT];
        for f in 0..FRAMES {
            sp.compute(&iq[2 * f * FFT..2 * (f + 1) * FFT], &mut frame);
            for (a, &d) in avg.iter_mut().zip(&frame) {
                *a += 10f64.powf(d as f64 / 10.0) / FRAMES as f64;
            }
        }
        let mut db: Vec<f32> = avg.iter().map(|&p| (10.0 * p.max(1e-30).log10()) as f32).collect();
        db.sort_by(|a, b| a.total_cmp(b));
        let median = db[FFT / 2];
        Measurement::new(&meter.reading(), sp.noise_sigma_lsb(median, FRAMES as u32))
    }
}

fn run(b: &Board) -> (etere_dsp::autogain::Outcome, Measurement, Vec<(Gains, f32)>) {
    run_from(b, AutoGain::new())
}

fn run_from(b: &Board, mut ag: AutoGain) -> (etere_dsp::autogain::Outcome, Measurement, Vec<(Gains, f32)>) {
    let mut g = ag.first();
    let mut trail = Vec::new();
    for _ in 0..50 {
        let m = b.measure(g);
        trail.push((g, m.noise_lsb));
        match ag.feed(m) {
            Step::Try(next) => {
                assert!(next.lna <= 40 && next.lna % 8 == 0 && next.vga <= 62 && next.vga % 2 == 0, "{next:?}");
                g = next;
            }
            Step::Done(o) => return (o, b.measure(o.gains), trail),
        }
    }
    panic!("did not terminate: {trail:?}");
}

fn fmt(trail: &[(Gains, f32)]) -> String {
    trail.iter().map(|(g, s)| format!("({},{}) {s:.2}", g.lna, g.vga)).collect::<Vec<_>>().join(" -> ")
}

/// The model must show the failure: stuck quantizer at low gain, the noise
/// the board shows at the settings in the table.
#[test]
fn model_reproduces_the_board_table() {
    let b = Board::quiet();
    let table = [
        (0, 0, 0.09),
        (16, 4, 0.32),
        (16, 20, 0.80),
        (24, 8, 0.54),
        (32, 0, 0.50),
        (32, 8, 1.12),
        (32, 16, 2.49),
        (40, 0, 1.03),
        (40, 8, 2.44),
        (40, 16, 5.93),
        (40, 24, 13.76),
    ];
    for (lna, vga, board) in table {
        let g = Gains { lna, vga };
        let m = b.measure(g);
        let analog = b.sigma0 * 10f64.powf(Board::gain_db(g) / 20.0);
        println!("({lna:>2},{vga:>2}) analog {analog:6.3}  measured {:6.3}  board {board:6.2}  ac_peak {:6.1}  peak {:6.1}", m.noise_lsb, m.ac_peak_dbfs, m.peak_dbfs);
        if board >= 0.5 {
            let r = m.noise_lsb as f64 / board;
            assert!((0.75..1.33).contains(&r), "({lna},{vga}): {} vs board {board}", m.noise_lsb);
        } else {
            // Stuck / barely toggling quantizer: far below a dithered 8-bit converter.
            assert!(m.noise_lsb < 0.5, "({lna},{vga}): {}", m.noise_lsb);
        }
    }
    // Peak and RMS at minimum gain are the DC offset, not signal.
    let m = b.measure(Gains::MIN);
    assert!(m.peak_dbfs > -33.0 && m.ac_peak_dbfs < m.peak_dbfs - 6.0, "{m:?}");
}

#[test]
fn quiet_band_reaches_proper_dither() {
    for seed in 1..=4 {
        let b = Board { seed, ..Board::quiet() };
        let (o, m, trail) = run(&b);
        println!("quiet seed {seed}: {:?} {:?} in {} steps, sigma {:.2} LSB, loss {:.2} dB | {}", o.gains, o.reason, o.steps, m.noise_lsb, o.quantization_loss_db, fmt(&trail));
        assert_eq!(o.reason, Reason::DitherReached);
        assert!((1.5..=4.0).contains(&m.noise_lsb), "{}", m.noise_lsb);
        assert_eq!(o.gains.lna, 40, "LNA preferred");
        assert!(m.clip_fraction == 0.0 && m.ac_peak_dbfs <= PEAK_LIMIT_DBFS);
        assert!(o.steps <= 5, "{} steps", o.steps);
        assert!(!o.under_dithered);
    }
}

#[test]
fn quieter_and_noisier_antennas() {
    // Antenna noise 6 dB lower and 10 dB higher than the measured airband case.
    for (k, sigma0) in [(0.5, 0.01356 * 0.5), (3.16, 0.01356 * 3.16)] {
        let b = Board { sigma0, ..Board::quiet() };
        let (o, m, trail) = run(&b);
        println!("sigma0 x{k}: {:?} {:?} in {} steps, sigma {:.2} | {}", o.gains, o.reason, o.steps, m.noise_lsb, fmt(&trail));
        assert_eq!(o.reason, Reason::DitherReached);
        assert!((NOISE_MIN_LSB..=NOISE_MAX_LSB + 0.5).contains(&m.noise_lsb));
        assert!(o.steps <= 6);
    }
}

#[test]
fn strong_signal_keeps_headroom() {
    // A signal that would reach ~110 LSB at the dither gain.
    for tone in [0.6, 2.0, 8.0] {
        let b = Board { tone0: Some(tone), ..Board::quiet() };
        let (o, m, trail) = run(&b);
        println!("tone {tone}: {:?} {:?} in {} steps, sigma {:.2}, ac peak {:.1} dBFS, loss {:.2} dB, under-dithered {} | {}", o.gains, o.reason, o.steps, m.noise_lsb, m.ac_peak_dbfs, o.quantization_loss_db, o.under_dithered, fmt(&trail));
        assert_eq!(o.reason, Reason::PeakLimited);
        assert!(m.clip_fraction == 0.0 && m.ac_peak_dbfs <= PEAK_LIMIT_DBFS, "{m:?}");
        assert!(m.ac_peak_dbfs > -16.0, "headroom wasted: {m:?}");
        assert!(!o.under_dithered, "the strong signal dithers the quantizer");
        assert!(o.steps <= MAX_STEPS);
    }
}

#[test]
fn pathological_cases_terminate() {
    let over = Board { tone0: Some(200.0), ..Board::quiet() };
    let (o, _, _) = run(&over);
    assert_eq!((o.gains, o.reason, o.steps), (Gains::MIN, Reason::OverloadAtMinimum, 1));
    let noisy = Board { sigma0: 6.0, ..Board::quiet() };
    let (o, _, _) = run(&noisy);
    assert_eq!((o.gains, o.reason), (Gains::MIN, Reason::NoiseAtMinimum));
    let dead = Board { sigma0: 1e-5, ..Board::quiet() };
    let (o, m, trail) = run(&dead);
    println!("no antenna noise at all: {:?} {:?} in {} steps, under-dithered {} | {}", o.gains, o.reason, o.steps, o.under_dithered, fmt(&trail));
    assert!(matches!(o.reason, Reason::MaxGain | Reason::StepLimit));
    assert!(m.clip_fraction == 0.0);
}

#[test]
fn always_terminates_and_ends_safe() {
    let mut x = 0x1234_5678_9abc_def0u64;
    let mut rnd = || {
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        (x >> 11) as f64 / (1u64 << 53) as f64
    };
    let mut max_steps = 0;
    for i in 0..150 {
        let b = Board {
            sigma0: 10f64.powf(-3.0 + 2.5 * rnd()),
            tone0: if rnd() < 0.5 { None } else { Some(10f64.powf(-2.0 + 4.0 * rnd())) },
            seed: i,
        };
        let (o, m, trail) = run(&b);
        max_steps = max_steps.max(o.steps);
        assert!(o.steps <= MAX_STEPS, "{b:?} {}", fmt(&trail));
        if o.reason != Reason::OverloadAtMinimum {
            assert!(m.clip_fraction == 0.0 && m.ac_peak_dbfs <= PEAK_LIMIT_DBFS, "{b:?} {o:?} {m:?} {}", fmt(&trail));
        }
    }
    println!("max steps over 150 random front ends: {max_steps}");
}

#[test]
fn nan_measurements_do_not_hang() {
    let mut ag = AutoGain::new();
    let m = Measurement { peak_dbfs: f32::NAN, clip_fraction: f32::NAN, ac_peak_dbfs: f32::NAN, ac_rms_dbfs: f32::NAN, noise_lsb: f32::NAN };
    match ag.feed(m) {
        Step::Done(o) => assert_eq!(o.reason, Reason::OverloadAtMinimum),
        s => panic!("{s:?}"),
    }
}

/// Scan use: seeded with the neighbouring tuning's result, the machine
/// converges in one or two measurements; a band with less noise (UHF) moves
/// up, an overload backs off.
#[test]
fn seeded_start_converges_quickly() {
    let airband = Board::quiet();
    let (o, _, _) = run(&airband);
    // Same band: 1 measurement.
    let (o2, m2, t2) = run_from(&airband, AutoGain::starting_at(o.gains));
    println!("seeded, same band: {:?} {:?} in {} steps | {}", o2.gains, o2.reason, o2.steps, fmt(&t2));
    assert_eq!(o2.steps, 1);
    assert!((NOISE_MIN_LSB..=NOISE_MAX_LSB).contains(&m2.noise_lsb));
    // UHF: 8 dB less noise at the same gains (board: 2.5 -> ~1.0 LSB at 40/8).
    let uhf = Board { sigma0: airband.sigma0 * 0.4, ..airband };
    let (o3, m3, t3) = run_from(&uhf, AutoGain::starting_at(o.gains));
    println!("seeded, UHF: {:?} {:?} in {} steps, sigma {:.2} | {}", o3.gains, o3.reason, o3.steps, m3.noise_lsb, fmt(&t3));
    assert_eq!(o3.reason, Reason::DitherReached);
    assert!(o3.steps <= 2);
    // A strong signal appears: backs off from the seed.
    let strong = Board { tone0: Some(2.0), ..airband };
    let (o4, m4, t4) = run_from(&strong, AutoGain::starting_at(o.gains));
    println!("seeded, strong signal: {:?} {:?} in {} steps | {}", o4.gains, o4.reason, o4.steps, fmt(&t4));
    assert!(m4.clip_fraction == 0.0 && m4.ac_peak_dbfs <= PEAK_LIMIT_DBFS);
}
