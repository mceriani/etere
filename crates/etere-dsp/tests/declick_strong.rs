//! The FM click canceller must not see phase slips on a strong station,
//! whatever its deviation and tuning error: a false slip is itself a click.

use etere_dsp::{Complex32, Demodulator, Mode};

const RATE: f64 = 62_500.0;

/// Clean FM tone: `dev` Hz peak deviation at `f` Hz, carrier `off` Hz away.
fn tone(n: usize, f: f64, dev: f64, off: f64) -> Vec<Complex32> {
    (0..n)
        .map(|i| {
            let t = i as f64 / RATE;
            let ph = dev / f * (2.0 * std::f64::consts::PI * f * t).sin() + 2.0 * std::f64::consts::PI * off * t;
            // A little noise (about 46 dB under the carrier) so that nothing
            // is exactly periodic.
            let k = (i as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 40;
            let w = (k as f32 / (1u64 << 24) as f32 - 0.5) * 0.01;
            Complex32::new(ph.cos() as f32 + w, ph.sin() as f32 - w)
        })
        .collect()
}

fn slips(bw: f32, f: f64, dev: f64, off: f64) -> u64 {
    let n = (RATE * 2.0) as usize;
    let x = tone(n, f, dev, off);
    let mut d = Demodulator::new(Mode::Nfm, RATE, bw);
    let mut out = Vec::new();
    // Start-up transient of the channel filter first.
    d.process(&x[..n / 4], &mut out);
    let before = d.clicks;
    d.process(&x[n / 4..], &mut out);
    d.clicks - before
}

#[test]
fn no_false_slips_on_a_strong_station() {
    let mut bad = Vec::new();
    for &(bw, dev) in &[(12_500.0f32, 2_500.0f64), (12_500.0, 3_000.0), (25_000.0, 5_000.0), (25_000.0, 5_600.0), (16_000.0, 4_000.0)] {
        for &f in &[300.0f64, 1_000.0, 2_000.0, 3_000.0] {
            for &off in &[0.0f64, 1_000.0, -1_000.0, 2_000.0, -2_000.0] {
                let s = slips(bw, f, dev, off);
                println!("width {bw:>6} Hz, deviation {dev:>5} Hz, tone {f:>5} Hz, tuning error {off:>6} Hz: {s} clicks");
                if s > 0 {
                    bad.push((bw, dev, f, off, s));
                }
            }
        }
    }
    assert!(bad.is_empty(), "false slips: {bad:?}");
}

/// Unmodulated carrier `off` Hz away with white noise of deviation `sigma`
/// per component.
fn weak(n: usize, off: f64, sigma: f32, seed: u64) -> Vec<Complex32> {
    let mut s = seed;
    let mut uni = move || {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        (s >> 11) as f32 / (1u64 << 53) as f32
    };
    (0..n)
        .map(|i| {
            let ph = 2.0 * std::f64::consts::PI * off * i as f64 / RATE;
            let g = |u: &mut dyn FnMut() -> f32| (0..12).map(|_| u()).sum::<f32>() - 6.0;
            Complex32::new(ph.cos() as f32 + sigma * g(&mut uni), ph.sin() as f32 + sigma * g(&mut uni))
        })
        .collect()
}

fn rms_db(x: &[f32]) -> f32 {
    10.0 * (x.iter().map(|v| v * v).sum::<f32>() / x.len() as f32).log10()
}

/// The canceller still lowers the noise of a weak station, also when the
/// station is off tune (7 ppm at 442 MHz is 3 kHz) and in a wide channel.
#[test]
fn still_cleans_a_weak_station_off_tune_and_wide() {
    let n = (RATE * 4.0) as usize;
    for &(bw, off, sigma) in &[(12_500.0f32, 0.0f64, 0.9f32), (12_500.0, 3_000.0, 0.9), (12_500.0, -3_000.0, 0.9), (25_000.0, 0.0, 0.64), (25_000.0, 3_000.0, 0.64)] {
        let x = weak(n, off, sigma, 7);
        let run = |declick: bool| {
            let mut d = Demodulator::new(Mode::Nfm, RATE, bw);
            d.set_fm_options(true, declick);
            let mut out = Vec::new();
            d.process(&x, &mut out);
            (rms_db(&out[n / 3..]), d.clicks)
        };
        let ((a, clicks), (b, _)) = (run(false), run(true));
        println!("width {bw:>6} Hz, tuning error {off:>6} Hz: {clicks} clicks in 4 s, audio noise {:+.1} dB with the declick", b - a);
        assert!(clicks > 10, "{clicks} clicks");
        assert!(a - b > 1.0, "noise down only {:.1} dB at {bw} Hz, {off} Hz off", a - b);
    }
}
