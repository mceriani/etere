//! Synthetic test signals in the HackRF format (interleaved i8 IQ) and a small
//! audio analyzer. Used by the tests and the benchmark; also handy for an
//! application self-test.

use num_complex::Complex32;
use rustfft::FftPlanner;
use std::f64::consts::PI;

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Modulation {
    /// Unmodulated carrier.
    None,
    /// Frequency modulation by the tone with the given peak deviation.
    Fm { deviation_hz: f64 },
    /// Amplitude modulation by the tone, depth 0..1.
    Am { depth: f64 },
    /// Upper sideband of the tone (a carrier at offset + tone).
    Usb,
    /// Lower sideband of the tone (a carrier at offset - tone).
    Lsb,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SignalSpec {
    pub sample_rate: f64,
    /// Carrier offset from the centre frequency, Hz.
    pub offset_hz: f64,
    /// Peak carrier amplitude, 1.0 = full scale (128 counts).
    pub amplitude: f64,
    pub modulation: Modulation,
    pub tone_hz: f64,
    /// Gaussian noise RMS per component, full-scale units.
    pub noise_rms: f64,
    pub seed: u64,
}

impl Default for SignalSpec {
    fn default() -> Self {
        SignalSpec {
            sample_rate: 2_000_000.0,
            offset_hz: 0.0,
            amplitude: 0.5,
            modulation: Modulation::None,
            tone_hz: 1_000.0,
            noise_rms: 0.0,
            seed: 0x1234_5678,
        }
    }
}

struct Rng(u64);

impl Rng {
    fn next_f64(&mut self) -> f64 {
        // xorshift64*
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        let v = self.0.wrapping_mul(0x2545_F491_4F6C_DD1D);
        ((v >> 11) as f64 + 0.5) / (1u64 << 53) as f64
    }

    fn gauss_pair(&mut self) -> (f64, f64) {
        let u1 = self.next_f64();
        let u2 = self.next_f64();
        let r = (-2.0 * u1.ln()).sqrt();
        let (s, c) = (2.0 * PI * u2).sin_cos();
        (r * c, r * s)
    }
}

fn quantize(v: f64) -> i8 {
    (v * 128.0).round().clamp(-128.0, 127.0) as i8
}

/// Generates `n` complex samples (2*n bytes).
pub fn generate(spec: &SignalSpec, n: usize) -> Vec<i8> {
    let mut out = Vec::with_capacity(2 * n);
    let mut rng = Rng(spec.seed.max(1));
    let fs = spec.sample_rate;
    let wc = 2.0 * PI * spec.offset_hz / fs;
    let wa = 2.0 * PI * spec.tone_hz / fs;
    for i in 0..n {
        let t = i as f64;
        // Reduce phases modulo 2*pi in f64 to keep precision over long signals.
        let pc = (wc * t) % (2.0 * PI);
        let pa = (wa * t) % (2.0 * PI);
        let (amp, phase) = match spec.modulation {
            Modulation::None => (spec.amplitude, pc),
            Modulation::Fm { deviation_hz } => {
                (spec.amplitude, pc + deviation_hz / spec.tone_hz * pa.sin())
            }
            Modulation::Am { depth } => (spec.amplitude * (1.0 + depth * pa.cos()) / (1.0 + depth), pc),
            Modulation::Usb => (spec.amplitude, pc + pa),
            Modulation::Lsb => (spec.amplitude, pc - pa),
        };
        let (s, c) = phase.sin_cos();
        let (nr, ni) = if spec.noise_rms > 0.0 {
            let (a, b) = rng.gauss_pair();
            (a * spec.noise_rms, b * spec.noise_rms)
        } else {
            (0.0, 0.0)
        };
        out.push(quantize(amp * c + nr));
        out.push(quantize(amp * s + ni));
    }
    out
}

/// Result of [`analyze_tone`].
#[derive(Clone, Copy, Debug)]
pub struct ToneReport {
    /// Frequency of the strongest component above 50 Hz (interpolated).
    pub freq_hz: f64,
    /// Power near that peak vs. everything else above 50 Hz, dB.
    pub snr_db: f64,
    /// RMS of the analysed audio.
    pub rms: f64,
}

/// Finds the dominant tone in `audio` and its SNR (Hann-windowed FFT).
pub fn analyze_tone(audio: &[f32], rate: f64) -> ToneReport {
    let n = audio.len();
    assert!(n >= 64, "too little audio to analyse");
    let mut buf: Vec<Complex32> = audio
        .iter()
        .enumerate()
        .map(|(i, &v)| {
            let w = 0.5 - 0.5 * (2.0 * PI * i as f64 / n as f64).cos();
            Complex32::new((v as f64 * w) as f32, 0.0)
        })
        .collect();
    FftPlanner::new().plan_fft_forward(n).process(&mut buf);
    let p: Vec<f64> = buf[..n / 2].iter().map(|c| c.norm_sqr() as f64).collect();
    let bin_hz = rate / n as f64;
    let first = ((50.0 / bin_hz).ceil() as usize).max(1);
    let (k, _) = p
        .iter()
        .enumerate()
        .skip(first)
        .fold((first, -1.0), |best, (i, &v)| if v > best.1 { (i, v) } else { best });
    let delta = if k > 0 && k + 1 < p.len() {
        let (a, b, c) = (p[k - 1].sqrt(), p[k].sqrt(), p[k + 1].sqrt());
        let d = a - 2.0 * b + c;
        if d.abs() > 0.0 {
            0.5 * (a - c) / d
        } else {
            0.0
        }
    } else {
        0.0
    };
    let span = 4;
    let sig: f64 = p[k.saturating_sub(span)..(k + span + 1).min(p.len())].iter().sum();
    let total: f64 = p[first..].iter().sum();
    let noise = (total - sig).max(1e-30);
    let rms = (audio.iter().map(|&v| (v as f64) * (v as f64)).sum::<f64>() / n as f64).sqrt();
    ToneReport {
        freq_hz: (k as f64 + delta) * bin_hz,
        snr_db: 10.0 * (sig / noise).log10(),
        rms,
    }
}

// ---------------------------------------------------------------------------
// Speech- and programme-like modulation (used by the classifier tests).
// ---------------------------------------------------------------------------

use num_complex::Complex64;

/// Audio used by [`generate_modulated`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Audio {
    /// A single cosine.
    Tone { hz: f64 },
    /// Speech-like: voiced harmonics (pitch 95-180 Hz, 1/k amplitudes, so the
    /// long-term spectrum falls toward high frequencies like real speech) plus
    /// a little noise, band-limited to 300-2700 Hz, with a syllabic envelope
    /// (120-300 ms syllables, short gaps, pauses). Peak 1.
    Speech,
    /// Programme-like (broadcast music): chords of decaying harmonic notes,
    /// percussive noise bursts and a pink-ish bed, band-limited to 15 kHz. Peak 1.
    Programme,
    /// Stereo broadcast multiplex: programme (scaled to 0.9) gated off for
    /// `quiet_fraction` of the time in 100-400 ms passages, plus the 19 kHz
    /// pilot at 0.1 (7.5 kHz deviation at 75 kHz), always on. Use with FM.
    Broadcast { quiet_fraction: f64 },
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ModulatedSpec {
    pub sample_rate: f64,
    /// Carrier (or suppressed carrier, for SSB) offset from the centre, Hz.
    pub offset_hz: f64,
    /// Mean power of the modulated signal, `E|z|^2` (1.0 = full scale).
    pub power: f64,
    pub modulation: Modulation,
    pub audio: Audio,
    /// Gaussian noise RMS per component, full-scale units.
    pub noise_rms: f64,
    pub seed: u64,
}

impl Default for ModulatedSpec {
    fn default() -> Self {
        ModulatedSpec {
            sample_rate: 8_000_000.0,
            offset_hz: 0.0,
            power: 0.01,
            modulation: Modulation::None,
            audio: Audio::Speech,
            noise_rms: 0.0,
            seed: 1,
        }
    }
}

/// Noise RMS per component that gives `snr_db` for a signal of mean power
/// `signal_power` measured in `bandwidth_hz` (noise is white over `sample_rate`).
pub fn noise_rms_for_snr(signal_power: f64, sample_rate: f64, bandwidth_hz: f64, snr_db: f64) -> f64 {
    let noise_in_band = signal_power / 10f64.powf(snr_db / 10.0);
    (noise_in_band * sample_rate / bandwidth_hz / 2.0).sqrt()
}

/// Signal power that gives `snr_db` in `bandwidth_hz` with the given noise.
pub fn power_for_snr(noise_rms: f64, sample_rate: f64, bandwidth_hz: f64, snr_db: f64) -> f64 {
    2.0 * noise_rms * noise_rms * bandwidth_hz / sample_rate * 10f64.powf(snr_db / 10.0)
}

/// Catmull-Rom interpolation of `x` (rate `r_in`) at `n` points of rate `r_out`.
fn interp_real(x: &[f64], r_in: f64, r_out: f64, n: usize) -> Vec<f64> {
    let at = |i: isize| x[i.clamp(0, x.len() as isize - 1) as usize];
    (0..n)
        .map(|j| {
            let t = j as f64 * r_in / r_out;
            let k = t.floor() as isize;
            let u = t - k as f64;
            let (p0, p1, p2, p3) = (at(k - 1), at(k), at(k + 1), at(k + 2));
            p1 + 0.5 * u * (p2 - p0 + u * (2.0 * p0 - 5.0 * p1 + 4.0 * p2 - p3 + u * (3.0 * (p1 - p2) + p3 - p0)))
        })
        .collect()
}

fn fir_apply(x: &[f64], h: &[f64]) -> Vec<f64> {
    let d = h.len() / 2;
    (0..x.len())
        .map(|i| {
            let mut s = 0.0;
            for (k, &c) in h.iter().enumerate() {
                let j = i as isize + d as isize - k as isize;
                if j >= 0 && (j as usize) < x.len() {
                    s += c * x[j as usize];
                }
            }
            s
        })
        .collect()
}

fn normalize_peak(x: &mut [f64]) {
    let p = x.iter().fold(0.0f64, |m, v| m.max(v.abs()));
    if p > 0.0 {
        for v in x {
            *v /= p;
        }
    }
}

fn bandpass(rate: f64, lo: f64, hi: f64, transition: f64) -> Vec<f64> {
    let n = crate::fir::kaiser_taps(50.0, transition / rate) | 1;
    let a = crate::fir::lowpass(hi / rate, n, 50.0);
    let b = crate::fir::lowpass(lo / rate, n, 50.0);
    a.iter().zip(&b).map(|(&x, &y)| x as f64 - y as f64).collect()
}

/// Speech-like audio at `rate`, `n` samples, peak 1 (see [`Audio::Speech`]).
pub fn speech(rate: f64, n: usize, seed: u64) -> Vec<f32> {
    const R: f64 = 16_000.0;
    let n16 = (n as f64 * R / rate).ceil() as usize + 4;
    let mut rng = Rng(seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1);
    let mut env = vec![0.0f64; n16];
    let mut f0 = vec![120.0f64; n16];
    let mut syl = vec![0u32; n16];
    let ms = |v: f64| (v * R / 1000.0) as usize;
    let mut t = ms(20.0 + 80.0 * rng.next_f64());
    let mut syll = 0;
    while t < n16 {
        if syll > 0 && syll % 5 == 0 && rng.next_f64() < 0.7 {
            t += ms(250.0 + 300.0 * rng.next_f64());
        }
        let dur = ms(120.0 + 180.0 * rng.next_f64());
        let amp = 0.7 + 0.3 * rng.next_f64();
        let p0 = 95.0 + 85.0 * rng.next_f64();
        let glide = (rng.next_f64() - 0.5) * 30.0;
        for k in 0..dur {
            if t + k >= n16 {
                break;
            }
            let u = k as f64 / dur as f64;
            env[t + k] = amp * (PI * u).sin().sqrt();
            f0[t + k] = p0 + glide * u;
            syl[t + k] = syll as u32 + 1;
        }
        t += dur + ms(30.0 + 90.0 * rng.next_f64());
        syll += 1;
    }
    // Harmonic phases are random (re-drawn per syllable), like a real vocal
    // tract output, instead of a peaky in-phase pulse train.
    let mut phase = 0.0f64;
    let mut src = vec![0.0f64; n16];
    let mut ph = [0.0f64; 40];
    let mut cur = u32::MAX;
    for i in 0..n16 {
        if syl[i] != cur {
            cur = syl[i];
            for p in ph.iter_mut() {
                *p = 2.0 * PI * rng.next_f64();
            }
        }
        phase = (phase + 2.0 * PI * f0[i] / R) % (2.0 * PI);
        let kmax = ((3400.0 / f0[i]) as usize).min(ph.len());
        let mut v = 0.0;
        for k in 1..=kmax {
            v += (k as f64 * phase + ph[k - 1]).cos() / k as f64;
        }
        let (g, _) = rng.gauss_pair();
        src[i] = env[i] * (v + 0.15 * g);
    }
    let bp = bandpass(R, 300.0, 2700.0, 200.0);
    let mut y = fir_apply(&src, &bp);
    // Transmitter-style speech processing: soft limiter, then band-limit again.
    normalize_peak(&mut y);
    for v in &mut y {
        *v = (2.5 * *v).tanh();
    }
    let mut y = fir_apply(&y, &bp);
    normalize_peak(&mut y);
    let out = if rate == R { y } else { interp_real(&y, R, rate, n) };
    out.into_iter().take(n).map(|v| v as f32).collect()
}

/// Programme-like audio at `rate`, `n` samples, peak 1 (see [`Audio::Programme`]).
pub fn programme(rate: f64, n: usize, seed: u64) -> Vec<f32> {
    const R: f64 = 48_000.0;
    let n48 = (n as f64 * R / rate).ceil() as usize + 4;
    let mut rng = Rng(seed.wrapping_mul(0xD1B5_4A32_D192_ED03) | 1);
    let mut y = vec![0.0f64; n48];
    // Chords.
    let mut t = 0usize;
    while t < n48 {
        let len = (R * (0.15 + 0.25 * rng.next_f64())) as usize;
        for _ in 0..3 {
            let f = 110.0 * 2f64.powf(3.0 * rng.next_f64());
            let a = 0.3 + 0.7 * rng.next_f64();
            let tau = 0.2 + 0.4 * rng.next_f64();
            let end = (t + 2 * len).min(n48);
            for (j, yi) in y[t..end].iter_mut().enumerate() {
                let s = j as f64 / R;
                let e = a * (-s / tau).exp();
                let mut v = 0.0;
                for k in 1..=8 {
                    if f * k as f64 > 15_000.0 {
                        break;
                    }
                    v += (2.0 * PI * f * k as f64 * s).sin() / k as f64;
                }
                *yi += e * v;
            }
        }
        t += len;
    }
    // Percussion and a pink-ish bed.
    let mut lp = 0.0;
    let beat = (R * (0.4 + 0.2 * rng.next_f64())) as usize;
    for (i, v) in y.iter_mut().enumerate() {
        let (g, h) = rng.gauss_pair();
        lp += 0.25 * (g - lp);
        let since = i % beat;
        let hit = (-(since as f64) / (0.03 * R)).exp();
        *v += 0.4 * lp + 0.05 * h + 0.8 * hit * g;
    }
    let ntaps = crate::fir::kaiser_taps(50.0, 2000.0 / R) | 1;
    let h: Vec<f64> = crate::fir::lowpass(15_000.0 / R, ntaps, 50.0).into_iter().map(|v| v as f64).collect();
    let mut y = fir_apply(&y, &h);
    // Remove DC.
    let mean = y.iter().sum::<f64>() / y.len() as f64;
    for v in &mut y {
        *v -= mean;
    }
    normalize_peak(&mut y);
    let out = if rate == R { y } else { interp_real(&y, R, rate, n) };
    out.into_iter().take(n).map(|v| v as f32).collect()
}

/// Analytic signal of a real sequence (FFT method).
fn analytic(a: &[f64]) -> Vec<Complex64> {
    let n = a.len();
    let mut buf: Vec<Complex64> = a.iter().map(|&v| Complex64::new(v, 0.0)).collect();
    let mut planner = FftPlanner::<f64>::new();
    planner.plan_fft_forward(n).process(&mut buf);
    for (k, b) in buf.iter_mut().enumerate() {
        if k == 0 || (n.is_multiple_of(2) && k == n / 2) {
            continue;
        }
        if k < n.div_ceil(2) {
            *b *= 2.0;
        } else {
            *b = Complex64::new(0.0, 0.0);
        }
    }
    planner.plan_fft_inverse(n).process(&mut buf);
    for b in &mut buf {
        *b /= n as f64;
    }
    buf
}

/// Generates `n` complex samples (2*n bytes) of a carrier modulated by
/// speech-, programme- or tone-like audio. FM with deviation above 20 kHz is
/// treated as broadcast FM (baseband built at 1.2 MHz), everything else at
/// 96 kHz; the baseband is then interpolated to `sample_rate`.
/// For USB/LSB `offset_hz` is the suppressed carrier.
pub fn generate_modulated(spec: &ModulatedSpec, n: usize) -> Vec<i8> {
    let (mut z, rb) = modulated_baseband(spec, n);
    emit(&mut z, rb, spec.sample_rate, spec.offset_hz, spec.power, spec.noise_rms, spec.seed, n)
}

fn modulated_baseband(spec: &ModulatedSpec, n: usize) -> (Vec<Complex64>, f64) {
    let fs = spec.sample_rate;
    let wide = matches!(spec.modulation, Modulation::Fm { deviation_hz } if deviation_hz > 20_000.0);
    let rb = if wide { 1_200_000.0f64 } else { 96_000.0f64 }.min(fs);
    let nb = (n as f64 * rb / fs).ceil() as usize + 8;
    let audio: Vec<f64> = match spec.audio {
        Audio::Tone { hz } => (0..nb).map(|i| (2.0 * PI * hz * i as f64 / rb).cos()).collect(),
        Audio::Speech => speech(rb, nb, spec.seed).into_iter().map(|v| v as f64).collect(),
        Audio::Programme => programme(rb, nb, spec.seed).into_iter().map(|v| v as f64).collect(),
        Audio::Broadcast { quiet_fraction } => {
            let prog = programme(rb, nb, spec.seed);
            let mut rng = Rng(spec.seed.wrapping_mul(0x94D0_49BB_1331_11EB) | 1);
            let mut on = true;
            let mut left = 0usize;
            (0..nb)
                .map(|i| {
                    if left == 0 {
                        on = rng.next_f64() >= quiet_fraction;
                        left = ((0.1 + 0.3 * rng.next_f64()) * rb) as usize;
                    }
                    left -= 1;
                    let pilot = 0.1 * (2.0 * PI * 19_000.0 * i as f64 / rb).cos();
                    if on { 0.9 * prog[i] as f64 + pilot } else { pilot }
                })
                .collect()
        }
    };
    let z: Vec<Complex64> = match spec.modulation {
        Modulation::None => vec![Complex64::new(1.0, 0.0); nb],
        Modulation::Fm { deviation_hz } => {
            let mut ph = 0.0f64;
            audio
                .iter()
                .map(|&a| {
                    ph = (ph + 2.0 * PI * deviation_hz * a / rb) % (2.0 * PI);
                    Complex64::from_polar(1.0, ph)
                })
                .collect()
        }
        Modulation::Am { depth } => audio.iter().map(|&a| Complex64::new(1.0 + depth * a, 0.0)).collect(),
        Modulation::Usb => analytic(&audio),
        Modulation::Lsb => analytic(&audio).into_iter().map(|c| c.conj()).collect(),
    };
    (z, rb)
}

/// Scales baseband `z` (rate `rb`) to mean power `power`, interpolates it to
/// `fs`, shifts it to `offset_hz`, adds noise and quantizes to i8 IQ.
#[allow(clippy::too_many_arguments)]
fn emit(z: &mut [Complex64], rb: f64, fs: f64, offset_hz: f64, power: f64, noise_rms: f64, seed: u64, n: usize) -> Vec<i8> {
    let x = render(z, rb, fs, offset_hz, power, n);
    finish(&x, noise_rms, seed)
}

/// Scales, interpolates and frequency-shifts baseband `z` to `n` samples at `fs`.
fn render(z: &mut [Complex64], rb: f64, fs: f64, offset_hz: f64, power: f64, n: usize) -> Vec<Complex64> {
    let nb = z.len();
    let p = z.iter().map(|c| c.norm_sqr()).sum::<f64>() / nb.max(1) as f64;
    let scale = if p > 0.0 { (power / p).sqrt() } else { 0.0 };
    for c in z.iter_mut() {
        *c *= scale;
    }
    let step = Complex64::from_polar(1.0, 2.0 * PI * offset_hz / fs);
    let mut rot = Complex64::new(1.0, 0.0);
    let at = |i: isize| z[i.clamp(0, nb as isize - 1) as usize];
    let mut out = Vec::with_capacity(n);
    for i in 0..n {
        let t = i as f64 * rb / fs;
        let k = t.floor() as isize;
        let u = t - k as f64;
        let (p0, p1, p2, p3) = (at(k - 1), at(k), at(k + 1), at(k + 2));
        let v = p1 + (p2 - p0 + (p0 * 2.0 - p1 * 5.0 + p2 * 4.0 - p3 + ((p1 - p2) * 3.0 + p3 - p0) * u) * u) * (0.5 * u);
        out.push(v * rot);
        rot *= step;
        if i % 4096 == 4095 {
            rot /= rot.norm();
        }
    }
    out
}

/// Adds complex Gaussian noise (RMS per component) and quantizes to i8 IQ.
fn finish(x: &[Complex64], noise_rms: f64, seed: u64) -> Vec<i8> {
    let mut rng = Rng((seed ^ 0x5DEE_CE66_D1CE_4E5B) | 1);
    let mut out = Vec::with_capacity(2 * x.len());
    for s in x {
        let (nr, ni) = if noise_rms > 0.0 {
            let (a, b) = rng.gauss_pair();
            (a * noise_rms, b * noise_rms)
        } else {
            (0.0, 0.0)
        };
        out.push(quantize(s.re + nr));
        out.push(quantize(s.im + ni));
    }
    out
}

/// Linear digital modulations for the classifier tests.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DigitalKind {
    /// pi/4-shifted differential QPSK (TETRA, 18 000 symbols/s).
    Pi4Dqpsk,
    /// Plain QPSK.
    Qpsk,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DigitalSpec {
    pub sample_rate: f64,
    pub offset_hz: f64,
    /// Mean power of the signal (1.0 = full scale).
    pub power: f64,
    pub kind: DigitalKind,
    pub symbol_rate: f64,
    /// Root-raised-cosine roll-off (TETRA: 0.35).
    pub rolloff: f64,
    pub noise_rms: f64,
    pub seed: u64,
}

impl DigitalSpec {
    /// A continuous TETRA-like downlink carrier.
    pub fn tetra(sample_rate: f64, offset_hz: f64, power: f64, noise_rms: f64, seed: u64) -> Self {
        DigitalSpec {
            sample_rate,
            offset_hz,
            power,
            kind: DigitalKind::Pi4Dqpsk,
            symbol_rate: 18_000.0,
            rolloff: 0.35,
            noise_rms,
            seed,
        }
    }
}

/// Root-raised-cosine impulse response at `t` symbols.
fn rrc(t: f64, a: f64) -> f64 {
    if t.abs() < 1e-9 {
        return 1.0 - a + 4.0 * a / PI;
    }
    if a > 0.0 && ((4.0 * a * t).abs() - 1.0).abs() < 1e-9 {
        let x = PI / (4.0 * a);
        return a / 2f64.sqrt() * ((1.0 + 2.0 / PI) * x.sin() + (1.0 - 2.0 / PI) * x.cos());
    }
    let num = (PI * t * (1.0 - a)).sin() + 4.0 * a * t * (PI * t * (1.0 + a)).cos();
    num / (PI * t * (1.0 - (4.0 * a * t).powi(2)))
}

/// Generates `n` complex samples of a continuous RRC-shaped PSK carrier.
pub fn generate_digital(spec: &DigitalSpec, n: usize) -> Vec<i8> {
    let (mut z, rb) = digital_baseband(spec, n);
    emit(&mut z, rb, spec.sample_rate, spec.offset_hz, spec.power, spec.noise_rms, spec.seed, n)
}

fn digital_baseband(spec: &DigitalSpec, n: usize) -> (Vec<Complex64>, f64) {
    const OS: usize = 8;
    const SPAN: usize = 8;
    let fs = spec.sample_rate;
    let rb = spec.symbol_rate * OS as f64;
    let nb = (n as f64 * rb / fs).ceil() as usize + 8;
    let nsym = nb / OS + 2 * SPAN + 2;
    let mut rng = Rng(spec.seed.wrapping_mul(0xA24B_AED4_963E_E407) | 1);
    let mut phase = 0.0f64;
    let syms: Vec<Complex64> = (0..nsym)
        .map(|_| {
            let d = (rng.next_f64() * 4.0) as u32 % 4;
            match spec.kind {
                DigitalKind::Pi4Dqpsk => {
                    phase += [PI / 4.0, 3.0 * PI / 4.0, -3.0 * PI / 4.0, -PI / 4.0][d as usize];
                    Complex64::from_polar(1.0, phase)
                }
                DigitalKind::Qpsk => Complex64::from_polar(1.0, PI / 4.0 + d as f64 * PI / 2.0),
            }
        })
        .collect();
    let taps: Vec<f64> = (0..=2 * SPAN * OS)
        .map(|k| rrc((k as f64 - (SPAN * OS) as f64) / OS as f64, spec.rolloff))
        .collect();
    let mut z = vec![Complex64::new(0.0, 0.0); nb];
    for (i, zi) in z.iter_mut().enumerate() {
        // Upsampled symbol stream (one non-zero every OS samples) through the RRC.
        let j = i + SPAN * OS;
        let mut acc = Complex64::new(0.0, 0.0);
        let first = j % OS;
        let mut k = first;
        while k < taps.len() && k <= j {
            let s = (j - k) / OS;
            acc += syms[s] * taps[k];
            k += OS;
        }
        *zi = acc;
    }
    (z, rb)
}

/// Frame structures of the 4FSK test signals (constants and layouts from
/// [`crate::fsk4`]).
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Fsk4Frames {
    /// DMR repeater outbound, continuous: slot 1 carries voice superframes
    /// (BS voice sync in burst A, the EMB with the colour code in bursts
    /// B-F), slot 2 idle data bursts (BS data sync, slot type with the
    /// colour code); a 12-symbol CACH before every burst.
    DmrBs { cc: u8 },
    /// DMR repeater outbound with data and signalling only: both slots
    /// carry data bursts (BS data sync, slot type with the colour code),
    /// never a voice sync.
    DmrBsData { cc: u8 },
    /// DMR mobile voice: one slot, a 132-symbol burst every 60 ms, carrier
    /// off in between; a voice header (MS data sync, slot type) and then
    /// voice superframes (MS voice sync in burst A, EMB in B-F).
    DmrMs { cc: u8 },
    /// dPMR: an FS1 header frame, then superframes of four 80 ms frames
    /// with FS2 at the start of frames 1 and 3.
    Dpmr,
    /// NXDN 6.25 kHz: 80 ms frames, each starting with the FSW.
    Nxdn,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Fsk4Spec {
    pub sample_rate: f64,
    pub offset_hz: f64,
    /// Mean power while the carrier is on (1.0 = full scale).
    pub power: f64,
    pub frames: Fsk4Frames,
    /// Symbols of the frame structure skipped at the start (where in the
    /// transmission the signal begins).
    pub start_symbol: usize,
    /// Scale of the deviation (1.0 = the standard's).
    pub deviation_scale: f64,
    pub noise_rms: f64,
    pub seed: u64,
}

impl Fsk4Spec {
    pub fn new(sample_rate: f64, offset_hz: f64, power: f64, frames: Fsk4Frames, seed: u64) -> Self {
        Fsk4Spec { sample_rate, offset_hz, power, frames, start_symbol: 0, deviation_scale: 1.0, noise_rms: 0.0, seed }
    }

    pub fn symbol_rate(&self) -> f64 {
        match self.frames {
            Fsk4Frames::DmrBs { .. } | Fsk4Frames::DmrBsData { .. } | Fsk4Frames::DmrMs { .. } => crate::fsk4::DMR_SYMBOL_RATE,
            _ => crate::fsk4::FDMA_SYMBOL_RATE,
        }
    }

    fn outer_deviation(&self) -> f64 {
        self.deviation_scale
            * match self.frames {
                Fsk4Frames::DmrBs { .. } | Fsk4Frames::DmrBsData { .. } | Fsk4Frames::DmrMs { .. } => crate::fsk4::DMR_OUTER_DEVIATION_HZ,
                _ => crate::fsk4::FDMA_OUTER_DEVIATION_HZ,
            }
    }
}

/// Symbol stream of a 4FSK test signal: levels (+-1, +-3), 0 = carrier off.
pub fn fsk4_symbols(frames: Fsk4Frames, start: usize, n: usize, seed: u64) -> Vec<i8> {
    use crate::fsk4::{bits_to_levels, emb, slot_type, sync_word, SyncKind};
    let mut rng = Rng(seed.wrapping_mul(0xD6E8_FEB8_6659_FD93) | 1);
    let mut rnd = |k: usize, v: &mut Vec<i8>| {
        for _ in 0..k {
            v.push([3, 1, -1, -3][(rng.next_f64() * 4.0) as usize % 4]);
        }
    };
    let sync = |k: SyncKind| {
        let (b, n) = sync_word(k);
        bits_to_levels(b, n)
    };
    let mut v: Vec<i8> = Vec::with_capacity(start + n + 400);
    let mut burst = 0usize;
    while v.len() < start + n {
        match frames {
            Fsk4Frames::DmrBs { cc } => {
                rnd(12, &mut v); // CACH
                if burst.is_multiple_of(2) {
                    rnd(54, &mut v);
                    let a = (burst / 2) % 6;
                    if a == 0 {
                        v.extend(sync(SyncKind::BsVoice));
                    } else {
                        let e = bits_to_levels(emb(cc, false, if a == 1 { 1 } else { 3 }) as u64, 8);
                        v.extend_from_slice(&e[..4]);
                        rnd(16, &mut v);
                        v.extend_from_slice(&e[4..]);
                    }
                    rnd(54, &mut v);
                } else {
                    let st = bits_to_levels(slot_type(cc, 9) as u64, 10);
                    rnd(49, &mut v);
                    v.extend_from_slice(&st[..5]);
                    v.extend(sync(SyncKind::BsData));
                    v.extend_from_slice(&st[5..]);
                    rnd(49, &mut v);
                }
            }
            Fsk4Frames::DmrBsData { cc } => {
                rnd(12, &mut v); // CACH
                let st = bits_to_levels(slot_type(cc, 3 + (burst % 2) as u8) as u64, 10);
                rnd(49, &mut v);
                v.extend_from_slice(&st[..5]);
                v.extend(sync(SyncKind::BsData));
                v.extend_from_slice(&st[5..]);
                rnd(49, &mut v);
            }
            Fsk4Frames::DmrMs { cc } => {
                if burst == 0 {
                    let st = bits_to_levels(slot_type(cc, 1) as u64, 10);
                    rnd(49, &mut v);
                    v.extend_from_slice(&st[..5]);
                    v.extend(sync(SyncKind::MsData));
                    v.extend_from_slice(&st[5..]);
                    rnd(49, &mut v);
                } else {
                    rnd(54, &mut v);
                    let a = (burst - 1) % 6;
                    if a == 0 {
                        v.extend(sync(SyncKind::MsVoice));
                    } else {
                        let e = bits_to_levels(emb(cc, false, if a == 1 { 1 } else { 3 }) as u64, 8);
                        v.extend_from_slice(&e[..4]);
                        rnd(16, &mut v);
                        v.extend_from_slice(&e[4..]);
                    }
                    rnd(54, &mut v);
                }
                v.extend(std::iter::repeat_n(0, 156));
            }
            Fsk4Frames::Dpmr => {
                if burst == 0 {
                    v.extend(sync(SyncKind::Fs1));
                    rnd(168, &mut v);
                } else if (burst - 1).is_multiple_of(2) {
                    v.extend(sync(SyncKind::Fs2));
                    rnd(180, &mut v);
                } else {
                    rnd(192, &mut v);
                }
            }
            Fsk4Frames::Nxdn => {
                v.extend(sync(SyncKind::Fsw));
                rnd(182, &mut v);
            }
        }
        burst += 1;
    }
    v.drain(..start);
    v.truncate(n);
    v
}

fn fsk4_baseband(spec: &Fsk4Spec, n: usize) -> (Vec<Complex64>, f64) {
    const OS: usize = 32;
    const SPAN: isize = 6;
    let rs = spec.symbol_rate();
    let rb = rs * OS as f64;
    let nb = (n as f64 * rb / spec.sample_rate).ceil() as usize + 8;
    let nsym = nb / OS + 2;
    let syms = fsk4_symbols(spec.frames, spec.start_symbol, nsym + 2 * SPAN as usize, spec.seed);
    let unit = spec.outer_deviation() / 3.0;
    let taps: Vec<f64> = (-SPAN * OS as isize..=SPAN * OS as isize).map(|k| crate::fsk4::rrc(k as f64 / OS as f64, crate::fsk4::ROLLOFF)).collect();
    let mut z = Vec::with_capacity(nb);
    let mut ph = 0.0f64;
    for i in 0..nb {
        // Impulses at the symbol instants (offset by SPAN symbols) through the RRC.
        let j = i as isize + SPAN * OS as isize;
        let (mut f, mut env, mut wsum) = (0.0f64, 0.0f64, 0.0f64);
        let first = j.rem_euclid(OS as isize);
        let mut k = first;
        while k < taps.len() as isize && k <= j {
            let s = ((j - k) / OS as isize) as usize;
            let l = syms.get(s).copied().unwrap_or(0);
            f += l as f64 * taps[k as usize];
            let w = taps[k as usize].abs();
            env += if l != 0 { w } else { 0.0 };
            wsum += w;
            k += OS as isize;
        }
        ph = (ph + 2.0 * PI * unit * f / rb) % (2.0 * PI);
        let a = if wsum > 0.0 { (env / wsum).clamp(0.0, 1.0) } else { 0.0 };
        z.push(Complex64::from_polar(a, ph));
    }
    (z, rb)
}

/// Generates `n` samples of a 4FSK test signal (see [`Fsk4Frames`]).
pub fn generate_fsk4(spec: &Fsk4Spec, n: usize) -> Vec<i8> {
    let (mut z, rb) = fsk4_baseband(spec, n);
    // `power` is the power while on: scale against the on-fraction.
    let on = z.iter().filter(|c| c.norm_sqr() > 0.5).count().max(1) as f64 / z.len().max(1) as f64;
    emit(&mut z, rb, spec.sample_rate, spec.offset_hz, spec.power * on, spec.noise_rms, spec.seed, n)
}

/// One component of [`generate_mixture`]. Its own `noise_rms` is ignored.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Part {
    Modulated(ModulatedSpec),
    Digital(DigitalSpec),
    Fsk4(Fsk4Spec),
}

/// Several signals summed before noise and quantization (so weak components
/// next to strong ones are represented correctly). `sample_rate` of every
/// part must equal `sample_rate`.
pub fn generate_mixture(sample_rate: f64, parts: &[Part], noise_rms: f64, seed: u64, n: usize) -> Vec<i8> {
    let mut acc = vec![Complex64::new(0.0, 0.0); n];
    for part in parts {
        let (mut z, rb, off, pw) = match part {
            Part::Modulated(m) => {
                let (z, rb) = modulated_baseband(m, n);
                (z, rb, m.offset_hz, m.power)
            }
            Part::Digital(d) => {
                let (z, rb) = digital_baseband(d, n);
                (z, rb, d.offset_hz, d.power)
            }
            Part::Fsk4(d) => {
                let (z, rb) = fsk4_baseband(d, n);
                let on = z.iter().filter(|c| c.norm_sqr() > 0.5).count().max(1) as f64 / z.len().max(1) as f64;
                (z, rb, d.offset_hz, d.power * on)
            }
        };
        let x = render(&mut z, rb, sample_rate, off, pw, n);
        for (a, b) in acc.iter_mut().zip(&x) {
            *a += b;
        }
    }
    finish(&acc, noise_rms, seed)
}

/// Channel measurement of a captured window for [`weaken_to_snr`]: the
/// signal excess in `chan_hz` around `offset_hz`, the noise per bin beside it
/// (15-40 kHz away) and the noise per bin of the whole band (median), from
/// averaged Blackman-Harris spectra of 65536 points.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ChannelMeasure {
    pub signal: f64,
    pub noise_local: f64,
    pub noise_global: f64,
    pub bin_hz: f64,
}

impl ChannelMeasure {
    /// Channel S/N of the measured window, dB.
    pub fn snr_db(&self, chan_hz: f64) -> f64 {
        10.0 * (self.signal / (self.noise_local * chan_hz / self.bin_hz)).max(1e-9).log10()
    }
}

const MEASURE_N: usize = 65536;
/// Blackman-Harris: sum of w^2 / N.
const BH_POWER: f64 = 0.2580;

pub fn measure_channel(iq: &[i8], rate: f64, offset_hz: f64, chan_hz: f64) -> ChannelMeasure {
    const N: usize = MEASURE_N;
    let fft = FftPlanner::<f32>::new().plan_fft_forward(N);
    let w: Vec<f32> = (0..N)
        .map(|i| {
            let t = 2.0 * PI * i as f64 / N as f64;
            (0.35875 - 0.48829 * t.cos() + 0.14128 * (2.0 * t).cos() - 0.01168 * (3.0 * t).cos()) as f32
        })
        .collect();
    let len = iq.len() / 2;
    let frames = (len / N).clamp(1, 12);
    let stride = if frames > 1 { (len - N) / (frames - 1) } else { 0 };
    let mut acc = vec![0f64; N];
    let mut buf = vec![Complex32::new(0.0, 0.0); N];
    for k in 0..frames {
        let s0 = k * stride;
        for i in 0..N {
            buf[i] = Complex32::new(iq[2 * (s0 + i)] as f32 * w[i], iq[2 * (s0 + i) + 1] as f32 * w[i]);
        }
        fft.process(&mut buf);
        for (a, b) in acc.iter_mut().zip(&buf) {
            *a += b.norm_sqr() as f64;
        }
    }
    let bin = rate / N as f64;
    let f = |i: usize| if i < N / 2 { i as f64 * bin } else { (i as f64 - N as f64) * bin };
    let mut near: Vec<f64> = (0..N).filter(|&i| (15e3..40e3).contains(&(f(i) - offset_hz).abs())).map(|i| acc[i]).collect();
    near.sort_by(f64::total_cmp);
    let noise_local = near[near.len() / 2];
    let mut all = acc.clone();
    all.sort_by(f64::total_cmp);
    let noise_global = all[N / 2];
    let signal: f64 = (0..N).filter(|&i| (f(i) - offset_hz).abs() <= chan_hz / 2.0).map(|i| acc[i] - noise_local).sum();
    ChannelMeasure { signal: signal.max(0.0), noise_local, noise_global, bin_hz: bin }
}

/// A weaker copy of a captured signal at the same converter noise level:
/// the capture is scaled by `a < 1` and white Gaussian noise is added so the
/// band's total noise power stays what the board delivered
/// (`sigma_add^2 = sigma0^2 (1 - a^2)`), then rounded back to i8. The
/// converter sees the same noise and dither as on the board: this is a
/// weaker signal at the same gain, not a noisier receiver. `a` is chosen for
/// a channel S/N of `snr_db` in `chan_hz` (from `m`, measured on the part of
/// the window holding the signal). Returns the stream and `a`.
pub fn weaken_to_snr(iq: &[i8], m: &ChannelMeasure, chan_hz: f64, snr_db: f64, seed: u64) -> (Vec<i8>, f64) {
    let nb = chan_hz / m.bin_hz;
    let t = 10f64.powf(snr_db / 10.0);
    let (s, nl, g) = (m.signal, m.noise_local, m.noise_global);
    let a2 = (t * nb * g / (s + t * nb * (g - nl)).max(1e-30)).clamp(0.0, 1.0);
    let a = a2.sqrt();
    // Global noise per bin -> per-component variance: E|X|^2 = 2 var N BH_POWER.
    let sd = (g / (2.0 * MEASURE_N as f64 * BH_POWER) * (1.0 - a2)).max(0.0).sqrt();
    let mut r = Rng(seed | 1);
    let mut out = Vec::with_capacity(iq.len());
    for p in iq.as_chunks::<2>().0 {
        let (u1, u2) = (r.next_f64(), r.next_f64());
        let rr = (-2.0 * u1.ln()).sqrt() * sd;
        let th = 2.0 * PI * u2;
        for (v, n) in [(p[0], rr * th.cos()), (p[1], rr * th.sin())] {
            out.push((a * v as f64 + n).round().clamp(-127.0, 127.0) as i8);
        }
    }
    (out, a)
}

#[cfg(test)]
mod modulated_tests {
    use super::*;

    #[test]
    fn speech_is_band_limited_and_tilted() {
        let x = speech(16_000.0, 32_000, 3);
        let n = x.len();
        let mut buf: Vec<Complex32> = x.iter().map(|&v| Complex32::new(v, 0.0)).collect();
        FftPlanner::new().plan_fft_forward(n).process(&mut buf);
        let band = |lo: f64, hi: f64| -> f64 {
            let a = (lo / 16_000.0 * n as f64) as usize;
            let b = (hi / 16_000.0 * n as f64) as usize;
            buf[a..b].iter().map(|c| c.norm_sqr() as f64).sum::<f64>()
        };
        let low = band(300.0, 1100.0);
        let high = band(1900.0, 2700.0);
        let out = band(3200.0, 7900.0) + band(5.0, 150.0);
        assert!(10.0 * (low / high).log10() > 6.0, "tilt");
        assert!(10.0 * ((low + high) / out).log10() > 40.0, "out of band");
    }

    #[test]
    fn usb_occupies_upper_side_only() {
        let s = ModulatedSpec { sample_rate: 1_000_000.0, modulation: Modulation::Usb, power: 0.003, ..ModulatedSpec::default() };
        let iq = generate_modulated(&s, 1 << 18);
        let mut buf: Vec<Complex32> = iq.as_chunks::<2>().0.iter().map(|p| Complex32::new(p[0] as f32, p[1] as f32)).collect();
        let n = buf.len();
        FftPlanner::new().plan_fft_forward(n).process(&mut buf);
        let bin = |f: f64| ((f / 1e6 * n as f64).round() as isize).rem_euclid(n as isize) as usize;
        let pw = |a: f64, b: f64| (bin(a)..bin(b)).map(|k| buf[k].norm_sqr() as f64).sum::<f64>();
        let up = pw(300.0, 2700.0);
        let down = pw(-2700.0, -300.0);
        assert!(10.0 * (up / down).log10() > 30.0, "up {up} down {down}");
    }
}

