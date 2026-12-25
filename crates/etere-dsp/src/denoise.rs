//! Speech noise reduction on the 48 kHz mono receiver audio.
//!
//! Classic single-channel spectral method: STFT with weighted overlap-add,
//! noise power tracked by minima-controlled recursive averaging (MCRA,
//! Cohen & Berdugo 2002), decision-directed a-priori SNR (Ephraim & Malah)
//! and a Wiener gain with a floor. The floor (set by the
//! strength) keeps the residual noise a quiet copy of the noise instead of
//! "musical" tones.
//!
//! Receiver-specific parts:
//! - exact zeros (closed squelch) are never learned: frames that contain
//!   them leave every tracker untouched, so the state survives a closure;
//! - a noise estimate that is too high (stale, after the squelch reopens on
//!   a quieter channel) is pulled down at once to the tracked minimum;
//! - narrow lines (a tone, two tones, a carrier whistle) are not taken for
//!   noise: the noise estimate of a bin is capped a few dB above the lowest
//!   estimate in its +-400 Hz neighbourhood, and receiver noise is smooth
//!   across frequency;
//! - noise bursts (the FM squelch tail, hiss between transmissions with the
//!   squelch open) are recognised by a level jump over the noise estimate
//!   with a spectrum flat across the speech band (speech never is), and
//!   brought to the floor at once instead of after the ~1 s the minimum
//!   tracker needs.
//!
//! Streaming, any block size, no allocation after construction, constant
//! added delay of `FRAME` samples (21.3 ms) while active. Switching on and
//! off cross-fades between the dry and processed audio; off costs nothing.

use num_complex::Complex32;
use rustfft::{Fft, FftPlanner};
use std::sync::Arc;

/// Audio sample rate the module is tuned for.
pub const RATE: f32 = 48_000.0;
/// STFT frame (samples) = the added delay.
pub const FRAME: usize = 1024;
/// Hop between frames (75 % overlap).
pub const HOP: usize = 256;
/// Dry/processed cross-fade when switching, samples (30 ms).
const XFADE: usize = 1_440;

/// Tunable constants (exposed for the evaluation tools; the defaults are
/// what the receiver uses).
#[derive(Clone, Copy, Debug)]
pub struct Params {
    /// Periodogram time smoothing for the minimum tracker.
    pub alpha_s: f32,
    /// Minimum search sub-window, s (the minimum spans 1-2 of them).
    pub min_window_s: f32,
    /// Speech presence when the smoothed power exceeds the minimum by this.
    pub delta: f32,
    pub alpha_p: f32,
    /// Noise averaging in speech absence.
    pub alpha_d: f32,
    /// Noise estimate capped at this multiple of the tracked minimum (fast
    /// downward adaptation).
    pub kappa_min: f32,
    /// Decision-directed weight.
    pub alpha_dd: f32,
    /// Noise estimate capped at this multiple of the neighbourhood minimum.
    pub tone_cap: f32,
    /// Half-width of that neighbourhood, Hz.
    pub tone_hz: f32,
    /// Gain floor in dB at strength 0 and 1.
    pub floor_light_db: f32,
    pub floor_strong_db: f32,
    /// Noise over-estimation factor at strength 0 and 1.
    pub over_light: f32,
    pub over_strong: f32,
    /// Burst detector: mean level over the noise estimate (0 disables), and
    /// spectral flatness across the speech band.
    pub burst_ratio: f32,
    pub burst_flatness: f32,
    /// ... and power at 300-1000 Hz over 2000-3400 Hz at least this, dB
    /// (hiss is flat there, fricatives rise with frequency).
    pub burst_tilt_db: f32,
}

impl Default for Params {
    fn default() -> Self {
        Params {
            alpha_s: 0.8,
            min_window_s: 0.5,
            delta: 5.0,
            alpha_p: 0.2,
            alpha_d: 0.95,
            kappa_min: 5.0,
            alpha_dd: 0.98,
            tone_cap: 4.0,
            tone_hz: 400.0,
            floor_light_db: -6.0,
            floor_strong_db: -20.0,
            over_light: 1.0,
            over_strong: 1.5,
            burst_ratio: 4.0,
            burst_flatness: 0.68,
            burst_tilt_db: -4.5,
        }
    }
}

/// Speech band used by the burst detector, Hz.
const BAND_LO_HZ: f32 = 300.0;
const BAND_HI_HZ: f32 = 3_400.0;

pub struct Denoiser {
    p: Params,
    frame: usize,
    hop: usize,
    fft: Arc<dyn Fft<f32>>,
    ifft: Arc<dyn Fft<f32>>,
    scratch: Vec<Complex32>,
    buf: Vec<Complex32>,
    win: Vec<f32>,
    /// Last `frame` input samples (oldest first).
    input: Vec<f32>,
    /// Overlap-add accumulator.
    ola: Vec<f32>,
    /// Completed output of the last frame (`hop` samples).
    out: Vec<f32>,
    /// Position inside the current hop.
    pos: usize,
    // Per-bin state (frame / 2 + 1 bins).
    pow: Vec<f32>,
    smooth: Vec<f32>,
    s_min: Vec<f32>,
    s_tmp: Vec<f32>,
    presence: Vec<f32>,
    noise: Vec<f32>,
    capped: Vec<f32>,
    /// Sliding-minimum scratch (van Herk / Gil-Werman).
    run_fwd: Vec<f32>,
    run_bwd: Vec<f32>,
    gain: Vec<f32>,
    /// Decision-directed memory: |A|^2 / noise of the previous frame.
    prev_snr: Vec<f32>,
    min_count: usize,
    min_len: usize,
    initialised: bool,
    band: (usize, usize),
    /// Burst detector sub-bands: low is [band.0, split.0), high is
    /// [split.1, band.1].
    split: (usize, usize),
    tone_bins: usize,
    // Control.
    strength: Option<f32>,
    /// Gain floor and over-estimation in use (follow the strength per frame).
    floor: f32,
    over: f32,
    /// Running: STFT active (on, or fading out).
    running: bool,
    /// Samples since the STFT started (the output is valid after `frame`).
    warm: usize,
    /// Cross-fade position 0..=XFADE (XFADE = fully processed).
    mix: usize,
    /// Frames flagged as noise bursts (diagnostics).
    pub bursts: u64,
    pub frames: u64,
}

impl Default for Denoiser {
    fn default() -> Self {
        Self::new()
    }
}

impl Denoiser {
    pub fn new() -> Self {
        Self::with_params(Params::default(), FRAME, HOP)
    }

    pub fn with_params(p: Params, frame: usize, hop: usize) -> Self {
        assert!(frame.is_power_of_two() && hop > 0 && frame.is_multiple_of(hop));
        let mut planner = FftPlanner::new();
        let fft = planner.plan_fft_forward(frame);
        let ifft = planner.plan_fft_inverse(frame);
        let scratch_len = fft.get_inplace_scratch_len().max(ifft.get_inplace_scratch_len());
        let bins = frame / 2 + 1;
        // sqrt-Hann analysis and synthesis, scaled so that the overlapped
        // products sum to one: a gain of 1 gives back the input exactly.
        let scale = 2.0 * hop as f64 / frame as f64;
        let win = (0..frame)
            .map(|i| {
                let h = 0.5 - 0.5 * (2.0 * std::f64::consts::PI * i as f64 / frame as f64).cos();
                (h * scale).sqrt() as f32
            })
            .collect();
        let hz = RATE / frame as f32;
        let frames_per_s = RATE / hop as f32;
        Denoiser {
            p,
            frame,
            hop,
            fft,
            ifft,
            scratch: vec![Complex32::new(0.0, 0.0); scratch_len],
            buf: vec![Complex32::new(0.0, 0.0); frame],
            win,
            input: vec![0.0; frame],
            ola: vec![0.0; frame],
            out: vec![0.0; hop],
            pos: 0,
            pow: vec![0.0; bins],
            smooth: vec![0.0; bins],
            s_min: vec![0.0; bins],
            s_tmp: vec![0.0; bins],
            presence: vec![0.0; bins],
            noise: vec![0.0; bins],
            capped: vec![0.0; bins],
            run_fwd: vec![0.0; bins],
            run_bwd: vec![0.0; bins],
            gain: vec![1.0; bins],
            prev_snr: vec![0.0; bins],
            min_count: 0,
            min_len: ((p.min_window_s * frames_per_s).round() as usize).max(4),
            initialised: false,
            band: ((BAND_LO_HZ / hz).round() as usize, ((BAND_HI_HZ / hz).round() as usize).min(bins - 1)),
            split: ((1_000.0 / hz).round() as usize, (2_000.0 / hz).round() as usize),
            tone_bins: ((p.tone_hz / hz).round() as usize).max(1),
            strength: None,
            floor: 1.0,
            over: 1.0,
            running: false,
            warm: 0,
            mix: 0,
            bursts: 0,
            frames: 0,
        }
    }

    /// `None` = off; `Some(0..=1)` = light .. strong. Click-free.
    pub fn set_strength(&mut self, s: Option<f32>) {
        let s = s.map(|v| v.clamp(0.0, 1.0));
        if s.is_some() && !self.running {
            // (Re)start the STFT on fresh buffers; the noise estimate of a
            // previous use is kept.
            self.input.fill(0.0);
            self.ola.fill(0.0);
            self.out.fill(0.0);
            self.pos = 0;
            self.warm = 0;
            self.mix = 0;
            self.running = true;
            if let Some(v) = s {
                (self.floor, self.over) = self.targets(v);
            }
        }
        self.strength = s;
    }

    pub fn strength(&self) -> Option<f32> {
        self.strength
    }

    /// Delay added while active, samples.
    pub fn latency(&self) -> usize {
        self.frame
    }

    /// True while the processing runs (on, or fading out).
    pub fn active(&self) -> bool {
        self.running
    }

    fn targets(&self, s: f32) -> (f32, f32) {
        let db = self.p.floor_light_db + s * (self.p.floor_strong_db - self.p.floor_light_db);
        (10f32.powf(db / 20.0), self.p.over_light + s * (self.p.over_strong - self.p.over_light))
    }

    /// Processes `audio` in place.
    pub fn process(&mut self, audio: &mut [f32]) {
        if !self.running {
            return;
        }
        let mut i = 0;
        while i < audio.len() {
            let n = (self.hop - self.pos).min(audio.len() - i);
            let base = self.frame - self.hop + self.pos;
            for j in 0..n {
                let x = audio[i + j];
                self.input[base + j] = x;
                let y = self.out[self.pos + j];
                let w = if self.warm + j < self.frame { 0 } else { self.mix };
                audio[i + j] = if w == 0 {
                    x
                } else if w == XFADE {
                    y
                } else {
                    let a = w as f32 / XFADE as f32;
                    x + a * (y - x)
                };
                // Advance the cross-fade only once the output is valid.
                if self.warm + j >= self.frame {
                    if self.strength.is_some() {
                        self.mix = (self.mix + 1).min(XFADE);
                    } else {
                        self.mix = self.mix.saturating_sub(1);
                    }
                }
            }
            self.warm = self.warm.saturating_add(n);
            self.pos += n;
            i += n;
            if self.pos == self.hop {
                self.pos = 0;
                self.run_frame();
            }
            if self.strength.is_none() && self.mix == 0 && self.warm >= self.frame {
                // Fully faded out: stop (the rest of this block is dry).
                self.running = false;
                return;
            }
        }
    }

    fn run_frame(&mut self) {
        let (frame, hop) = (self.frame, self.hop);
        // Follow the strength (per frame, smooth).
        if let Some(s) = self.strength {
            let (f, o) = self.targets(s);
            self.floor += 0.1 * (f - self.floor);
            self.over += 0.1 * (o - self.over);
        }
        let zeros = self.input.iter().filter(|&&x| x == 0.0).count();
        if zeros == frame {
            // Closed squelch: nothing to process, nothing learned.
            self.out.copy_from_slice(&self.ola[..hop]);
            self.ola.copy_within(hop.., 0);
            self.ola[frame - hop..].fill(0.0);
            self.input.copy_within(hop.., 0);
            return;
        }
        // Frames touching digital silence (squelch edges) are processed with
        // the current state but teach the trackers nothing.
        let gap = zeros > frame / 16;
        for (b, (&x, &w)) in self.buf.iter_mut().zip(self.input.iter().zip(&self.win)) {
            *b = Complex32::new(x * w, 0.0);
        }
        self.fft.process_with_scratch(&mut self.buf, &mut self.scratch);
        let bins = frame / 2 + 1;
        for k in 0..bins {
            self.pow[k] = self.buf[k].norm_sqr();
        }
        self.frames += 1;
        if !gap {
            self.track();
        }
        if !self.initialised {
            // No noise estimate yet: pass through.
            self.gain.fill(1.0);
        } else {
            self.compute_gain(!gap);
        }
        for k in 0..bins {
            let g = self.gain[k];
            self.buf[k] *= g;
            if k > 0 && k < frame / 2 {
                self.buf[frame - k] *= g;
            }
        }
        self.ifft.process_with_scratch(&mut self.buf, &mut self.scratch);
        let norm = 1.0 / frame as f32;
        for ((o, b), &w) in self.ola.iter_mut().zip(&self.buf).zip(&self.win) {
            *o += b.re * w * norm;
        }
        self.out.copy_from_slice(&self.ola[..hop]);
        self.ola.copy_within(hop.., 0);
        self.ola[frame - hop..].fill(0.0);
        self.input.copy_within(hop.., 0);
    }

    /// MCRA noise tracking on `pow`.
    fn track(&mut self) {
        let bins = self.pow.len();
        let p = self.p;
        if !self.initialised {
            for k in 0..bins {
                let s = self.freq_smooth(k);
                self.smooth[k] = s;
                self.s_min[k] = s;
                self.s_tmp[k] = s;
                self.noise[k] = s;
                self.presence[k] = 0.0;
                self.prev_snr[k] = 1.0;
            }
            self.initialised = true;
            return;
        }
        self.min_count += 1;
        let roll = self.min_count >= self.min_len;
        if roll {
            self.min_count = 0;
        }
        for k in 0..bins {
            let sf = self.freq_smooth(k);
            let s = p.alpha_s * self.smooth[k] + (1.0 - p.alpha_s) * sf;
            self.smooth[k] = s;
            if roll {
                self.s_min[k] = self.s_tmp[k].min(s);
                self.s_tmp[k] = s;
            } else {
                self.s_min[k] = self.s_min[k].min(s);
                self.s_tmp[k] = self.s_tmp[k].min(s);
            }
            let present = if s > p.delta * self.s_min[k] { 1.0 } else { 0.0 };
            self.presence[k] = p.alpha_p * self.presence[k] + (1.0 - p.alpha_p) * present;
            let a = p.alpha_d + (1.0 - p.alpha_d) * self.presence[k];
            let n = a * self.noise[k] + (1.0 - a) * self.pow[k];
            self.noise[k] = n.min(p.kappa_min * self.s_min[k]).max(1e-20);
        }
    }

    #[inline]
    fn freq_smooth(&self, k: usize) -> f32 {
        let last = self.pow.len() - 1;
        let l = self.pow[k.saturating_sub(1)];
        let r = self.pow[(k + 1).min(last)];
        0.25 * l + 0.5 * self.pow[k] + 0.25 * r
    }

    fn compute_gain(&mut self, learn: bool) {
        let p = self.p;
        let bins = self.pow.len();
        // Tone protection: cap each bin's noise at a few dB over the lowest
        // estimate within +-tone_hz.
        let w = self.tone_bins;
        let span = 2 * w + 1;
        for k in 0..bins {
            let x = self.noise[k];
            self.run_fwd[k] = if k % span == 0 { x } else { self.run_fwd[k - 1].min(x) };
        }
        for k in (0..bins).rev() {
            let x = self.noise[k];
            self.run_bwd[k] = if k % span == span - 1 || k == bins - 1 { x } else { self.run_bwd[k + 1].min(x) };
        }
        for k in 0..bins {
            // Minimum over [k - w, k + w] (clamped): at most `span` wide.
            let m = self.run_bwd[k.saturating_sub(w)].min(self.run_fwd[(k + w).min(bins - 1)]);
            self.capped[k] = self.noise[k].min(p.tone_cap * m) * self.over;
        }
        // Burst: a level jump over the noise estimate whose spectrum is flat
        // across the speech band and not tilted upwards. Carrier-off FM hiss
        // reads flatness 0.70-0.84 and tilt about -1.4 dB; the fricatives that
        // also reach 0.66-0.74 rise with frequency (tilt -6 to -7 dB), so the
        // tilt test keeps them (measured on TTS speech over NFM).
        let (b0, b1) = self.band;
        let mut burst = false;
        if p.burst_ratio > 0.0 && b1 > b0 {
            let (mut ratio, mut sum, mut logs) = (0.0f32, 0.0f32, 0.0f32);
            let (mut low, mut high) = (0.0f32, 0.0f32);
            for k in b0..=b1 {
                let s = self.freq_smooth(k).max(1e-20);
                ratio += s / self.capped[k];
                sum += s;
                logs += s.ln();
                if k < self.split.0 {
                    low += s;
                } else if k >= self.split.1 {
                    high += s;
                }
            }
            let n = (b1 - b0 + 1) as f32;
            let flat = (logs / n).exp() / (sum / n);
            let tilt_ok = low > high * 10f32.powf(p.burst_tilt_db / 10.0);
            burst = ratio / n > p.burst_ratio && flat > p.burst_flatness && tilt_ok;
        }
        if burst {
            self.bursts += 1;
        }
        let floor = self.floor;
        let xi_min = floor * floor;
        for k in 0..bins {
            let gamma = (self.pow[k] / self.capped[k]).min(1e4);
            let xi = (p.alpha_dd * self.prev_snr[k] + (1.0 - p.alpha_dd) * (gamma - 1.0).max(0.0)).max(xi_min);
            // Wiener gain (measured as good as the log-spectral-amplitude
            // gain here, at a third of the CPU).
            let g = xi / (1.0 + xi);
            let g = if burst { floor } else { g.clamp(floor, 1.0) };
            self.gain[k] = g;
            if learn {
                self.prev_snr[k] = g * g * gamma;
            }
        }
    }
}

/// Noise reduction method.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Method {
    /// The spectral denoiser at this strength (0 light .. 1 strong).
    Spectral(f32),
    /// RNNoise (`crate::neural`).
    Neural,
}

/// Spectral and neural noise reduction behind one switch: at most one is
/// on; changing method cross-fades (the old one fades out while the new
/// one fades in).
pub struct NoiseReducer {
    spectral: Denoiser,
    neural: crate::neural::NeuralDenoiser,
    method: Option<Method>,
}

impl Default for NoiseReducer {
    fn default() -> Self {
        Self::new()
    }
}

impl NoiseReducer {
    pub fn new() -> Self {
        NoiseReducer { spectral: Denoiser::new(), neural: crate::neural::NeuralDenoiser::new(), method: None }
    }

    pub fn method(&self) -> Option<Method> {
        self.method
    }

    pub fn set_method(&mut self, m: Option<Method>) {
        let m = m.map(|m| match m {
            Method::Spectral(s) => Method::Spectral(if s.is_finite() { s.clamp(0.0, 1.0) } else { 0.5 }),
            n => n,
        });
        self.method = m;
        self.spectral.set_strength(match m {
            Some(Method::Spectral(s)) => Some(s),
            _ => None,
        });
        self.neural.set_on(m == Some(Method::Neural));
    }

    pub fn process(&mut self, audio: &mut [f32]) {
        self.spectral.process(audio);
        self.neural.process(audio);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Deterministic white-ish noise (sum of 4 uniforms), RMS ~ `rms`.
    fn noise(n: usize, rms: f32, seed: u64) -> Vec<f32> {
        let mut r = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
        (0..n)
            .map(|_| {
                let mut s = 0.0;
                for _ in 0..4 {
                    r ^= r << 13;
                    r ^= r >> 7;
                    r ^= r << 17;
                    s += (r >> 40) as f32 / (1u64 << 24) as f32 - 0.5;
                }
                s * rms * 1.732
            })
            .collect()
    }

    fn tone(n: usize, f: &[f32], amp: f32) -> Vec<f32> {
        (0..n)
            .map(|i| f.iter().map(|&f| amp * (2.0 * std::f32::consts::PI * f * i as f32 / RATE).sin()).sum::<f32>())
            .collect()
    }

    fn rms(x: &[f32]) -> f32 {
        (x.iter().map(|v| v * v).sum::<f32>() / x.len().max(1) as f32).sqrt()
    }

    fn run(d: &mut Denoiser, x: &[f32], block: usize) -> Vec<f32> {
        let mut y = x.to_vec();
        for c in y.chunks_mut(block) {
            d.process(c);
        }
        y
    }

    /// Amplitude of `f` in `x` (single-bin DFT).
    fn amplitude(x: &[f32], f: f32) -> f32 {
        let (mut re, mut im) = (0.0f64, 0.0f64);
        for (i, &v) in x.iter().enumerate() {
            let ph = 2.0 * std::f64::consts::PI * f as f64 * i as f64 / RATE as f64;
            re += v as f64 * ph.cos();
            im += v as f64 * ph.sin();
        }
        (2.0 * (re * re + im * im).sqrt() / x.len() as f64) as f32
    }

    #[test]
    fn off_is_bit_exact_and_on_delays_by_one_frame() {
        let x = noise(48_000, 0.1, 1);
        let mut d = Denoiser::new();
        assert_eq!(run(&mut d, &x, 333), x);
        // A clean tone comes out as itself, `FRAME` samples later.
        let x = tone(48_000 * 2, &[1_000.0], 0.5);
        let mut d = Denoiser::new();
        d.set_strength(Some(1.0));
        let y = run(&mut d, &x, 333);
        assert_eq!(d.latency(), FRAME);
        let err = (48_000..x.len()).map(|i| (y[i] - x[i - FRAME]).abs()).fold(0.0f32, f32::max);
        assert!(err < 0.01, "{err}");
    }

    #[test]
    fn tones_pass_within_1_db_at_every_strength() {
        let n = 48_000 * 8;
        for f in [vec![1_000.0f32], vec![700.0, 1_900.0]] {
            for noise_rms in [0.0f32, 0.003, 0.05] {
                let x: Vec<f32> = tone(n, &f, 0.3 / f.len() as f32).iter().zip(noise(n, noise_rms, 7)).map(|(a, b)| a + b).collect();
                for s in [0.0f32, 0.5, 1.0] {
                    let mut d = Denoiser::new();
                    d.set_strength(Some(s));
                    let y = run(&mut d, &x, 480);
                    let lat = d.latency();
                    for &fr in &f {
                        let a_in = amplitude(&x[4 * 48_000..n - lat], fr);
                        let a_out = amplitude(&y[4 * 48_000 + lat..], fr);
                        let db = 20.0 * (a_out / a_in).log10();
                        assert!(db.abs() < 1.0, "{f:?} Hz, noise {noise_rms}, strength {s}: {fr} Hz {db:+.2} dB");
                    }
                }
            }
        }
    }

    #[test]
    fn steady_noise_is_reduced_by_the_floor() {
        let x = noise(48_000 * 6, 0.1, 3);
        for (s, min_db) in [(0.0f32, 4.0f32), (0.5, 10.0), (1.0, 16.0)] {
            let mut d = Denoiser::new();
            d.set_strength(Some(s));
            let y = run(&mut d, &x, 256);
            let att = 20.0 * (rms(&x[3 * 48_000..]) / rms(&y[3 * 48_000..])).log10();
            assert!(att > min_db, "strength {s}: {att:.1} dB");
        }
    }

    #[test]
    fn closed_squelch_is_silent_and_the_estimate_survives_it() {
        // Noise 4 s, 3 s of exact zeros, noise again.
        let mut x = noise(48_000 * 4, 0.1, 5);
        x.extend(std::iter::repeat_n(0.0, 48_000 * 3));
        x.extend(noise(48_000 * 2, 0.1, 6));
        let mut d = Denoiser::new();
        d.set_strength(Some(0.5));
        let y = run(&mut d, &x, 500);
        let lat = d.latency();
        let s = 48_000;
        // Silence in, silence out (after the delay).
        assert!(y[4 * s + lat + 2 * FRAME..7 * s].iter().all(|&v| v == 0.0));
        let before = rms(&y[3 * s..4 * s]);
        // Right after the squelch reopens (first 100 ms after the frames that
        // straddle the edge) the reduction is as before: nothing re-learned.
        let after = rms(&y[7 * s + lat + FRAME..7 * s + lat + FRAME + 4_800]);
        let db = 20.0 * (after / before).log10();
        assert!(db.abs() < 2.0, "level after the gap {db:+.1} dB");
    }

    #[test]
    fn switching_is_click_free() {
        // A tone in light noise; the largest sample step around each switch
        // stays within that of the steady tone (plus a margin for the noise).
        let n = 48_000 * 6;
        let x: Vec<f32> = tone(n, &[440.0], 0.5).iter().zip(noise(n, 0.01, 9)).map(|(a, b)| a + b).collect();
        let steady = x.windows(2).map(|w| (w[1] - w[0]).abs()).fold(0.0f32, f32::max);
        let mut d = Denoiser::new();
        let mut y = x.clone();
        let mut on = false;
        for (k, c) in y.chunks_mut(480).enumerate() {
            if k % 100 == 50 {
                on = !on;
                d.set_strength(on.then_some(1.0));
            }
            d.process(c);
        }
        let worst = y.windows(2).map(|w| (w[1] - w[0]).abs()).fold(0.0f32, f32::max);
        assert!(worst < 1.2 * steady, "largest step {worst:.4} vs {steady:.4}");
        assert!(!d.active() || on);
    }

    #[test]
    fn a_noise_burst_is_brought_to_the_floor_at_once() {
        // Quiet noise for 3 s, then 10 dB louder noise for 100 ms (a
        // squelch tail): the burst comes out near the floor, not at full level.
        // The burst is tilted like the receiver's hiss on the detector's
        // measure (power 300-1000 Hz about that of 2000-3400 Hz; white noise
        // reads -3 dB, too close to the threshold): one pole at 2.5 kHz.
        let s = 48_000;
        let mut x = noise(3 * s, 0.03, 11);
        let a = (-2.0 * std::f32::consts::PI * 2_500.0 / 48_000.0).exp();
        let mut z = 0.0;
        let burst: Vec<f32> = noise(s / 10, 0.3, 12)
            .iter()
            .map(|&v| {
                z = a * z + (1.0 - a) * v;
                z * 2.6
            })
            .collect();
        x.extend(&burst);
        x.extend(noise(s, 0.03, 13));
        let mut d = Denoiser::new();
        d.set_strength(Some(0.5));
        let y = run(&mut d, &x, 256);
        let lat = d.latency();
        let out = rms(&y[3 * s + lat + FRAME / 2..3 * s + s / 10 + lat]);
        let att = 20.0 * (rms(&burst) / out).log10();
        assert!(att > 8.0, "burst attenuated {att:.1} dB");
    }
}
