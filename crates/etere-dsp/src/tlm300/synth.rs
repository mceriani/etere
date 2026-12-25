//! Synthetic 300 Bd telemetry for the tests and `--data-test --system tlm
//! --synth`: bursts of continuous-phase FSK (steady mark lead-in, frame in
//! 8N1, short mark tail) as discriminator audio in Hz of deviation, with
//! white noise at a stated audio S/N in 300 Hz, or frequency-modulated on a
//! complex carrier. Frame contents are whatever the caller builds (the tests
//! use made-up ones).

use super::Pair;
use crate::nx::synth::Rng;
use num_complex::Complex32;
use std::f64::consts::PI;

/// Peak deviation of the tones, Hz.
pub const TONE_DEV_HZ: f64 = 1500.0;

/// A frame with a valid checksum: start (0x16 or 0x01), length, address,
/// command / status, data, checksum, end (0x03 after 0x16, 0x04 after 0x01).
pub fn frame(start: u8, address: [u8; 2], command: u8, data: &[u8]) -> Vec<u8> {
    let len = (2 + 1 + data.len() + 2) as u8;
    let mut f = vec![start, len, address[0], address[1], command];
    f.extend_from_slice(data);
    let sum = f[1..].iter().fold(0u8, |a, b| a.wrapping_add(*b));
    f.push(0xFFu8.wrapping_sub(sum));
    f.push(if start == 0x16 { 0x03 } else { 0x04 });
    f
}

/// One burst: `lead_s` of mark, the octets in 8N1, `tail_s` of mark.
#[derive(Clone, Debug)]
pub struct Burst {
    pub pair: Pair,
    pub octets: Vec<u8>,
    pub lead_s: f64,
    pub tail_s: f64,
}

impl Burst {
    pub fn new(pair: Pair, octets: Vec<u8>) -> Self {
        Burst { pair, octets, lead_s: 0.6, tail_s: 0.02 }
    }

    /// Duration, s.
    pub fn duration(&self) -> f64 {
        self.lead_s + self.octets.len() as f64 * 10.0 / super::BAUD + self.tail_s
    }
}

/// Builds the modulating signal piece by piece (silence = no tone).
pub struct Gen {
    rate: f64,
    m: Vec<f64>,
    phase: f64,
    seed: u64,
}

impl Gen {
    pub fn new(rate: f64, seed: u64) -> Self {
        Gen { rate, m: Vec::new(), phase: 0.0, seed }
    }

    /// Current length, s.
    pub fn now(&self) -> f64 {
        self.m.len() as f64 / self.rate
    }

    pub fn silence(&mut self, s: f64) {
        let n = (s * self.rate).round() as usize;
        self.m.extend(std::iter::repeat_n(0.0, n));
    }

    fn run(&mut self, f: f64, samples: usize) {
        let w = 2.0 * PI * f / self.rate;
        for _ in 0..samples {
            self.m.push(TONE_DEV_HZ * self.phase.sin());
            self.phase = (self.phase + w) % (2.0 * PI);
        }
    }

    /// A plain tone.
    pub fn tone(&mut self, f: f64, s: f64) {
        self.run(f, (s * self.rate).round() as usize);
    }

    /// A burst; returns the time of its start octet's start edge, s.
    pub fn burst(&mut self, b: &Burst) -> f64 {
        let spb = self.rate / super::BAUD;
        self.tone(b.pair.mark_hz(), b.lead_s);
        let t0 = self.now();
        let mut acc = 0.0f64;
        let mut emit = |g: &mut Gen, bit: bool| {
            acc += spb;
            let n = acc.floor() as usize;
            acc -= n as f64;
            g.run(if bit { b.pair.mark_hz() } else { b.pair.space_hz() }, n);
        };
        for &o in &b.octets {
            emit(self, false);
            for k in 0..8 {
                emit(self, (o >> k) & 1 == 1);
            }
            emit(self, true);
        }
        self.tone(b.pair.mark_hz(), b.tail_s);
        t0
    }

    /// Adds a continuous tone under everything generated so far (a CTCSS
    /// tone), `dev` Hz of peak deviation.
    pub fn under(&mut self, hz: f64, dev: f64) {
        let w = 2.0 * PI * hz / self.rate;
        for (i, v) in self.m.iter_mut().enumerate() {
            *v += dev * (w * i as f64).sin();
        }
    }

    /// Noise power for an audio S/N of `snr_db` in 300 Hz against a tone at
    /// [`TONE_DEV_HZ`] (white over the whole band).
    fn noise_sigma(&self, snr_db: f64) -> f64 {
        let tone_p = TONE_DEV_HZ * TONE_DEV_HZ / 2.0;
        (tone_p / 10f64.powf(snr_db / 10.0) * self.rate / 600.0).sqrt()
    }

    /// The discriminator audio, Hz, with white noise at `snr_db` (audio S/N
    /// in 300 Hz) or none.
    pub fn audio(&self, snr_db: Option<f64>) -> Vec<f32> {
        let mut rng = Rng(self.seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1);
        let sigma = snr_db.map_or(0.0, |s| self.noise_sigma(s));
        self.m.iter().map(|&v| (v + if sigma > 0.0 { sigma * rng.gauss().0 } else { 0.0 }) as f32).collect()
    }

    /// The signal frequency-modulated on a carrier `offset_hz` from the
    /// channel centre (amplitude 0.5), with complex noise at `rf_snr_db` in
    /// 12.5 kHz or none.
    pub fn fm(&self, offset_hz: f64, rf_snr_db: Option<f64>) -> Vec<Complex32> {
        let mut rng = Rng(self.seed.wrapping_mul(0xD1B5_4A32_D192_ED03) | 1);
        let amp = 0.5f64;
        let sigma = rf_snr_db.map_or(0.0, |s| (amp * amp / 10f64.powf(s / 10.0) * self.rate / 12_500.0 / 2.0).sqrt());
        let mut ph = 0.0f64;
        self.m
            .iter()
            .map(|&v| {
                ph = (ph + 2.0 * PI * (offset_hz + v) / self.rate) % (2.0 * PI);
                let (a, b) = if sigma > 0.0 { rng.gauss() } else { (0.0, 0.0) };
                Complex32::new((amp * ph.cos() + sigma * a) as f32, (amp * ph.sin() + sigma * b) as f32)
            })
            .collect()
    }
}
