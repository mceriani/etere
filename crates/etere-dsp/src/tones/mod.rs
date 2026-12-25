//! Selective tones on analog FM voice channels: CTCSS, DCS, DTMF, 5-tone
//! sequential calls and the 1750 Hz repeater burst.
//!
//! The receiver's audio path removes the sub-audible band and de-emphasises,
//! so the detectors take their own discriminator from the channel samples:
//! [`ToneFrontEnd`] turns the complex channel (the NFM channel rate of the
//! receiver, 50 kHz from 2 or 4 MS/s) into
//! - a voice branch (~12.5 kHz, discriminator in Hz of deviation, low-pass
//!   4.5 kHz) for DTMF, 5-tone and 1750 Hz;
//! - a sub-audible branch (~1 kHz, low-pass 300 Hz, DC kept: it is the
//!   carrier offset) for CTCSS and DCS;
//! - the channel power every 10 ms.
//!
//! Streaming: every stage keeps its history, so the output does not depend
//! on how the input is cut into blocks.

pub mod analysis;
pub mod ctcss;
pub mod dcs;
pub mod dcsdet;
pub mod detector;
pub mod synth;
pub mod voice;
pub mod tables;

use crate::demod::fast_atan2;
use crate::fir::{kaiser_taps, lowpass, FirStage};
use num_complex::Complex32;
use std::f64::consts::PI;

/// Rate the channel filter decimates to (at least), Hz.
const CHANNEL_MIN_RATE: f64 = 20_000.0;
/// Channel filter: flat to 7 kHz, stopband from 9 kHz (12.5 kHz NFM with
/// up to +-1.5 kHz of carrier offset).
const CHANNEL_PASS_HZ: f64 = 7_000.0;
const CHANNEL_STOP_HZ: f64 = 9_000.0;
/// Voice branch: at least 10 kHz, flat to 3.5 kHz, stopband from 5.5 kHz.
const VOICE_MIN_RATE: f64 = 10_000.0;
const VOICE_PASS_HZ: f64 = 3_500.0;
const VOICE_STOP_HZ: f64 = 5_500.0;
/// Sub-audible branch: at least 1 kHz, flat to 300 Hz, stopband from 600 Hz.
const SUB_MIN_RATE: f64 = 1_000.0;
const SUB_PASS_HZ: f64 = 300.0;
const SUB_STOP_HZ: f64 = 600.0;
const ATTEN_DB: f64 = 60.0;
/// Power block, seconds.
pub const POWER_BLOCK_S: f64 = 0.010;

/// Decimating FIR on a real stream; outputs only at decimated instants,
/// chunk-independent.
pub(crate) struct RealDecim {
    taps: Vec<f32>,
    d: usize,
    hist: Vec<f32>,
    next: usize,
}

impl RealDecim {
    pub(crate) fn new(taps: Vec<f32>, d: usize) -> Self {
        let n = taps.len().max(1);
        RealDecim { taps, d: d.max(1), hist: vec![0.0; n - 1], next: n - 1 }
    }

    /// Low-pass for `rate`, flat to `pass`, stopband from `stop`.
    pub(crate) fn lowpass(rate: f64, pass: f64, stop: f64, d: usize) -> Self {
        let n = kaiser_taps(ATTEN_DB, (stop - pass) / rate) | 1;
        Self::new(lowpass(0.5 * (pass + stop) / rate, n, ATTEN_DB), d)
    }

    pub(crate) fn process(&mut self, x: &[f32], out: &mut Vec<f32>) {
        self.hist.extend_from_slice(x);
        let n = self.taps.len();
        while self.next < self.hist.len() {
            let s = self.next + 1 - n;
            let w = &self.hist[s..s + n];
            let mut acc = [0.0f32; 8];
            let (wc, wr) = w.as_chunks::<8>();
            let (tc, tr) = self.taps.as_chunks::<8>();
            for (a, b) in wc.iter().zip(tc) {
                for j in 0..8 {
                    acc[j] += a[j] * b[j];
                }
            }
            let mut sum: f32 = acc.iter().sum();
            for (a, b) in wr.iter().zip(tr) {
                sum += a * b;
            }
            out.push(sum);
            self.next += self.d;
        }
        let keep = n - 1;
        if self.hist.len() > keep {
            let drop = self.hist.len() - keep;
            self.hist.drain(..drop);
            self.next -= drop;
        }
    }
}

/// Output of [`ToneFrontEnd::process`] (appended).
#[derive(Default)]
pub struct ToneSamples {
    /// Discriminator, Hz of deviation, at [`ToneFrontEnd::voice_rate`].
    pub voice: Vec<f32>,
    /// Discriminator low-passed to 300 Hz, Hz, at [`ToneFrontEnd::sub_rate`].
    pub sub: Vec<f32>,
    /// Mean channel power (linear, full scale 1.0) per [`POWER_BLOCK_S`].
    pub power: Vec<f32>,
}

impl ToneSamples {
    pub fn clear(&mut self) {
        self.voice.clear();
        self.sub.clear();
        self.power.clear();
    }
}

/// Channel filter, discriminator and the two decimated branches.
pub struct ToneFrontEnd {
    chan: FirStage,
    rate1: f64,
    iq: Vec<f32>,
    prev: Complex32,
    k_hz: f32,
    disc: Vec<f32>,
    voice_dec: RealDecim,
    voice_rate: f64,
    sub_dec: RealDecim,
    sub_rate: f64,
    pw_block: usize,
    pw_acc: f64,
    pw_n: usize,
    vstart: usize,
}

impl ToneFrontEnd {
    /// `channel_rate`: rate of the complex channel samples (e.g.
    /// `Receiver::channel_rate()`, 50 kHz from 2 or 4 MS/s).
    pub fn new(channel_rate: f64) -> Self {
        let d1 = ((channel_rate / CHANNEL_MIN_RATE).floor() as usize).max(1);
        let rate1 = channel_rate / d1 as f64;
        let n1 = kaiser_taps(ATTEN_DB, (CHANNEL_STOP_HZ - CHANNEL_PASS_HZ) / channel_rate) | 1;
        let mut chan = FirStage::new(d1, 4096);
        chan.set_real_taps(&lowpass(0.5 * (CHANNEL_PASS_HZ + CHANNEL_STOP_HZ) / channel_rate, n1, ATTEN_DB));
        let d2 = ((rate1 / VOICE_MIN_RATE).floor() as usize).max(1);
        let voice_rate = rate1 / d2 as f64;
        let d3 = ((voice_rate / SUB_MIN_RATE).floor() as usize).max(1);
        let sub_rate = voice_rate / d3 as f64;
        ToneFrontEnd {
            chan,
            rate1,
            iq: Vec::new(),
            prev: Complex32::new(0.0, 0.0),
            k_hz: (rate1 / (2.0 * PI)) as f32,
            disc: Vec::new(),
            voice_dec: RealDecim::lowpass(rate1, VOICE_PASS_HZ, VOICE_STOP_HZ, d2),
            voice_rate,
            sub_dec: RealDecim::lowpass(voice_rate, SUB_PASS_HZ, SUB_STOP_HZ, d3),
            sub_rate,
            pw_block: (POWER_BLOCK_S * rate1).round().max(1.0) as usize,
            pw_acc: 0.0,
            pw_n: 0,
            vstart: 0,
        }
    }

    pub fn discriminator_rate(&self) -> f64 {
        self.rate1
    }
    pub fn voice_rate(&self) -> f64 {
        self.voice_rate
    }
    pub fn sub_rate(&self) -> f64 {
        self.sub_rate
    }

    /// Discriminator (Hz) of the last [`process`](Self::process) call, at
    /// [`discriminator_rate`](Self::discriminator_rate).
    pub fn last_discriminator(&self) -> &[f32] {
        &self.disc
    }

    pub fn process(&mut self, x: &[Complex32], out: &mut ToneSamples) {
        self.iq.clear();
        self.chan.process_complex(x, &mut self.iq);
        self.disc.clear();
        let mut prev = self.prev;
        for p in self.iq.as_chunks::<2>().0 {
            let c = Complex32::new(p[0], p[1]);
            let d = c * prev.conj();
            prev = c;
            self.disc.push(fast_atan2(d.im, d.re) * self.k_hz);
            self.pw_acc += c.norm_sqr() as f64;
            self.pw_n += 1;
            if self.pw_n == self.pw_block {
                out.power.push((self.pw_acc / self.pw_block as f64) as f32);
                self.pw_acc = 0.0;
                self.pw_n = 0;
            }
        }
        self.prev = prev;
        self.vstart = out.voice.len();
        self.voice_dec.process(&self.disc, &mut out.voice);
        let (_, new_voice) = out.voice.split_at(self.vstart);
        self.sub_dec.process(new_voice, &mut out.sub);
    }
}
