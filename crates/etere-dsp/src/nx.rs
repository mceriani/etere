//! The narrow (6.25 kHz) digital voice systems at 2400 symbols/s: NXDN
//! (4800 bps, "NXDN48") and, later, dPMR. Library part: channel filter and
//! FM discriminator ([`NxFrontEnd`]), the 4FSK symbol stream with a
//! root-raised-cosine matched filter ([`SymbolStream`]) and the NXDN frame
//! decoder ([`nxdn::Nxdn`]).
//!
//! What is transmitted in clear is decoded; nothing encrypted is attempted.
//! A call is reported as encrypted only when a message read with a valid CRC
//! declares a cipher type other than "non-ciphered" (NXDN's "scramble" mode
//! included). The air-interface scrambler of NXDN (a fixed PN9 sign
//! inversion of every symbol after the sync word, TS 1-A clause 4.6) is part
//! of the channel coding, the same for every radio, and is always removed.
//!
//! Sources: see [`nxdn`] and [`conv`].

pub mod conv;
pub mod nxdn;
pub mod synth;

use crate::fir::{kaiser_taps, lowpass, FirStage};
use crate::fsk4;
use num_complex::Complex32;

/// Symbols per second.
pub const SYMBOL_RATE: f64 = 2_400.0;
/// One frame: 80 ms, 384 bits.
pub const FRAME_SYMBOLS: usize = 192;
/// Nominal deviation of the outer symbols (+-3), Hz (TS 1-A 3.5: 4800 bps
/// NXDN, the same as dPMR). Measured on the local emitter after the matched
/// filter: ~840 Hz.
pub const OUTER_DEVIATION_HZ: f64 = 1_050.0;

// ------------------------------------------------------------------ front end

/// Channel filter and FM discriminator: complex baseband (the emission near
/// 0 Hz, any rate from ~20 kHz) to instantaneous frequency in Hz.
pub struct NxFrontEnd {
    chan: FirStage,
    fs: f64,
    tmp: Vec<f32>,
    prev: Complex32,
}

/// Channel filter passband edge and transition width, Hz: the 6.25 kHz
/// emission (+-~3 kHz) with up to ~+-1.5 kHz of carrier offset.
const CHAN_CUTOFF_HZ: f64 = 4_500.0;
const CHAN_TRANSITION_HZ: f64 = 2_000.0;

impl NxFrontEnd {
    pub fn new(rate: f64) -> Self {
        Self::decimating(rate, 1)
    }

    /// The channel filter decimates by `decim` (outputs computed only at
    /// the kept instants): the discriminator and [`Self::rate`] run at
    /// `rate / decim`, which must stay above ~20 kHz.
    pub fn decimating(rate: f64, decim: usize) -> Self {
        Self::with_channel(rate, decim, CHAN_CUTOFF_HZ, CHAN_TRANSITION_HZ)
    }

    /// The same front end with another channel filter (cutoff and
    /// transition width, Hz): wider emissions of the same family (YSF's
    /// C4FM at 4800 symbols/s, +-2.7 kHz deviation).
    pub fn with_channel(rate: f64, decim: usize, cutoff_hz: f64, transition_hz: f64) -> Self {
        let decim = decim.max(1);
        let mut chan = FirStage::new(decim, 4096);
        chan.set_real_taps(&lowpass(cutoff_hz / rate, kaiser_taps(50.0, transition_hz / rate), 50.0));
        NxFrontEnd { chan, fs: rate / decim as f64, tmp: Vec::new(), prev: Complex32::new(1.0, 0.0) }
    }

    pub fn rate(&self) -> f64 {
        self.fs
    }

    /// Appends the instantaneous frequency (Hz) of `x` to `out`; `power`, if
    /// given, receives the filtered power of each sample.
    pub fn process(&mut self, x: &[Complex32], out: &mut Vec<f32>, mut power: Option<&mut Vec<f32>>) {
        self.tmp.clear();
        self.chan.process_complex(x, &mut self.tmp);
        let k = self.fs as f32 / (2.0 * std::f32::consts::PI);
        for p in self.tmp.as_chunks::<2>().0 {
            let c = Complex32::new(p[0], p[1]);
            out.push((c * self.prev.conj()).arg() * k);
            if let Some(pw) = power.as_deref_mut() {
                pw.push(c.norm_sqr());
            }
            self.prev = c;
        }
    }
}

// ------------------------------------------------------------------ symbols

/// Matched-filtered frequency with absolute indexing: the stream keeps the
/// filter output from some absolute sample index on; older samples are
/// dropped with [`SymbolStream::discard_before`].
pub struct SymbolStream {
    fs: f64,
    sps: f64,
    taps: Vec<f32>,
    /// [`SymbolStream::with_taps`]: one output every so many inputs, its
    /// sums in parallel lanes. 0: the matched filter, at every input.
    decim: usize,
    xin: Vec<f32>,
    y: Vec<f32>,
    /// Absolute index of `y[0]`.
    base: usize,
}

impl SymbolStream {
    /// `rate`: rate of the frequency samples.
    pub fn new(rate: f64) -> Self {
        Self::with_symbol_rate(rate, SYMBOL_RATE)
    }

    /// The same matched filter for another symbol rate (YSF: 4800/s).
    pub fn with_symbol_rate(rate: f64, symbol_rate: f64) -> Self {
        let sps = rate / symbol_rate;
        let half = (4.0 * sps).ceil() as i32;
        let taps = (-half..=half).map(|k| (fsk4::rrc(k as f64 / sps, fsk4::ROLLOFF) / sps) as f32).collect();
        SymbolStream { fs: rate, sps, taps, decim: 0, xin: Vec::new(), y: Vec::new(), base: 0 }
    }

    /// Any receive filter (an odd number of taps, symmetrical) in place of
    /// the matched one, computed at one input of `decim` (P25). Its sums are
    /// made in parallel lanes, at a fraction of the cost; the matched
    /// filter's stay as they are (another order of summing changes the last
    /// bits of the other systems' values).
    pub fn with_taps(rate: f64, decim: usize, symbol_rate: f64, taps: Vec<f32>) -> Self {
        let decim = decim.max(1);
        let fs = rate / decim as f64;
        SymbolStream { fs, sps: fs / symbol_rate, taps, decim, xin: Vec::new(), y: Vec::new(), base: 0 }
    }

    /// Rate of the outputs.
    pub fn rate(&self) -> f64 {
        self.fs
    }

    /// Nominal samples per symbol.
    pub fn sps(&self) -> f64 {
        self.sps
    }

    /// Delay of the matched filter, samples: output index `i` is centred on
    /// input sample `i + delay`.
    pub fn delay(&self) -> f64 {
        (self.taps.len() / 2) as f64 / self.decim.max(1) as f64
    }

    pub fn push(&mut self, freq: &[f32]) {
        self.xin.extend_from_slice(freq);
        let nt = self.taps.len();
        if self.xin.len() < nt {
            return;
        }
        let n = self.xin.len() - nt + 1;
        if self.decim > 0 {
            self.y.extend(self.xin.windows(nt).step_by(self.decim).map(|w| crate::fir::dot(w, &self.taps)));
            self.xin.drain(..n.div_ceil(self.decim) * self.decim);
            return;
        }
        self.y.reserve(n);
        for i in 0..n {
            let w = &self.xin[i..i + nt];
            let mut s = 0.0f32;
            for (a, b) in w.iter().zip(&self.taps) {
                s += a * b;
            }
            self.y.push(s);
        }
        self.xin.drain(..n);
    }

    /// Absolute index one past the last output.
    pub fn end(&self) -> usize {
        self.base + self.y.len()
    }

    pub fn start(&self) -> usize {
        self.base
    }

    /// Output at absolute (fractional) index `t`, linear interpolation.
    pub fn at(&self, t: f64) -> Option<f32> {
        if t < self.base as f64 {
            return None;
        }
        let r = t - self.base as f64;
        let i = r.floor() as usize;
        if i + 1 >= self.y.len() {
            return None;
        }
        let u = (r - i as f64) as f32;
        Some(self.y[i] + u * (self.y[i + 1] - self.y[i]))
    }

    /// Output at an absolute integer index.
    pub fn get(&self, i: usize) -> Option<f32> {
        i.checked_sub(self.base).and_then(|r| self.y.get(r).copied())
    }

    /// The outputs held and the absolute index of the first.
    pub fn values(&self) -> (&[f32], usize) {
        (&self.y, self.base)
    }

    /// Bytes held on the heap.
    pub fn heap_bytes(&self) -> usize {
        4 * (self.taps.capacity() + self.xin.capacity() + self.y.capacity())
    }

    pub fn discard_before(&mut self, abs: usize) {
        if abs > self.base {
            let n = (abs - self.base).min(self.y.len());
            self.y.drain(..n);
            self.base += n;
        }
    }
}

/// A sync pattern (symbol levels) and the fit of the received values to it:
/// `received = a * level + b`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Fit {
    /// Normalised correlation (sign = polarity).
    pub r: f32,
    /// Level spacing / 2: Hz per level unit (outer deviation = 3a).
    pub a: f32,
    /// Carrier offset, Hz.
    pub b: f32,
}

/// Fits `levels` to the stream at absolute position `pos` (symbol 0), symbols
/// `sps` apart. `None` if the samples are not available.
pub fn fit(s: &SymbolStream, pos: f64, sps: f64, levels: &[f32]) -> Option<Fit> {
    let n = levels.len() as f32;
    let (mut sv, mut svv, mut spv, mut sp, mut spp) = (0.0f32, 0.0f32, 0.0f32, 0.0f32, 0.0f32);
    for (k, &l) in levels.iter().enumerate() {
        let v = s.at(pos + k as f64 * sps)?;
        sv += v;
        svv += v * v;
        spv += l * v;
        sp += l;
        spp += l * l;
    }
    let varp = spp - sp * sp / n;
    let varv = svv - sv * sv / n;
    let cov = spv - sp * sv / n;
    if varv <= 0.0 || varp <= 0.0 {
        return Some(Fit { r: 0.0, a: 0.0, b: 0.0 });
    }
    let a = cov / varp;
    Some(Fit { r: cov / (varp * varv).sqrt(), a, b: (sv - a * sp) / n })
}

/// Decision-directed least-squares fit of the four levels over the
/// received values `v` of a frame (two passes from the sync fit `a`, `b`):
/// the new `(a, b)`. A step that would change `a` by more than a factor of
/// two, or flip it, is not taken.
pub fn refit_levels(v: &[f32], mut a: f32, mut b: f32) -> (f32, f32) {
    for _ in 0..2 {
        if a == 0.0 {
            break;
        }
        let (mut sl, mut sll, mut sv, mut slv) = (0f32, 0f32, 0f32, 0f32);
        for &x in v {
            let l = nearest_level((x - b) / a) as f32;
            sl += l;
            sll += l * l;
            sv += x;
            slv += l * x;
        }
        let n = v.len() as f32;
        let den = n * sll - sl * sl;
        if den <= 0.0 {
            break;
        }
        let na = (n * slv - sl * sv) / den;
        if na * a <= 0.0 || (na / a).abs() > 2.0 || (na / a).abs() < 0.5 {
            break;
        }
        a = na;
        b = (sv - na * sl) / n;
    }
    (a, b)
}

/// Nearest of the four levels.
pub fn nearest_level(u: f32) -> i8 {
    if u >= 2.0 {
        3
    } else if u >= 0.0 {
        1
    } else if u >= -2.0 {
        -1
    } else {
        -3
    }
}

/// Levels of a sync word given as bits (two per symbol, MSB first).
pub fn pattern(bits: u64, n: usize) -> Vec<f32> {
    fsk4::bits_to_levels(bits, n).into_iter().map(|l| l as f32).collect()
}

/// Soft values (positive = bit 1) of the two bits of a symbol at level `u`
/// (in level units): the first bit is the sign, the second whether the
/// symbol is an outer one (dibit 01 -> +3, 00 -> +1, 10 -> -1, 11 -> -3).
#[inline]
pub fn soft_dibit(u: f32) -> (f32, f32) {
    ((-u).clamp(-2.0, 2.0), (u.abs() - 2.0).clamp(-2.0, 2.0))
}
