//! PSK31: receive only. 31.25 Bd BPSK; a 0 bit is a phase reversal, a 1
//! no reversal; characters in varicode separated by 00; idle is continuous
//! reversals (the brief of the round and its 128-entry table).
//!
//! One signal at a time: the PSK31 signal nearest the centre of the slice
//! (the listening band's centre), searched over the whole band on an
//! averaged spectrum; it is kept while it lasts (a stronger neighbour does
//! not take it over) and let go after a few seconds without it.
//!
//! Demodulator: mixer with a frequency loop on the squared symbol
//! differences (BPSK: squaring removes the data), decimation to 500 Hz (16
//! samples per symbol), a matched filter for the cosine-shaped symbols,
//! symbol timing from the envelope (the energy profile over the 16 sample
//! phases peaks at the symbol centres), differential detection.
//!
//! Text only while the signal is really PSK31: the phase of the symbol
//! differences must sit near 0 or 180 degrees (the mean of cos 2*dphi) and
//! the reversals must fall on the symbol clock (at a reversal the envelope
//! half a symbol before the decision is near zero; a steady carrier has no
//! reversals, two carriers beating reverse off the clock).

pub mod synth;

use num_complex::Complex32;
use rustfft::{Fft, FftPlanner};
use std::collections::VecDeque;
use std::f64::consts::PI;
use std::sync::Arc;

/// The varicode of ASCII 0-127.
pub const VARICODE: [&str; 128] = [
    "1010101011", "1011011011", "1011101101", "1101110111", "1011101011", "1101011111", "1011101111", "1011111101", //
    "1011111111", "11101111", "11101", "1101101111", "1011011101", "11111", "1101110101", "1110101011", //
    "1011110111", "1011110101", "1110101101", "1110101111", "1101011011", "1101101011", "1101101101", "1101010111", //
    "1101111011", "1101111101", "1110110111", "1101010101", "1101011101", "1110111011", "1011111011", "1101111111", //
    "1", "111111111", "101011111", "111110101", "111011011", "1011010101", "1010111011", "101111111", //
    "11111011", "11110111", "101101111", "111011111", "1110101", "110101", "1010111", "110101111", //
    "10110111", "10111101", "11101101", "11111111", "101110111", "101011011", "101101011", "110101101", //
    "110101011", "110110111", "11110101", "110111101", "111101101", "1010101", "111010111", "1010101111", //
    "1010111101", "1111101", "11101011", "10101101", "10110101", "1110111", "11011011", "11111101", //
    "101010101", "1111111", "111111101", "101111101", "11010111", "10111011", "11011101", "10101011", //
    "11010101", "111011101", "10101111", "1101111", "1101101", "101010111", "110110101", "101011101", //
    "101110101", "101111011", "1010101101", "111110111", "111101111", "111111011", "1010111111", "101101101", //
    "1011011111", "1011", "1011111", "101111", "101101", "11", "111101", "1011011", //
    "101011", "1101", "111101011", "10111111", "11011", "111011", "1111", "111", //
    "111111", "110111111", "10101", "10111", "101", "110111", "1111011", "1101011", //
    "11011111", "1011101", "111010101", "1010110111", "110111011", "1010110101", "1011010111", "1110110101",
];

/// Symbol rate (Bd).
pub const BAUD: f64 = 31.25;

/// The bits of a text: each character's code followed by 00.
pub fn encode(text: &str) -> Vec<u8> {
    let mut b = Vec::new();
    for ch in text.chars() {
        let c = ch as usize;
        if c < 128 {
            b.extend(VARICODE[c].bytes().map(|x| x - b'0'));
            b.extend([0, 0]);
        }
    }
    b
}

/// Code (bits as an integer, first bit most significant, with its length)
/// -> character.
fn decode_table() -> Vec<(u32, u8, u8)> {
    VARICODE
        .iter()
        .enumerate()
        .map(|(i, s)| (s.bytes().fold(0u32, |a, b| (a << 1) | (b - b'0') as u32), s.len() as u8, i as u8))
        .collect()
}

/// Varicode bits -> characters.
#[derive(Clone)]
pub struct VaricodeReader {
    table: Vec<(u32, u8, u8)>,
    acc: u32,
    len: u8,
    last: u8,
}

impl Default for VaricodeReader {
    fn default() -> Self {
        VaricodeReader { table: decode_table(), acc: 0, len: 0, last: 1 }
    }
}

impl VaricodeReader {
    /// One bit; a character when a 00 ends a code. Only printable ASCII,
    /// carriage return and line feed come out.
    pub fn bit(&mut self, b: u8) -> Option<char> {
        let mut out = None;
        if b == 0 && self.last == 0 {
            // acc holds the code followed by one 0.
            if self.len > 1 {
                let code = self.acc >> 1;
                let len = self.len - 1;
                if let Some(&(_, _, c)) = self.table.iter().find(|&&(v, l, _)| v == code && l == len) {
                    if (32..127).contains(&c) || c == b'\n' || c == b'\r' {
                        out = Some(c as char);
                    }
                }
            }
            self.acc = 0;
            self.len = 0;
        } else if self.len == 0 && b == 0 {
            // Zeros between characters.
        } else {
            self.acc = (self.acc << 1) | b as u32;
            self.len += 1;
            if self.len > 12 {
                self.acc = 0;
                self.len = 0;
            }
        }
        self.last = b;
        out
    }
}

/// Tunable parameters (defaults are the measured choice).
#[derive(Clone, Debug)]
pub struct Params {
    /// Candidate: power within +-27 Hz over the floor.
    pub min_ratio: f32,
    /// Mean cos(2 dphi) of the symbols for PSK31 (noise ~0).
    pub min_phase_q: f32,
    /// Reversals on the clock: mean of 1 - (envelope at the boundary /
    /// at the centre)^2 over the reversals (PSK31 ~1, noise ~0.31, a carrier ~0).
    pub min_clock_q: f32,
    /// Time to prove a candidate, s; time without the signal before it is
    /// let go, s.
    pub try_s: f64,
    pub lose_s: f64,
}

impl Default for Params {
    fn default() -> Self {
        Params { min_ratio: 2.5, min_phase_q: 0.45, min_clock_q: 0.62, try_s: 3.0, lose_s: 5.0 }
    }
}

const SPEC_N: usize = 512;
const DEC_RATE: f64 = 500.0;
const SPS: usize = 16;
/// Spectrum average (per hop of SPEC_N samples).
const SPEC_ALPHA: f32 = 0.15;
/// Quality averages (per symbol).
const Q_ALPHA: f32 = 1.0 / 24.0;
const PROF_ALPHA: f32 = 1.0 / 40.0;
const REV_ALPHA: f32 = 1.0 / 16.0;
/// Share of each neighbouring symbol in a matched-filter sample.
const ISI: f32 = 1.0 / 6.0;
/// Symbols per update of the frequency loop.
const AFC_BLOCK: usize = 8;
/// Pull range of the frequency loop around its centre, Hz.
const AFC_RANGE_HZ: f64 = 6.0;
/// A candidate not proven within the trial is not tried again for this
/// long, s.
const REFUSE_S: f64 = 5.0;
/// Characters wait this long (s) for the signal to be proven.
const PENDING_S: f64 = 4.0;
/// Input history replayed into a new demodulator (s).
const HISTORY_S: f64 = 2.0;
/// Delay of the averaged spectrum in showing a new signal, s.
const ONSET_LAG_S: f64 = 0.7;

/// The demodulator on one frequency.
struct Demod {
    rate: f64,
    /// Frequency (Hz in the slice) and the mixer's phase (cycles).
    freq: f64,
    phase: f64,
    /// Decimating low-pass (taps at the input rate) and its delay line.
    lp: Vec<f32>,
    dl: Vec<Complex32>,
    dpos: usize,
    decim: usize,
    count: usize,
    /// Matched filter at 500 Hz.
    mf: [f32; 2 * SPS],
    mdl: [Complex32; 2 * SPS],
    mpos: usize,
    /// Sample phase (0..SPS), the energy profile over it, the last symbol
    /// of filter outputs.
    k: usize,
    prof: [f32; SPS],
    yring: [Complex32; SPS],
    rev_q: f32,
    sample_at: usize,
    prev: Complex32,
    have_prev: bool,
    afc_gain: f64,
    afc_acc: Complex32,
    afc_n: usize,
    blocks: u32,
    /// The last two matched-filter samples at the symbol times.
    ys: [Complex32; 2],
    edge: Complex32,
    /// Centre of the frequency loop's range: the candidate's frequency,
    /// following the signal while it is proven (the squared difference
    /// also locks at half the baud rate off, which the range keeps out).
    f0: f64,
    reader: VaricodeReader,
    /// Quality averages.
    phase_q: f32,
    symbols: u64,
    /// Time of the demodulator, s (input samples / rate).
    t: f64,
}

impl Demod {
    fn new(rate: f64, freq: f64) -> Demod {
        let decim = (rate / DEC_RATE).round().max(1.0) as usize;
        // Windowed-sinc low-pass, cutoff 70 Hz, Blackman, about 0.8 symbol.
        let ntaps = ((rate / DEC_RATE) * 12.0) as usize | 1;
        let fc = 70.0 / rate;
        let mid = (ntaps / 2) as f64;
        let mut lp: Vec<f32> = (0..ntaps)
            .map(|i| {
                let x = i as f64 - mid;
                let s = if x == 0.0 { 2.0 * fc } else { (2.0 * PI * fc * x).sin() / (PI * x) };
                let w = 0.42 - 0.5 * (2.0 * PI * i as f64 / (ntaps - 1) as f64).cos() + 0.08 * (4.0 * PI * i as f64 / (ntaps - 1) as f64).cos();
                (s * w) as f32
            })
            .collect();
        let g: f32 = lp.iter().sum();
        for v in &mut lp {
            *v /= g;
        }
        let mut mf = [0f32; 2 * SPS];
        for (i, v) in mf.iter_mut().enumerate() {
            let x = (i as f64 + 0.5 - SPS as f64) / SPS as f64;
            *v = (0.5 * (1.0 + (PI * x).cos())) as f32 / SPS as f32;
        }
        Demod {
            rate,
            freq,
            phase: 0.0,
            dl: vec![Complex32::new(0.0, 0.0); lp.len()],
            lp,
            dpos: 0,
            decim,
            count: 0,
            mf,
            mdl: [Complex32::new(0.0, 0.0); 2 * SPS],
            mpos: 0,
            k: 0,
            prof: [0.0; SPS],
            yring: [Complex32::new(0.0, 0.0); SPS],
            rev_q: 0.0,
            sample_at: 0,
            prev: Complex32::new(0.0, 0.0),
            have_prev: false,
            afc_gain: 0.8,
            afc_acc: Complex32::new(0.0, 0.0),
            afc_n: 0,
            blocks: 0,
            ys: [Complex32::new(0.0, 0.0); 2],
            edge: Complex32::new(0.0, 0.0),
            f0: freq,
            reader: VaricodeReader::default(),
            phase_q: 0.0,
            symbols: 0,
            t: 0.0,
        }
    }

    /// The reversals on the clock (see [`Params::min_clock_q`]).
    fn clock_q(&self) -> f32 {
        self.rev_q
    }

    /// Input samples; decoded characters with their time go to `out`.
    fn process(&mut self, x: &[Complex32], out: &mut Vec<(f64, char)>) {
        let n = self.lp.len();
        for &s in x {
            self.t += 1.0 / self.rate;
            let (si, co) = (2.0 * PI * self.phase).sin_cos();
            let m = s * Complex32::new(co as f32, -si as f32);
            self.phase += self.freq / self.rate;
            self.phase -= self.phase.floor();
            self.dl[self.dpos] = m;
            self.dpos = (self.dpos + 1) % n;
            self.count += 1;
            if self.count < self.decim {
                continue;
            }
            self.count = 0;
            let mut acc = Complex32::new(0.0, 0.0);
            for (j, &h) in self.lp.iter().enumerate() {
                acc += self.dl[(self.dpos + j) % n] * h;
            }
            self.sample500(acc, out);
        }
    }

    fn sample500(&mut self, z: Complex32, out: &mut Vec<(f64, char)>) {
        self.mdl[self.mpos] = z;
        self.mpos = (self.mpos + 1) % (2 * SPS);
        let mut y = Complex32::new(0.0, 0.0);
        for (j, &h) in self.mf.iter().enumerate() {
            y += self.mdl[(self.mpos + j) % (2 * SPS)] * h;
        }
        let e = y.norm_sqr();
        self.prof[self.k] += PROF_ALPHA * (e - self.prof[self.k]);
        self.yring[self.k] = y;
        if self.k == self.sample_at {
            let edge = self.yring[(self.k + SPS / 2) % SPS];
            self.symbol(y, edge, out);
        }
        self.k += 1;
        if self.k == SPS {
            self.k = 0;
            // Timing: the phase of the energy peak (with a little hysteresis).
            let (mut best, mut bv) = (self.sample_at, self.prof[self.sample_at] * 1.05);
            for (i, &v) in self.prof.iter().enumerate() {
                if v > bv {
                    best = i;
                    bv = v;
                }
            }
            self.sample_at = best;
        }
    }

    fn symbol(&mut self, y_new: Complex32, edge: Complex32, out: &mut Vec<(f64, char)>) {
        // The matched filter leaves a sixth of each neighbour in a symbol
        // (the Hann pulses overlap): taken off, one symbol late.
        let y = self.ys[1] - (self.ys[0] + y_new) * ISI;
        // For the clock check: the raw centre and the boundary before it.
        let (centre, edge) = (self.ys[1], std::mem::replace(&mut self.edge, edge));
        self.ys = [self.ys[1], y_new];
        if !self.have_prev {
            self.prev = y;
            self.have_prev = true;
            return;
        }
        let d = y * self.prev.conj();
        self.prev = y;
        self.symbols += 1;
        let d2 = d * d;
        let mag = d2.norm();
        let c2 = if mag > 0.0 { d2.re / mag } else { 0.0 };
        self.phase_q += Q_ALPHA * (c2 - self.phase_q);
        // Frequency loop: the rotation per symbol of the squared
        // difference (the data taken out), halved, averaged over a block
        // of symbols; only when the block is coherent (noise is not), and
        // within a range of its centre.
        if mag > 0.0 {
            self.afc_acc += d2 / mag;
            self.afc_n += 1;
            if self.afc_n == AFC_BLOCK {
                let coh = self.afc_acc.norm() / AFC_BLOCK as f32;
                if coh > 0.5 {
                    let err = (self.afc_acc.im as f64).atan2(self.afc_acc.re as f64) / 2.0;
                    self.freq += self.afc_gain * err * BAUD / (2.0 * PI);
                    self.freq = self.freq.clamp(self.f0 - AFC_RANGE_HZ, self.f0 + AFC_RANGE_HZ);
                    self.blocks += 1;
                    if self.blocks >= 4 && self.phase_q > 0.6 {
                        self.f0 = self.freq;
                        self.afc_gain = 0.3;
                    }
                }
                self.afc_acc = Complex32::new(0.0, 0.0);
                self.afc_n = 0;
            }
        }
        let bit = (d.re > 0.0) as u8;
        if bit == 0 {
            let c = centre.norm_sqr();
            let r = if c > 0.0 { (1.0 - edge.norm_sqr() / c).clamp(0.0, 1.0) } else { 0.0 };
            self.rev_q += REV_ALPHA * (r - self.rev_q);
        }
        if let Some(c) = self.reader.bit(bit) {
            out.push((self.t, c));
        }
    }

    fn is_psk(&self, p: &Params) -> bool {
        self.symbols > 24 && self.phase_q >= p.min_phase_q && self.clock_q() >= p.min_clock_q
    }
}

/// What the decoder follows.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Status {
    /// Frequency in the slice (Hz from its centre).
    pub offset_hz: f64,
    /// The signal is proven PSK31 now.
    pub locked: bool,
    pub phase_q: f32,
    pub clock_q: f32,
}

/// The receiver: complex slice in (any rate of a few kHz, 0 Hz = centre of
/// the listening band), text out.
pub struct Psk31Decoder {
    rate: f64,
    half: f64,
    p: Params,
    fft: Arc<dyn Fft<f32>>,
    fbuf: Vec<Complex32>,
    scratch: Vec<Complex32>,
    win: Vec<f32>,
    hop: Vec<Complex32>,
    avg: Vec<f32>,
    hops: u64,
    history: VecDeque<Complex32>,
    demod: Option<Demod>,
    /// Time the demodulator started, was last proven (s, receiver time).
    started: f64,
    proven_at: Option<f64>,
    /// When the signal tried appeared, s.
    onset: f64,
    t: f64,
    /// Candidates refused (frequency, until).
    refused: Vec<(f64, f64)>,
    /// Candidates seen in consecutive hops (frequency, hops).
    seen: Vec<(f64, u32)>,
    pending: Vec<(f64, char)>,
    chars: Vec<(f64, char)>,
}

impl Psk31Decoder {
    /// `half_band_hz`: the band searched either side of the slice's centre.
    pub fn new(rate: f64, half_band_hz: f64) -> Self {
        Self::with_params(rate, half_band_hz, Params::default())
    }

    pub fn with_params(rate: f64, half_band_hz: f64, p: Params) -> Self {
        let mut planner = FftPlanner::<f32>::new();
        let fft = planner.plan_fft_forward(SPEC_N);
        let scratch = vec![Complex32::new(0.0, 0.0); fft.get_inplace_scratch_len()];
        let win = (0..SPEC_N).map(|i| (0.5 - 0.5 * (2.0 * PI * i as f64 / SPEC_N as f64).cos()) as f32).collect();
        Psk31Decoder {
            rate,
            half: half_band_hz.min(0.45 * rate),
            p,
            fft,
            fbuf: vec![Complex32::new(0.0, 0.0); SPEC_N],
            scratch,
            win,
            hop: Vec::with_capacity(SPEC_N),
            avg: vec![0.0; SPEC_N],
            hops: 0,
            history: VecDeque::with_capacity((HISTORY_S * rate) as usize + 1),
            demod: None,
            started: 0.0,
            onset: 0.0,
            proven_at: None,
            t: 0.0,
            refused: Vec::new(),
            seen: Vec::new(),
            pending: Vec::new(),
            chars: Vec::new(),
        }
    }

    /// Bytes held (buffers and tables).
    pub fn heap_bytes(&self) -> usize {
        (self.fbuf.capacity() + self.scratch.capacity() + self.hop.capacity() + self.history.capacity() + SPEC_N) * 8
            + (self.win.capacity() + self.avg.capacity()) * 4
            + self.demod.as_ref().map_or(0, |d| (d.lp.capacity() + d.dl.capacity() * 2) * 4)
            + 128 * 12
    }

    /// The signal followed, if any.
    pub fn status(&self) -> Option<Status> {
        self.demod.as_ref().map(|d| Status { offset_hz: d.freq, locked: self.proven_at.is_some() && d.is_psk(&self.p), phase_q: d.phase_q, clock_q: d.clock_q() })
    }

    /// Slice samples in; text of the proven signal appended to `text`.
    pub fn process(&mut self, x: &[Complex32], text: &mut String) {
        let hist_max = (HISTORY_S * self.rate) as usize;
        let mut i = 0;
        while i < x.len() {
            let take = (SPEC_N - self.hop.len()).min(x.len() - i);
            let part = &x[i..i + take];
            self.hop.extend_from_slice(part);
            for &s in part {
                if self.history.len() >= hist_max {
                    self.history.pop_front();
                }
                self.history.push_back(s);
            }
            self.t += take as f64 / self.rate;
            if let Some(d) = self.demod.as_mut() {
                d.process(part, &mut self.chars);
            }
            i += take;
            if self.hop.len() == SPEC_N {
                self.spectrum_hop();
                self.hop.clear();
                self.manage();
            }
            self.gate(text);
        }
    }

    fn spectrum_hop(&mut self) {
        for (k, v) in self.fbuf.iter_mut().enumerate() {
            *v = self.hop[k] * self.win[k];
        }
        self.fft.process_with_scratch(&mut self.fbuf, &mut self.scratch);
        let a = if self.hops < 6 { 1.0 / (self.hops + 1) as f32 } else { SPEC_ALPHA };
        for (k, v) in self.avg.iter_mut().enumerate() {
            *v += a * (self.fbuf[k].norm_sqr() - *v);
        }
        self.hops += 1;
    }

    fn bin_hz(&self) -> f64 {
        self.rate / SPEC_N as f64
    }

    fn power(&self, k: i64) -> f32 {
        self.avg[k.rem_euclid(SPEC_N as i64) as usize]
    }

    /// PSK31-like signals in the band: (frequency, ratio), nearest the
    /// centre first.
    fn candidates(&self) -> Vec<(f64, f32)> {
        let df = self.bin_hz();
        let kmax = (self.half / df).floor() as i64;
        let mut band: Vec<f32> = (-kmax..=kmax).map(|k| self.power(k)).collect();
        band.sort_by(f32::total_cmp);
        let floor = band[band.len() / 2].max(1e-30);
        let w = (27.0 / df).round() as i64;
        let sum = |k: i64| (-w..=w).map(|j| self.power(k + j)).sum::<f32>() / ((2 * w + 1) as f32 * floor);
        let mut out = Vec::new();
        for k in -kmax + w..=kmax - w {
            let v = sum(k);
            if v < self.p.min_ratio {
                continue;
            }
            if (k - 5..=k + 5).any(|o| o != k && (sum(o) > v || (sum(o) == v && o < k))) {
                continue;
            }
            // Power-weighted centre within +-27 Hz.
            let (mut sw, mut sf) = (0f64, 0f64);
            for j in -w..=w {
                let p = (self.power(k + j) - floor).max(0.0) as f64;
                sw += p;
                sf += p * (k + j) as f64 * df;
            }
            out.push((if sw > 0.0 { sf / sw } else { k as f64 * df }, v));
        }
        out.sort_by(|a, b| a.0.abs().total_cmp(&b.0.abs()));
        out
    }

    fn manage(&mut self) {
        let now = self.t;
        self.refused.retain(|r| r.1 > now);
        let proven_now = self.demod.as_ref().is_some_and(|d| d.is_psk(&self.p));
        if self.demod.is_some() {
            if proven_now {
                self.proven_at = Some(now);
            }
            let give_up = match self.proven_at {
                // Never proven within the trial: refused for a while.
                None => now - self.started > self.p.try_s,
                Some(t) => now - t > self.p.lose_s,
            };
            if give_up {
                let f = self.demod.as_ref().map_or(0.0, |d| d.freq);
                if self.proven_at.is_none() {
                    self.refused.push((f, now + REFUSE_S));
                }
                self.demod = None;
                self.proven_at = None;
                self.pending.clear();
            }
            return;
        }
        if self.hops < 6 {
            return;
        }
        // A candidate seen in three consecutive hops, nearest the centre.
        let cands = self.candidates();
        let mut seen = Vec::new();
        for &(f, _) in &cands {
            let n = self.seen.iter().find(|s| (s.0 - f).abs() < 12.0).map_or(0, |s| s.1);
            seen.push((f, n + 1));
        }
        self.seen = seen;
        // The nearest one not refused, once seen in three hops (a farther
        // one is not taken meanwhile).
        let pick = self.seen.iter().find(|s| !self.refused.iter().any(|r| (r.0 - s.0).abs() < 20.0)).filter(|s| s.1 >= 3).copied();
        if let Some((f, hops)) = pick {
            // Characters from before the signal appeared (the history is
            // replayed) are noise: the spectrum shows it a little late.
            self.onset = now - hops as f64 * SPEC_N as f64 / self.rate - ONSET_LAG_S;
            let mut d = Demod::new(self.rate, f);
            let hist: Vec<Complex32> = self.history.iter().copied().collect();
            d.t = now - hist.len() as f64 / self.rate;
            d.process(&hist, &mut self.chars);
            self.demod = Some(d);
            self.started = now;
            self.proven_at = None;
        }
    }

    /// Characters out only while the signal is proven; waiting ones are
    /// dropped after [`PENDING_S`].
    fn gate(&mut self, text: &mut String) {
        if self.chars.is_empty() && self.pending.is_empty() {
            return;
        }
        self.pending.append(&mut self.chars);
        let proven = self.demod.as_ref().is_some_and(|d| d.is_psk(&self.p));
        if proven {
            for (t, c) in self.pending.drain(..) {
                if t >= self.onset {
                    text.push(c);
                }
            }
        } else {
            let now = self.t;
            self.pending.retain(|p| now - p.0 <= PENDING_S);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::synth::baseband;
    use super::*;

    #[test]
    fn varicode_round_trip() {
        let text = "CQ CQ de K1ABC K1ABC pse k\r\n0123456789 ?!.,:;";
        let mut r = VaricodeReader::default();
        let mut out = String::new();
        for _ in 0..10 {
            r.bit(0);
        }
        for b in encode(text) {
            if let Some(c) = r.bit(b) {
                out.push(c);
            }
        }
        assert_eq!(out, text);
        // Every code: no 00 inside, starts and ends with 1, all different.
        for (i, s) in VARICODE.iter().enumerate() {
            assert!(s.starts_with('1') && s.ends_with('1') && !s.contains("00"), "{i}");
            assert!(VARICODE.iter().filter(|t| t == &s).count() == 1);
        }
    }

    fn noise(n: usize, sigma: f64, seed: u64) -> Vec<Complex32> {
        let mut s = seed;
        let mut u = || {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            ((s >> 11) as f64 + 0.5) / (1u64 << 53) as f64
        };
        (0..n)
            .map(|_| {
                let r = (-2.0 * u().ln()).sqrt() * sigma;
                let a = 2.0 * PI * u();
                Complex32::new((r * a.cos()) as f32, (r * a.sin()) as f32)
            })
            .collect()
    }

    fn run(x: &[Complex32], rate: f64) -> String {
        let mut d = Psk31Decoder::new(rate, 1400.0);
        let mut t = String::new();
        for c in x.chunks(400) {
            d.process(c, &mut t);
        }
        t
    }

    #[test]
    fn round_trip_with_noise_and_offset() {
        let rate = 4000.0;
        let text = "CQ CQ de K1ABC K1ABC K1ABC pse k\r\nthe quick brown fox jumps over the lazy dog 0123456789 ";
        let sig = baseband(text, rate, 230.0, 0.5, 0.0);
        let mut x = noise(sig.len() + (rate * 2.0) as usize, (0.5f64).sqrt(), 5);
        // S/N -6 dB in 2500 Hz.
        let a = (10f64.powf(-0.6) * 2500.0 / rate).sqrt() as f32;
        for (i, s) in sig.iter().enumerate() {
            x[i + (rate * 0.5) as usize] += s * a;
        }
        let t = run(&x, rate);
        assert!(t.contains("the quick brown fox jumps over the lazy dog 0123456789"), "{t:?}");
    }

    #[test]
    fn silent_on_noise_and_carriers() {
        let rate = 4000.0;
        let mut x = noise((rate * 30.0) as usize, 1.0, 9);
        assert!(run(&x, rate).chars().count() <= 1);
        for (i, v) in x.iter_mut().enumerate() {
            let t = i as f64 / rate;
            for f in [0.0, 100.0, 120.0] {
                let p = 2.0 * PI * f * t;
                *v += Complex32::new(p.cos() as f32, p.sin() as f32) * 0.3;
            }
        }
        let t = run(&x, rate);
        assert!(t.chars().count() <= 1, "{t:?}");
    }
}
