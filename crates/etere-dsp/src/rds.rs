//! RDS (IEC 62106, EN 50067) decoder for FM broadcast: what a station says of
//! itself (name, RadioText, PI code, programme type, traffic flags, other
//! frequencies, clock, country, title and artist on air), from the FM
//! discriminator output (the multiplex signal).
//!
//! Chain, all at a fraction of the multiplex rate:
//!
//! 1. A frequency-translating decimating FIR brings the 57 kHz subcarrier to
//!    0 Hz and decimates to `>= 5 * 2375 * 2` Hz (outputs computed only at
//!    the decimated instants).
//! 2. A Kaiser-windowed root-raised-cosine filter (roll-off 1, period of one
//!    biphase half-symbol) decimates by 2. The RDS shaping (cos^2 spectrum,
//!    zero at 2375 Hz) is a raised cosine of roll-off 1 at 2375 half-symbols/s
//!    split equally between transmitter and receiver, so this is the matched
//!    filter and the half-symbol samples are free of inter-symbol interference.
//! 3. AGC, Costas loop (BPSK, decision-free I*Q error; no use of the 19 kHz
//!    pilot, which mono stations do not have), Gardner timing recovery on the
//!    half-symbols with cubic interpolation.
//! 4. Biphase pairing (the half-symbol pairing that gives the larger mean
//!    |first - second| is the bit clock), differential decoding (removes the
//!    Costas 180 degree ambiguity), block synchronisation by syndromes, groups
//!    0A/0B (PS, flags, other frequencies: [`af`]), 1A (country), 2A/2B
//!    (RadioText), 3A and the group it names (RadioText Plus: [`rtplus`]), 4A
//!    (clock), 10A (programme type name). Nothing is taken from traffic
//!    message, paging, other-network and in-house groups.
//!
//! Only blocks whose syndrome is exact are used (no error correction): a wrong
//! name is worse than a late one. A PS or RadioText piece (2 characters) is
//! shown once it has been received twice identically; the PI and every other
//! value likewise, but for the clock (sent once a minute: its four blocks
//! must be exact and the time possible).
//!
//! The per-sample path does not allocate (a new title does, when it comes).

pub mod af;
pub mod rtplus;
pub mod tables;
#[cfg(test)]
#[path = "rds/tests.rs"]
mod group_tests;

use crate::fir::{kaiser, kaiser_beta, kaiser_taps, lowpass};
use crate::plus::OnAir;
use std::f64::consts::PI;

/// Lowest multiplex rate accepted: the 57 kHz +- 2.4 kHz band must be inside
/// the Nyquist band with room for the first decimation filter.
pub const MIN_RATE: f64 = 128_000.0;
/// RDS subcarrier (3 x 19 kHz).
const SUBCARRIER_HZ: f64 = 57_000.0;
/// Biphase half-symbols per second (2 x 1187.5 bit/s).
const HALF_RATE: f64 = 2_375.0;
/// One-sided RDS band (the standard's spectrum ends at 2.4 kHz).
const BAND_HZ: f64 = 2_400.0;
/// Stopband attenuation of the decimation filters (as the rest of the crate).
const ATTEN_DB: f64 = 60.0;
/// Minimum samples per half-symbol at the baseband rate (keeps the cubic
/// interpolation of the timing recovery accurate).
const MIN_SAMPLES_PER_HALF: f64 = 5.0;
/// Matched filter span, half-symbols each side of the centre (the roll-off-1
/// root raised cosine is below -48 dB of its peak there).
const MF_SPAN: f64 = 4.0;
/// AGC power average time constant, in half-symbols.
const AGC_HALF_SYMBOLS: f64 = 16.0;
/// Costas loop noise bandwidth, Hz. The subcarrier may be off by the
/// standard's +-6 Hz tolerance (mono stations, no pilot lock) plus the
/// receiver clock error (5.7 Hz at 100 ppm); the second-order loop's lock-in
/// range 2*zeta*omega_n is 12.7 Hz at 30 Hz, covering both.
const COSTAS_BN_HZ: f64 = 30.0;
/// Timing loop noise bandwidth, as a fraction of the half-symbol rate.
const TIMING_BN_T: f64 = 0.005;
/// Gardner detector gain per sample of timing error for roll-off-1 pulses
/// at unit power: 2 * amplitude^2 * (pi / samples per half-symbol) * 0.75
/// (three quarters of half-symbol boundaries carry a transition in biphase);
/// divided by samples per half-symbol at run time.
const GARDNER_KD_NUM: f64 = 2.0 * (4.0 / 3.0) * PI * 0.75;
/// Loop damping.
const ZETA: f64 = std::f64::consts::FRAC_1_SQRT_2;
/// Largest timing-period departure from nominal (far beyond any crystal).
const MAX_PERIOD_DEV: f64 = 0.005;
/// Biphase clock choice: average over this many bits.
const CLOCK_AVG_BITS: f32 = 64.0;
/// Sync is dropped when more than `SYNC_LOSS_BAD` of the last `SYNC_WINDOW`
/// blocks are bad (the figures of the standard's decoder guidance,
/// EN 50067 annex C.1.2).
const SYNC_WINDOW: u32 = 50;
const SYNC_LOSS_BAD: u32 = 45;
/// Sync acquisition: two matching syndromes at most this many blocks apart
/// (one group), in the right block order.
const SYNC_MAX_BLOCKS: u64 = 4;

/// Parity-check matrix of the standard (rows for bits 25 .. 0 of a block).
const PARITY_CHECK: [u16; 26] = [
    0x200, 0x100, 0x080, 0x040, 0x020, 0x010, 0x008, 0x004, 0x002, 0x001, 0x2DC, 0x16E, 0x0B7,
    0x287, 0x39F, 0x313, 0x355, 0x376, 0x1BB, 0x201, 0x3DC, 0x1EE, 0x0F7, 0x2A7, 0x38F, 0x31B,
];
/// Syndromes of the offset words A, B, C, C', D (as listed in the standard).
const SYNDROMES: [(u16, Offset); 5] = [
    (0x3D8, Offset::A),
    (0x3D4, Offset::B),
    (0x25C, Offset::C),
    (0x3CC, Offset::Cp),
    (0x258, Offset::D),
];

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Offset {
    A,
    B,
    C,
    Cp,
    D,
}

impl Offset {
    fn position(self) -> u8 {
        match self {
            Offset::A => 0,
            Offset::B => 1,
            Offset::C | Offset::Cp => 2,
            Offset::D => 3,
        }
    }
}

fn syndrome(block: u32) -> u16 {
    let mut s = 0u16;
    for (i, row) in PARITY_CHECK.iter().enumerate() {
        if block >> (25 - i) & 1 != 0 {
            s ^= row;
        }
    }
    s
}

fn offset_of(block: u32) -> Option<Offset> {
    let s = syndrome(block);
    SYNDROMES.iter().find(|(v, _)| *v == s).map(|&(_, o)| o)
}

/// Root raised cosine of roll-off 1, unit symbol period, at `u` periods.
fn rrc1(u: f64) -> f64 {
    let d = 1.0 - 16.0 * u * u;
    if d.abs() < 1e-9 {
        1.0
    } else {
        4.0 * (2.0 * PI * u).cos() / (PI * d)
    }
}

fn dot(a: &[f32], b: &[f32]) -> f32 {
    let mut acc = [0f32; 8];
    let (ac, ar) = a.as_chunks::<8>();
    let (bc, br) = b.as_chunks::<8>();
    for (x, y) in ac.iter().zip(bc) {
        for ((s, p), q) in acc.iter_mut().zip(x).zip(y) {
            *s += p * q;
        }
    }
    acc.iter().sum::<f32>() + ar.iter().zip(br).map(|(p, q)| p * q).sum::<f32>()
}

/// Real input, 57 kHz down-conversion folded into a decimating FIR.
struct Mixer {
    d: usize,
    /// Taps `h[k] cos(w k)`, `h[k] sin(w k)`, oldest sample first.
    tc: Vec<f32>,
    ts: Vec<f32>,
    /// Doubled ring, so the window is contiguous.
    buf: Vec<f32>,
    pos: usize,
    cnt: usize,
    phase: f64,
    step: f64,
}

impl Mixer {
    fn new(fs: f64, d: usize) -> Self {
        let fs1 = fs / d as f64;
        let n = kaiser_taps(ATTEN_DB, (fs1 - 2.0 * BAND_HZ) / fs) | 1;
        let h = lowpass(0.5 / d as f64, n, ATTEN_DB);
        let w = 2.0 * PI * SUBCARRIER_HZ / fs;
        let (mut tc, mut ts) = (vec![0f32; n], vec![0f32; n]);
        for i in 0..n {
            let k = (n - 1 - i) as f64;
            tc[i] = h[n - 1 - i] * (w * k).cos() as f32;
            ts[i] = h[n - 1 - i] * (w * k).sin() as f32;
        }
        Mixer { d, tc, ts, buf: vec![0.0; 2 * n], pos: 0, cnt: 0, phase: 0.0, step: (w * d as f64) % (2.0 * PI) }
    }

    fn reset(&mut self) {
        self.buf.fill(0.0);
        self.pos = 0;
        self.cnt = 0;
        self.phase = 0.0;
    }

    #[inline]
    fn push(&mut self, x: f32) -> Option<(f32, f32)> {
        let n = self.tc.len();
        self.buf[self.pos] = x;
        self.buf[self.pos + n] = x;
        self.pos += 1;
        if self.pos == n {
            self.pos = 0;
        }
        self.cnt += 1;
        if self.cnt < self.d {
            return None;
        }
        self.cnt = 0;
        let w = &self.buf[self.pos..self.pos + n];
        let (a, b) = (dot(w, &self.tc), dot(w, &self.ts));
        // (a + jb) * exp(-j phase)
        let (s, c) = self.phase.sin_cos();
        let (s, c) = (s as f32, c as f32);
        self.phase += self.step;
        if self.phase >= 2.0 * PI {
            self.phase -= 2.0 * PI;
        }
        Some((a * c + b * s, b * c - a * s))
    }
}

/// Complex input, real taps, decimation by `d`.
struct Decimator {
    d: usize,
    h: Vec<f32>,
    re: Vec<f32>,
    im: Vec<f32>,
    pos: usize,
    cnt: usize,
}

impl Decimator {
    fn reset(&mut self) {
        self.re.fill(0.0);
        self.im.fill(0.0);
        self.pos = 0;
        self.cnt = 0;
    }

    #[inline]
    fn push(&mut self, x: (f32, f32)) -> Option<(f32, f32)> {
        let n = self.h.len();
        self.re[self.pos] = x.0;
        self.re[self.pos + n] = x.0;
        self.im[self.pos] = x.1;
        self.im[self.pos + n] = x.1;
        self.pos += 1;
        if self.pos == n {
            self.pos = 0;
        }
        self.cnt += 1;
        if self.cnt < self.d {
            return None;
        }
        self.cnt = 0;
        Some((dot(&self.re[self.pos..self.pos + n], &self.h), dot(&self.im[self.pos..self.pos + n], &self.h)))
    }
}

/// Second-order loop gains (proportional, integral) for a noise bandwidth
/// `bn_t` (cycles per update) and detector gain `kd`.
fn loop_gains(bn_t: f64, kd: f64) -> (f64, f64) {
    let th = bn_t / (ZETA + 0.25 / ZETA);
    let d = 1.0 + 2.0 * ZETA * th + th * th;
    (4.0 * ZETA * th / d / kd, 4.0 * th * th / d / kd)
}

/// A value shown once it has been received twice in a row.
#[derive(Clone, Copy)]
struct Twice<T> {
    last: Option<T>,
    sure: Option<T>,
}

impl<T: Copy + PartialEq> Twice<T> {
    const NEW: Self = Twice { last: None, sure: None };

    fn seen(&mut self, v: T, gen: &mut u64) {
        if self.last == Some(v) && self.sure != Some(v) {
            self.sure = Some(v);
            *gen += 1;
        }
        self.last = Some(v);
    }
}

/// RDS decoder. Feed it the FM discriminator output at the rate given to
/// [`RdsDecoder::new`] (any scale).
pub struct RdsDecoder {
    mixer: Mixer,
    mf: Decimator,
    // AGC
    pwr: f32,
    pwr_a: f32,
    // Costas loop
    theta: f32,
    freq: f32,
    c_p: f32,
    c_i: f32,
    // Timing recovery
    hist: [f32; 4],
    tau: f64,
    period: f64,
    period0: f64,
    t_p: f64,
    t_i: f64,
    mid_next: bool,
    y_mid: f32,
    y_prev: f32,
    // Biphase / differential
    hs_prev: f32,
    hs_parity: usize,
    clock: [f32; 2],
    prev_sym: bool,
    // Blocks
    reg: u32,
    bits: u64,
    synced: bool,
    matches: [(u64, u8); 4],
    n_matches: usize,
    next_pos: u8,
    bits_to_block: u32,
    err_window: u64,
    group: [u16; 4],
    valid: [bool; 4],
    c_prime: bool,
    good: u64,
    total: u64,
    // Decoded data
    pi_cand: Option<u16>,
    pi: Option<u16>,
    ps_rx: [Option<[u8; 2]>; 4],
    ps: [Option<[u8; 2]>; 4],
    rt_flag: Option<(bool, bool)>,
    rt_rx: [Option<[u8; 2]>; 32],
    rt: [Option<[u8; 2]>; 32],
    pty: Twice<u8>,
    traffic: Twice<bool>,
    announcement: Twice<bool>,
    stereo: Twice<bool>,
    ecc: Twice<u8>,
    ptyn_flag: Option<bool>,
    ptyn: [Twice<[u8; 2]>; 4],
    af: af::OtherFrequencies,
    plus: rtplus::RtPlus,
    /// Last clock group: UTC minutes, offset (half hours), when (samples).
    clock_at: Option<(i64, i8, u64)>,
    /// Multiplex samples since the last reset, and their rate.
    samples: u64,
    rate: f64,
    generation: u64,
}

impl RdsDecoder {
    /// `None` if `rate` (Hz) is below [`MIN_RATE`].
    pub fn new(rate: f64) -> Option<Self> {
        if rate < MIN_RATE {
            return None;
        }
        let d1 = ((rate / (2.0 * MIN_SAMPLES_PER_HALF * HALF_RATE)).floor() as usize).max(1);
        let fs1 = rate / d1 as f64;
        let mixer = Mixer::new(rate, d1);
        // Matched filter at fs1, decimating by 2.
        let p1 = fs1 / HALF_RATE;
        let n2 = 2 * (MF_SPAN * p1).ceil() as usize + 1;
        let mid = (n2 - 1) as f64 / 2.0;
        let beta = kaiser_beta(ATTEN_DB);
        let mut h: Vec<f32> = (0..n2)
            .map(|i| {
                let x = i as f64 - mid;
                (rrc1(x / p1) * kaiser(x, mid + 0.5, beta)) as f32
            })
            .collect();
        let s: f32 = h.iter().sum();
        h.iter_mut().for_each(|v| *v /= s);
        let mf = Decimator { d: 2, re: vec![0.0; 2 * n2], im: vec![0.0; 2 * n2], h, pos: 0, cnt: 0 };
        let fb = fs1 / 2.0;
        let period0 = fb / HALF_RATE;
        let (c_p, c_i) = loop_gains(COSTAS_BN_HZ / fb, 1.0);
        let (t_p, t_i) = loop_gains(TIMING_BN_T, GARDNER_KD_NUM / period0);
        let mut d = RdsDecoder {
            mixer,
            mf,
            pwr: 0.0,
            pwr_a: (1.0 / (AGC_HALF_SYMBOLS * period0)) as f32,
            theta: 0.0,
            freq: 0.0,
            c_p: c_p as f32,
            c_i: c_i as f32,
            hist: [0.0; 4],
            tau: 0.0,
            period: period0,
            period0,
            t_p,
            t_i,
            mid_next: false,
            y_mid: 0.0,
            y_prev: 0.0,
            hs_prev: 0.0,
            hs_parity: 0,
            clock: [0.0; 2],
            prev_sym: false,
            reg: 0,
            bits: 0,
            synced: false,
            matches: [(0, 0); 4],
            n_matches: 0,
            next_pos: 0,
            bits_to_block: 26,
            err_window: 0,
            group: [0; 4],
            valid: [false; 4],
            c_prime: false,
            good: 0,
            total: 0,
            pi_cand: None,
            pi: None,
            ps_rx: [None; 4],
            ps: [None; 4],
            rt_flag: None,
            rt_rx: [None; 32],
            rt: [None; 32],
            pty: Twice::NEW,
            traffic: Twice::NEW,
            announcement: Twice::NEW,
            stereo: Twice::NEW,
            ecc: Twice::NEW,
            ptyn_flag: None,
            ptyn: [Twice::NEW; 4],
            af: af::OtherFrequencies::default(),
            plus: rtplus::RtPlus::default(),
            clock_at: None,
            samples: 0,
            rate,
            generation: 0,
        };
        d.reset();
        Some(d)
    }

    /// Forgets everything (new station, mode or source).
    pub fn reset(&mut self) {
        self.mixer.reset();
        self.mf.reset();
        self.pwr = 0.0;
        self.theta = 0.0;
        self.freq = 0.0;
        self.hist = [0.0; 4];
        self.tau = 0.0;
        self.period = self.period0;
        self.mid_next = false;
        self.y_mid = 0.0;
        self.y_prev = 0.0;
        self.hs_prev = 0.0;
        self.hs_parity = 0;
        self.clock = [0.0; 2];
        self.prev_sym = false;
        self.reg = 0;
        self.bits = 0;
        self.synced = false;
        self.n_matches = 0;
        self.next_pos = 0;
        self.bits_to_block = 26;
        self.err_window = 0;
        self.valid = [false; 4];
        self.good = 0;
        self.total = 0;
        self.pi_cand = None;
        self.pi = None;
        self.clear_text();
        self.generation += 1;
    }

    fn clear_text(&mut self) {
        self.ps_rx = [None; 4];
        self.ps = [None; 4];
        self.rt_flag = None;
        self.rt_rx = [None; 32];
        self.rt = [None; 32];
        self.pty = Twice::NEW;
        self.traffic = Twice::NEW;
        self.announcement = Twice::NEW;
        self.stereo = Twice::NEW;
        self.ecc = Twice::NEW;
        self.ptyn_flag = None;
        self.ptyn = [Twice::NEW; 4];
        self.af.clear();
        self.plus.clear();
        self.clock_at = None;
    }

    /// The frequency listened to, Hz: the other frequencies are those of its
    /// list when the station sends several.
    pub fn set_frequency(&mut self, hz: f64) {
        if self.af.set_tuned(hz) {
            self.generation += 1;
        }
    }

    /// Processes multiplex samples. Does not allocate.
    pub fn process(&mut self, mpx: &[f32]) {
        self.samples += mpx.len() as u64;
        for &x in mpx {
            if let Some(y) = self.mixer.push(x) {
                if let Some(z) = self.mf.push(y) {
                    self.baseband(z);
                }
            }
        }
    }

    #[inline]
    fn baseband(&mut self, (zr, zi): (f32, f32)) {
        self.pwr += self.pwr_a * (zr * zr + zi * zi - self.pwr);
        if self.pwr <= 0.0 {
            return;
        }
        let g = 1.0 / self.pwr.sqrt();
        let (s, c) = self.theta.sin_cos();
        let i = (zr * c + zi * s) * g;
        let q = (zi * c - zr * s) * g;
        let e = (i * q).clamp(-1.0, 1.0);
        self.freq += self.c_i * e;
        self.theta += self.freq + self.c_p * e;
        if self.theta > PI as f32 {
            self.theta -= 2.0 * PI as f32;
        } else if self.theta < -PI as f32 {
            self.theta += 2.0 * PI as f32;
        }
        self.timing(i);
    }

    #[inline]
    fn timing(&mut self, x: f32) {
        self.hist = [self.hist[1], self.hist[2], self.hist[3], x];
        self.tau -= 1.0;
        while self.tau < -1.0 {
            // Strobe between hist[1] (mu = 0) and hist[2] (mu = 1).
            let m = ((self.tau + 2.0) as f32).clamp(0.0, 1.0);
            let p = self.hist;
            let v = -m * (m - 1.0) * (m - 2.0) / 6.0 * p[0]
                + (m + 1.0) * (m - 1.0) * (m - 2.0) / 2.0 * p[1]
                - (m + 1.0) * m * (m - 2.0) / 2.0 * p[2]
                + (m + 1.0) * m * (m - 1.0) / 6.0 * p[3];
            if self.mid_next {
                self.y_mid = v;
                self.mid_next = false;
                self.tau += 0.5 * self.period;
            } else {
                // Gardner: positive when the strobes are late.
                let e = ((v - self.y_prev) * self.y_mid).clamp(-2.0, 2.0) as f64;
                self.period = (self.period - self.t_i * e)
                    .clamp(self.period0 * (1.0 - MAX_PERIOD_DEV), self.period0 * (1.0 + MAX_PERIOD_DEV));
                self.tau += 0.5 * self.period - self.t_p * e;
                self.mid_next = true;
                self.y_prev = v;
                self.half_symbol(v);
            }
        }
    }

    fn half_symbol(&mut self, y: f32) {
        let diff = self.hs_prev - y;
        self.hs_prev = y;
        self.hs_parity ^= 1;
        let p = self.hs_parity;
        self.clock[p] += (diff.abs() - self.clock[p]) / CLOCK_AVG_BITS;
        let best = usize::from(self.clock[1] > self.clock[0]);
        if p == best {
            let s = diff > 0.0;
            let bit = s != self.prev_sym;
            self.prev_sym = s;
            self.bit(bit);
        }
    }

    fn bit(&mut self, b: bool) {
        self.reg = ((self.reg << 1) | u32::from(b)) & 0x3FF_FFFF;
        self.bits += 1;
        if self.bits.is_multiple_of(26) {
            self.total += 1;
        }
        if self.synced {
            self.bits_to_block -= 1;
            if self.bits_to_block == 0 {
                self.bits_to_block = 26;
                self.synced_block();
            }
        } else if self.bits >= 26 {
            self.search();
        }
    }

    fn search(&mut self) {
        let Some(off) = offset_of(self.reg) else { return };
        let pos = off.position();
        for &(at, p0) in &self.matches[..self.n_matches] {
            let dist = self.bits - at;
            if dist.is_multiple_of(26) && (1..=SYNC_MAX_BLOCKS).contains(&(dist / 26)) && (p0 as u64 + dist / 26) % 4 == pos as u64
            {
                self.synced = true;
                self.n_matches = 0;
                self.err_window = 0;
                self.bits_to_block = 26;
                self.valid = [false; 4];
                self.good += 1;
                self.store(pos, off);
                self.next_pos = (pos + 1) % 4;
                if pos == 3 {
                    self.group_done();
                }
                self.generation += 1;
                return;
            }
        }
        if self.n_matches == self.matches.len() {
            self.matches.rotate_left(1);
            self.n_matches -= 1;
        }
        self.matches[self.n_matches] = (self.bits, pos);
        self.n_matches += 1;
    }

    fn store(&mut self, pos: u8, off: Offset) {
        let i = pos as usize;
        self.group[i] = (self.reg >> 10) as u16;
        self.valid[i] = true;
        if pos == 2 {
            self.c_prime = off == Offset::Cp;
        }
    }

    fn synced_block(&mut self) {
        let pos = self.next_pos;
        let off = offset_of(self.reg).filter(|o| o.position() == pos);
        self.err_window = ((self.err_window << 1) | u64::from(off.is_none())) & ((1u64 << SYNC_WINDOW) - 1);
        if let Some(o) = off {
            self.good += 1;
            self.store(pos, o);
        }
        self.next_pos = (pos + 1) % 4;
        if pos == 3 {
            self.group_done();
        }
        if self.err_window.count_ones() > SYNC_LOSS_BAD {
            self.synced = false;
            self.n_matches = 0;
            self.valid = [false; 4];
            self.generation += 1;
        }
    }

    fn group_done(&mut self) {
        let (g, v) = (self.group, self.valid);
        self.valid = [false; 4];
        if v[0] {
            self.pi_seen(g[0]);
        }
        if v[2] && self.c_prime {
            self.pi_seen(g[2]);
        }
        let Some(pi) = self.pi else { return };
        if self.plus.tick(self.bits) {
            self.generation += 1;
        }
        if !v[1] || (v[0] && g[0] != pi) || (v[2] && self.c_prime && g[2] != pi) {
            // It may have been a piece of a list.
            self.af.lost();
            return;
        }
        let b = g[1];
        self.traffic.seen(b >> 10 & 1 == 1, &mut self.generation);
        self.pty.seen((b >> 5 & 31) as u8, &mut self.generation);
        let version_b = b >> 11 & 1 == 1;
        let c_ok = v[2] && self.c_prime == version_b;
        match b >> 12 {
            0 => {
                self.announcement.seen(b >> 4 & 1 == 1, &mut self.generation);
                if b & 3 == 3 {
                    self.stereo.seen(b >> 2 & 1 == 1, &mut self.generation);
                }
                if !version_b {
                    if !c_ok {
                        self.af.lost();
                    } else if self.af.pair(g[2]) {
                        self.generation += 1;
                    }
                }
                if v[3] {
                    let seg = (b & 3) as usize;
                    Self::piece(&mut self.ps_rx[seg], &mut self.ps[seg], g[3], &mut self.generation);
                }
            }
            2 => {
                let flag = (b >> 4 & 1 == 1, version_b);
                if self.rt_flag != Some(flag) {
                    if self.rt_flag.is_some() {
                        self.rt_rx = [None; 32];
                        self.rt = [None; 32];
                        self.generation += 1;
                        self.plus.text_restarts(self.bits);
                    }
                    self.rt_flag = Some(flag);
                }
                let a = (b & 0xF) as usize;
                if version_b {
                    if v[3] {
                        self.text_piece(a, g[3]);
                    }
                } else {
                    if c_ok {
                        self.text_piece(2 * a, g[2]);
                    }
                    if v[3] {
                        self.text_piece(2 * a + 1, g[3]);
                    }
                }
                if self.plus.cut(&self.rt) {
                    self.generation += 1;
                }
            }
            1 if c_ok && !version_b && g[2] >> 12 & 7 == 0 => self.ecc.seen(g[2] as u8, &mut self.generation),
            3 if v[3] && !version_b && g[3] == rtplus::AID => self.plus.announced((b & 31) as u8),
            // Only from four exact blocks: it is believed at once.
            4 if v[0] && c_ok && v[3] && !version_b => {
                if let Some(t) = tables::clock_time(b, g[2], g[3]) {
                    self.clock_seen(t);
                }
            }
            10 if !version_b => {
                let flag = b >> 4 & 1 == 1;
                if self.ptyn_flag.is_some_and(|f| f != flag) {
                    self.ptyn = [Twice::NEW; 4];
                    self.generation += 1;
                }
                self.ptyn_flag = Some(flag);
                let a = 2 * (b & 1) as usize;
                for (i, ok) in [(2, c_ok), (3, v[3])] {
                    if ok {
                        self.ptyn[a + i - 2].seen(g[i].to_be_bytes(), &mut self.generation);
                    }
                }
            }
            t => {
                if !version_b && c_ok && v[3] && self.plus.group() == Some(t as u8) && self.plus.tags(b, g[2], g[3], &self.rt, self.bits) {
                    self.generation += 1;
                }
            }
        }
    }

    fn text_piece(&mut self, i: usize, word: u16) {
        let p = Some(word.to_be_bytes());
        let changed = self.rt_rx[i].is_some() && self.rt_rx[i] != p;
        Self::piece(&mut self.rt_rx[i], &mut self.rt[i], word, &mut self.generation);
        self.plus.piece(i, changed, self.rt[i] == p, self.bits);
    }

    /// A clock group. Sent as the minute begins; the stations that repeat it
    /// through the minute must not hold the clock back.
    fn clock_seen(&mut self, (min, off): (i64, i8)) {
        if let Some((m0, o0, at)) = self.clock_at {
            let age = (self.samples - at) as f64 / self.rate;
            let now = m0 + (age / 60.0).floor() as i64;
            if off == o0 && (min == now || (min == now - 1 && age % 60.0 < 5.0)) {
                return;
            }
        }
        self.clock_at = Some((min, off, self.samples));
    }

    /// Two characters: shown once received twice identically in a row.
    fn piece(rx: &mut Option<[u8; 2]>, shown: &mut Option<[u8; 2]>, word: u16, gen: &mut u64) {
        let p = word.to_be_bytes();
        if *rx == Some(p) && *shown != Some(p) {
            *shown = Some(p);
            *gen += 1;
        }
        *rx = Some(p);
    }

    fn pi_seen(&mut self, v: u16) {
        if self.pi_cand == Some(v) && self.pi != Some(v) {
            if self.pi.is_some() {
                self.clear_text();
            }
            self.pi = Some(v);
            self.generation += 1;
        }
        self.pi_cand = Some(v);
    }

    /// Programme Identification code, once received twice identically.
    pub fn pi(&self) -> Option<u16> {
        self.pi
    }

    /// Station name (8 characters, as sent, spaces included) once all four
    /// segments are confirmed.
    pub fn ps(&self) -> Option<String> {
        let mut s = String::with_capacity(16);
        for seg in &self.ps {
            let p = (*seg)?;
            s.push(rds_char(p[0]));
            s.push(rds_char(p[1]));
        }
        Some(s)
    }

    /// RadioText received so far (pieces not yet confirmed are spaces; stops
    /// at the end-of-text code; trailing spaces removed).
    pub fn radiotext(&self) -> String {
        let mut s = String::new();
        'outer: for p in &self.rt {
            match p {
                Some(c) => {
                    for &ch in c {
                        if ch == 0x0D {
                            break 'outer;
                        }
                        s.push(rds_char(ch));
                    }
                }
                None => s.push_str("  "),
            }
        }
        s.truncate(s.trim_end().len());
        s
    }

    /// Clock of the station, going on with the received signal.
    pub fn clock(&self) -> Option<tables::StationClock> {
        self.clock_at.map(|(utc_min, offset_half_h, at)| tables::StationClock { utc_min, offset_half_h, age_s: (self.samples - at) as f64 / self.rate })
    }

    /// The clock is no longer to be carried on (a recording that wraps).
    pub fn forget_clock(&mut self) {
        self.clock_at = None;
    }

    /// Programme type name (group 10A), once whole.
    fn type_name(&self) -> String {
        let mut s = String::new();
        for p in &self.ptyn {
            let Some(p) = p.sure else { return String::new() };
            s.extend(p.map(rds_char));
        }
        s.trim().to_string()
    }

    pub fn synced(&self) -> bool {
        self.synced
    }

    /// Blocks with an exact syndrome in the expected position.
    pub fn good_blocks(&self) -> u64 {
        self.good
    }

    /// Block periods (26 bits) received since the last reset.
    pub fn total_blocks(&self) -> u64 {
        self.total
    }

    /// Changes whenever something shown or the sync state change; the clock
    /// and the block counts do not count: they always go on.
    pub fn generation(&self) -> u64 {
        self.generation
    }

    /// A decoder replacing another one: its generations follow on, so a
    /// reader of `generation()` sees the change.
    pub(crate) fn follow(&mut self, prev: &RdsDecoder) {
        self.generation += prev.generation;
    }

    /// Everything shown, as one value (allocates: not for the sample path).
    pub fn state(&self) -> RdsState {
        RdsState {
            generation: self.generation,
            synced: self.synced,
            pi: self.pi,
            ps: self.ps(),
            text: self.radiotext(),
            pty: self.pty.sure.unwrap_or(0),
            type_name: self.type_name(),
            traffic: self.traffic.sure,
            announcement: self.traffic.sure == Some(true) && self.announcement.sure == Some(true),
            stereo: self.stereo.sure,
            other_khz: self.af.list(),
            country: self.pi.and_then(|pi| tables::country(self.ecc.sure?, pi)),
            on_air: self.plus.now().clone(),
            clock: self.clock(),
            clock_ahead_min: None,
            good_blocks: self.good,
            total_blocks: self.total,
        }
    }
}

/// A copy of the decoder's public state (for the display).
#[derive(Clone, Debug, Default, PartialEq)]
pub struct RdsState {
    /// The decoder's [`RdsDecoder::generation`] when it was copied.
    pub generation: u64,
    pub synced: bool,
    pub pi: Option<u16>,
    pub ps: Option<String>,
    pub text: String,
    /// Programme type, 0 = none (see [`tables::pty_name`]).
    pub pty: u8,
    /// The station's own name for the type (group 10A), empty = none.
    pub type_name: String,
    /// The station gives traffic announcements.
    pub traffic: Option<bool>,
    /// One is on now.
    pub announcement: bool,
    pub stereo: Option<bool>,
    /// The same programme on other frequencies, kHz, sorted.
    pub other_khz: Vec<u32>,
    pub country: Option<&'static str>,
    /// Title and artist on air and the other tagged texts.
    pub on_air: OnAir,
    pub clock: Option<tables::StationClock>,
    /// Whole minutes the station's clock is ahead of the computer's (or the
    /// recording's); filled in by who knows that clock.
    pub clock_ahead_min: Option<i32>,
    pub good_blocks: u64,
    pub total_blocks: u64,
}

/// Basic RDS character table (G0) to Unicode; unknown codes become a space.
pub fn rds_char(c: u8) -> char {
    const HIGH: [char; 128] = [
        'á', 'à', 'é', 'è', 'í', 'ì', 'ó', 'ò', 'ú', 'ù', 'Ñ', 'Ç', 'Ş', 'ß', '¡', 'Ĳ', //
        'â', 'ä', 'ê', 'ë', 'î', 'ï', 'ô', 'ö', 'û', 'ü', 'ñ', 'ç', 'ş', 'ğ', 'ı', 'ĳ', //
        'ª', 'α', '©', '‰', 'Ğ', 'ě', 'ň', 'ő', 'π', '€', '£', '$', '←', '↑', '→', '↓', //
        'º', '¹', '²', '³', '±', 'İ', 'ń', 'ű', 'µ', '¿', '÷', '°', '¼', '½', '¾', '§', //
        'Á', 'À', 'É', 'È', 'Í', 'Ì', 'Ó', 'Ò', 'Ú', 'Ù', 'Ř', 'Č', 'Š', 'Ž', 'Đ', 'Ŀ', //
        'Â', 'Ä', 'Ê', 'Ë', 'Î', 'Ï', 'Ô', 'Ö', 'Û', 'Ü', 'ř', 'č', 'š', 'ž', 'đ', 'ŀ', //
        'Ã', 'Å', 'Æ', 'Œ', 'ŷ', 'Ý', 'Õ', 'Ø', 'Þ', 'Ŋ', 'Ŕ', 'Ć', 'Ś', 'Ź', 'Ŧ', 'ð', //
        'ã', 'å', 'æ', 'œ', 'ŵ', 'ý', 'õ', 'ø', 'þ', 'ŋ', 'ŕ', 'ć', 'ś', 'ź', 'ŧ', ' ', //
    ];
    match c {
        0x24 => '¤',
        0x5E => '―',
        0x60 => '║',
        0x7E => '¯',
        0x20..=0x7D => c as char,
        0x80..=0xFF => HIGH[(c - 0x80) as usize],
        _ => ' ',
    }
}

// ---- Transmitter side (simulator and tests). Check words are computed
// from the generator polynomial and the offset words of the standard,
// independently of the decoder's parity-check matrix and syndromes. ----

/// g(x) = x^10 + x^8 + x^7 + x^5 + x^4 + x^3 + 1
const GEN: u32 = 0b101_1011_1001;
const OFF_A: u16 = 0x0FC;
const OFF_B: u16 = 0x198;
const OFF_C: u16 = 0x168;
#[cfg(test)]
const OFF_CP: u16 = 0x350;
const OFF_D: u16 = 0x1B4;

/// A 26-bit block: data and check word (+ offset word).
fn encode_block(data: u16, offset: u16) -> u32 {
    let mut r = (data as u32) << 10;
    for bit in (10..26).rev() {
        if r & (1 << bit) != 0 {
            r ^= GEN << (bit - 10);
        }
    }
    ((data as u32) << 10) | ((r & 0x3FF) ^ offset as u32)
}

/// An RDS station: groups 0A (PS) and 2A (RadioText) alternating, repeated
/// forever, as biphase half-symbols (+-1, 2375 per second) after
/// differential encoding. Text outside printable ASCII is sent as spaces.
#[derive(Clone)]
pub struct RdsEncoder {
    blocks: Vec<u32>,
    block: usize,
    bit: u32,
    level: bool,
    second: Option<f32>,
}

impl RdsEncoder {
    pub fn new(pi: u16, ps: &str, rt: &str, first_group: usize) -> Self {
        let ascii = |c: char| if (' '..='}').contains(&c) { c as u8 } else { b' ' };
        let mut ps: Vec<u8> = ps.chars().map(ascii).take(8).collect();
        ps.resize(8, b' ');
        let mut rt: Vec<u8> = rt.chars().map(ascii).take(63).collect();
        rt.push(0x0D);
        while !rt.len().is_multiple_of(4) {
            rt.push(b' ');
        }
        let n_rt = rt.len() / 4;
        // Music (M/S = 1), no programme type, no traffic flags.
        let mut blocks = Vec::with_capacity(8 * n_rt * 4);
        for g in 0..8 * n_rt {
            let group = if g.is_multiple_of(2) {
                let c = (g / 2) % 4;
                [
                    encode_block(pi, OFF_A),
                    encode_block((1 << 3) | c as u16, OFF_B),
                    // AF: "no AF exists" + filler.
                    encode_block(0xE0CD, OFF_C),
                    encode_block(u16::from_be_bytes([ps[2 * c], ps[2 * c + 1]]), OFF_D),
                ]
            } else {
                let a = (g / 2) % n_rt;
                [
                    encode_block(pi, OFF_A),
                    encode_block((2 << 12) | a as u16, OFF_B),
                    encode_block(u16::from_be_bytes([rt[4 * a], rt[4 * a + 1]]), OFF_C),
                    encode_block(u16::from_be_bytes([rt[4 * a + 2], rt[4 * a + 3]]), OFF_D),
                ]
            };
            blocks.extend_from_slice(&group);
        }
        let block = (4 * first_group) % blocks.len();
        RdsEncoder { blocks, block, bit: 0, level: false, second: None }
    }

    /// Groups in one full cycle of the station's data.
    pub fn cycle_groups(&self) -> usize {
        self.blocks.len() / 4
    }

    /// Next biphase half-symbol, +-1.
    pub fn next_half(&mut self) -> f32 {
        if let Some(s) = self.second.take() {
            return s;
        }
        let b = self.blocks[self.block] >> (25 - self.bit) & 1 == 1;
        self.bit += 1;
        if self.bit == 26 {
            self.bit = 0;
            self.block = (self.block + 1) % self.blocks.len();
        }
        self.level ^= b;
        let s = if self.level { 1.0 } else { -1.0 };
        self.second = Some(-s);
        s
    }
}

/// Points per half-symbol of [`RdsShaper`]'s envelope (38 kHz).
pub const SHAPER_PER_HALF: usize = 16;
/// Half-symbols each side in the shaping filter.
const SHAPER_SPAN: usize = 6;

/// Baseband RDS envelope of an [`RdsEncoder`]: half-symbols shaped by the
/// root raised cosine of the standard, `SHAPER_PER_HALF` points per
/// half-symbol, peak scaled to 1 (measured over one cycle of the data).
pub struct RdsShaper {
    enc: RdsEncoder,
    table: Vec<f32>,
    halfs: [f32; 2 * SHAPER_SPAN],
    k: usize,
    scale: f32,
}

impl RdsShaper {
    pub fn new(enc: RdsEncoder) -> Self {
        let n = 2 * SHAPER_SPAN * SHAPER_PER_HALF;
        let table = (0..n)
            .map(|i| rrc1(i as f64 / SHAPER_PER_HALF as f64 - SHAPER_SPAN as f64) as f32)
            .collect();
        let mut s = RdsShaper { enc, table, halfs: [0.0; 2 * SHAPER_SPAN], k: 0, scale: 1.0 };
        let mut probe = RdsShaper { enc: s.enc.clone(), table: s.table.clone(), halfs: s.halfs, k: 0, scale: 1.0 };
        let points = (probe.enc.cycle_groups() * 104 * 2 + 2 * SHAPER_SPAN) * SHAPER_PER_HALF;
        let peak = (0..points).map(|_| probe.next_point().abs()).fold(0f32, f32::max);
        s.scale = 1.0 / peak.max(1e-6);
        s
    }

    /// Next envelope point.
    pub fn next_point(&mut self) -> f32 {
        if self.k == 0 {
            self.halfs.rotate_left(1);
            self.halfs[2 * SHAPER_SPAN - 1] = self.enc.next_half();
        }
        // Half-symbol j (oldest first) is centred at j - SPAN + 1 half
        // periods; the point is at k / SHAPER_PER_HALF.
        let mut v = 0.0;
        for (j, h) in self.halfs.iter().enumerate() {
            let idx = (2 * SHAPER_SPAN - 1 - j) * SHAPER_PER_HALF + self.k;
            if let Some(t) = self.table.get(idx) {
                v += h * t;
            }
        }
        self.k = (self.k + 1) % SHAPER_PER_HALF;
        v * self.scale
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn block(data: u16, offset: u16) -> u32 {
        encode_block(data, offset)
    }

    const PI_CODE: u16 = 0x5E7E;
    const PS: &str = "ETERE FM";
    const RT: &str = "Simulator RDS test text.";

    struct Rng(u64);
    impl Rng {
        fn next(&mut self) -> f64 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            (self.0 >> 11) as f64 / (1u64 << 53) as f64
        }
        fn gauss(&mut self) -> f64 {
            let u = self.next().max(1e-300);
            let v = self.next();
            (-2.0 * u.ln()).sqrt() * (2.0 * PI * v).cos()
        }
    }

    /// A rotating phasor, f64, renormalized now and then.
    struct Tone {
        re: f64,
        im: f64,
        cr: f64,
        ci: f64,
        amp: f64,
    }
    impl Tone {
        fn new(freq: f64, fs: f64, phase: f64, amp: f64) -> Self {
            let w = 2.0 * PI * freq / fs;
            Tone { re: phase.cos(), im: phase.sin(), cr: w.cos(), ci: w.sin(), amp }
        }
        fn next(&mut self) -> f64 {
            let v = self.re * self.amp;
            let r = self.re * self.cr - self.im * self.ci;
            self.im = self.re * self.ci + self.im * self.cr;
            self.re = r;
            v
        }
        fn renorm(&mut self) {
            let m = (self.re * self.re + self.im * self.im).sqrt();
            self.re /= m;
            self.im /= m;
        }
    }

    /// RDS injection: peak deviation, fraction of 75 kHz (3 kHz).
    const RDS_PEAK: f64 = 0.04;

    struct Mpx {
        fs: f64,
        n: u64,
        rng: Rng,
        mono: Vec<Tone>,
        diff: Vec<Tone>,
        pilot: Tone,
        sub38: Tone,
        sub57: Tone,
        /// Biphase half-symbol amplitudes (+-1) and their timing.
        halfs: Vec<f32>,
        t0: f64,
        th: f64,
        rds_amp: f64,
        sigma: f64,
        with_audio: bool,
        /// Total multiplex power (deviation units, full deviation = 1).
        power: f64,
    }

    impl Mpx {
        /// `snr_db`: multiplex power over white noise power in 0..fs/2.
        #[allow(clippy::too_many_arguments)]
        fn new(seed: u64, fs: f64, seconds: f64, rds: bool, audio: bool, ppm: f64, phase57: f64, snr_db: Option<f64>) -> Self {
            let mut rng = Rng(seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1);
            for _ in 0..10 {
                rng.next();
            }
            let k = 1.0 + ppm * 1e-6;
            let tones = |total: f64, rng: &mut Rng| {
                let a: Vec<f64> = (0..8).map(|_| 0.2 + rng.next()).collect();
                let s: f64 = a.iter().sum();
                a.iter()
                    .map(|&v| Tone::new(30.0 + rng.next() * 14_970.0, fs, rng.next() * 2.0 * PI, total * v / s))
                    .collect::<Vec<_>>()
            };
            let mono = tones(0.45, &mut rng);
            let diff = tones(0.45, &mut rng);
            let p_pilot = 0.09;
            let pilot = Tone::new(19_000.0 * k, fs, 0.0, p_pilot);
            let sub38 = Tone::new(38_000.0 * k, fs, 0.0, 1.0);
            let sub57 = Tone::new(57_000.0 * k, fs, phase57, 1.0);
            let th = 1.0 / (2375.0 * k);
            let t0 = -rng.next() * 104.0 * 2.0 * th;
            let n_half = ((seconds - t0) / th) as usize + 32;
            let first_group = (rng.next() * 50.0) as usize;
            let mut enc = RdsEncoder::new(PI_CODE, PS, RT, first_group);
            let halfs: Vec<f32> = (0..n_half + 4).map(|_| enc.next_half()).collect();
            let mut m = Mpx {
                fs,
                n: 0,
                rng,
                mono,
                diff,
                pilot,
                sub38,
                sub57,
                halfs,
                t0,
                th,
                rds_amp: 1.0,
                sigma: 0.0,
                with_audio: audio,
                power: 0.0,
            };
            // Peak and power of the RDS envelope (on a fine grid).
            let (mut peak, mut ms) = (0f64, 0f64);
            let n_grid = 4000;
            for i in 0..n_grid {
                let v = m.env(m.t0 + 20.0 * th + i as f64 * th / 8.0);
                peak = peak.max(v.abs());
                ms += v * v;
            }
            m.rds_amp = if rds { RDS_PEAK / peak } else { 0.0 };
            let p_rds = m.rds_amp * m.rds_amp * ms / n_grid as f64 / 2.0;
            let p_audio = if audio {
                m.mono.iter().map(|t| t.amp * t.amp / 2.0).sum::<f64>()
                    + m.diff.iter().map(|t| t.amp * t.amp / 4.0).sum::<f64>()
                    + p_pilot * p_pilot / 2.0
            } else {
                0.0
            };
            m.power = p_audio + p_rds;
            m.sigma = match snr_db {
                Some(snr) => (m.power / 10f64.powf(snr / 10.0)).sqrt(),
                None => 0.0,
            };
            m
        }

        /// RDS envelope at transmitter time `t` (seconds).
        fn env(&self, t: f64) -> f64 {
            let x = (t - self.t0) / self.th;
            let j0 = x.floor() as i64;
            let mut s = 0.0;
            for j in j0 - 5..=j0 + 6 {
                if j >= 0 && (j as usize) < self.halfs.len() {
                    let u = x - j as f64;
                    let d = 1.0 - 16.0 * u * u;
                    let p = if d.abs() < 1e-9 { 1.0 } else { 4.0 * (2.0 * PI * u).cos() / (PI * d) };
                    s += self.halfs[j as usize] as f64 * p;
                }
            }
            s
        }

        /// Next block of discriminator output (radians per sample).
        fn fill(&mut self, out: &mut [f32], ppm: f64) {
            let scale = 2.0 * PI * 75_000.0 / self.fs;
            let k = 1.0 + ppm * 1e-6;
            for o in out.iter_mut() {
                let mut v = 0.0;
                if self.with_audio {
                    let mono: f64 = self.mono.iter_mut().map(|t| t.next()).sum();
                    let diff: f64 = self.diff.iter_mut().map(|t| t.next()).sum();
                    v += mono + diff * self.sub38.next() + self.pilot.next();
                }
                let c57 = self.sub57.next();
                if self.rds_amp > 0.0 {
                    let t = self.n as f64 / self.fs * k;
                    v += self.rds_amp * self.env(t) * c57;
                }
                if self.sigma > 0.0 {
                    v += self.sigma * self.rng.gauss();
                }
                *o = (v * scale) as f32;
                self.n += 1;
                if self.n.is_multiple_of(4096) {
                    for t in self.mono.iter_mut().chain(self.diff.iter_mut()) {
                        t.renorm();
                    }
                    self.pilot.renorm();
                    self.sub38.renorm();
                    self.sub57.renorm();
                }
            }
        }
    }

    const FS: f64 = 250_000.0;

    /// Runs a case; returns the time (s) at which PI, PS and RadioText were
    /// all exactly right, or None. Panics on any wrong PS or PI shown.
    fn decode_time(seed: u64, snr_db: f64, ppm: f64, phase: f64, seconds: f64) -> Option<f64> {
        decode_time_at(FS, seed, snr_db, ppm, phase, seconds)
    }

    fn decode_time_at(fs: f64, seed: u64, snr_db: f64, ppm: f64, phase: f64, seconds: f64) -> Option<f64> {
        let mut mpx = Mpx::new(seed, fs, seconds, true, true, ppm, phase, Some(snr_db));
        let mut dec = RdsDecoder::new(fs).unwrap();
        let mut buf = vec![0f32; 2500];
        let steps = (seconds * fs / buf.len() as f64) as usize;
        for step in 0..steps {
            mpx.fill(&mut buf, ppm);
            dec.process(&buf);
            if let Some(pi) = dec.pi() {
                assert_eq!(pi, PI_CODE, "wrong PI, seed {seed} snr {snr_db}");
            }
            if let Some(ps) = dec.ps() {
                assert_eq!(ps, PS, "wrong PS, seed {seed} snr {snr_db}");
            }
            let rt = dec.radiotext();
            assert!(
                rt.chars().count() <= RT.chars().count() && rt.chars().zip(RT.chars()).all(|(a, b)| a == b || a == ' '),
                "wrong RT {rt:?}"
            );
            if dec.pi().is_some() && dec.ps().is_some() && rt == RT {
                return Some((step + 1) as f64 * buf.len() as f64 / fs);
            }
        }
        None
    }

    #[test]
    fn syndromes_of_encoded_blocks() {
        let mut rng = Rng(12345);
        for _ in 0..200 {
            let d = (rng.next() * 65536.0) as u16;
            assert_eq!(offset_of(block(d, OFF_A)), Some(Offset::A));
            assert_eq!(offset_of(block(d, OFF_B)), Some(Offset::B));
            assert_eq!(offset_of(block(d, OFF_C)), Some(Offset::C));
            assert_eq!(offset_of(block(d, OFF_CP)), Some(Offset::Cp));
            assert_eq!(offset_of(block(d, OFF_D)), Some(Offset::D));
            // Any single bit error is never taken as a valid block of the same kind.
            for e in 0..26 {
                assert_ne!(offset_of(block(d, OFF_A) ^ (1 << e)), Some(Offset::A));
            }
        }
    }

    #[test]
    fn character_table() {
        assert_eq!(rds_char(b'A'), 'A');
        assert_eq!(rds_char(b' '), ' ');
        assert_eq!(rds_char(0x82), 'é');
        assert_eq!(rds_char(0x81), 'à');
        assert_eq!(rds_char(0x85), 'ì');
        assert_eq!(rds_char(0x87), 'ò');
        assert_eq!(rds_char(0x89), 'ù');
        assert_eq!(rds_char(0xA9), '€');
        assert_eq!(rds_char(0x05), ' ');
        assert_eq!(rds_char(0x7F), ' ');
        assert_eq!(rds_char(0xFF), ' ');
    }

    #[test]
    fn rejects_low_rate() {
        assert!(RdsDecoder::new(120_000.0).is_none());
        assert!(RdsDecoder::new(128_000.0).is_some());
    }

    /// Lowest multiplex SNR (dB, 1 dB grid) at which every one of 20 seeds
    /// decodes PI, PS and RadioText within 4 s (see `snr_limit_sweep`).
    const SNR_LIMIT_DB: f64 = 6.0;

    #[test]
    fn decodes_within_4s_down_to_the_limit() {
        for snr in [40.0, 30.0, 20.0, SNR_LIMIT_DB + 5.0, SNR_LIMIT_DB] {
            for seed in 1..=6 {
                let t = decode_time(seed, snr, 0.0, seed as f64 * 1.1, 4.0);
                assert!(t.is_some(), "no decode at {snr} dB, seed {seed}");
            }
        }
    }

    /// 12.5 MS/s, the usual sample rate: the WFM channel runs at 260.4 kHz.
    #[test]
    fn decodes_at_the_12_5_msps_channel_rate() {
        let fs = 12_500_000.0 / 48.0;
        for snr in [30.0, SNR_LIMIT_DB] {
            for seed in 1..=6 {
                let t = decode_time_at(fs, seed, snr, 0.0, seed as f64 * 0.9, 4.0);
                assert!(t.is_some(), "no decode at {fs} Hz, {snr} dB, seed {seed}");
            }
        }
    }

    /// The simulator's generator (RdsShaper, linear interpolation at the
    /// channel rate) decodes exactly.
    #[test]
    fn shaper_signal_decodes() {
        let fs = FS;
        let mut sh = RdsShaper::new(RdsEncoder::new(PI_CODE, PS, RT, 3));
        let step = HALF_RATE * SHAPER_PER_HALF as f64 / fs;
        let (mut a, mut b, mut pos) = (sh.next_point(), sh.next_point(), 0.0f64);
        let mut dec = RdsDecoder::new(fs).unwrap();
        let mut buf = vec![0f32; 2500];
        let w = 2.0 * PI * SUBCARRIER_HZ / fs;
        let mut n = 0u64;
        let mut done = false;
        for _ in 0..(4.0 * fs / 2500.0) as usize {
            for o in buf.iter_mut() {
                let env = a + (b - a) * pos as f32;
                *o = 0.04 * env * (w * n as f64).cos() as f32;
                n += 1;
                pos += step;
                while pos >= 1.0 {
                    pos -= 1.0;
                    a = b;
                    b = sh.next_point();
                }
            }
            dec.process(&buf);
            if dec.pi() == Some(PI_CODE) && dec.ps().as_deref() == Some(PS) && dec.radiotext() == RT {
                done = true;
                break;
            }
        }
        assert!(done, "PI {:?} PS {:?} RT {:?}", dec.pi(), dec.ps(), dec.radiotext());
    }

    #[test]
    fn decodes_with_clock_offset_and_any_carrier_phase() {
        for (i, ppm) in [-100.0, 100.0].into_iter().enumerate() {
            for q in 0..8 {
                let phase = q as f64 * PI / 4.0 + 0.3;
                let seed = 100 + 10 * i as u64 + q;
                let t = decode_time(seed, SNR_LIMIT_DB, ppm, phase, 4.0);
                assert!(t.is_some(), "no decode at {ppm} ppm phase {phase:.2}");
            }
        }
    }

    fn assert_nothing(mut mpx: Mpx, seconds: f64) -> u64 {
        let mut dec = RdsDecoder::new(FS).unwrap();
        let mut buf = vec![0f32; 25_000];
        let steps = (seconds * FS / buf.len() as f64) as usize;
        for _ in 0..steps {
            mpx.fill(&mut buf, 0.0);
            dec.process(&buf);
            assert!(dec.pi().is_none(), "PI {:04X} from no RDS", dec.pi().unwrap());
            assert!(dec.ps().is_none());
        }
        dec.good_blocks()
    }

    #[test]
    fn no_rds_no_name_300s() {
        // Full multiplex without the 57 kHz subcarrier, at the limit SNR.
        let good = assert_nothing(Mpx::new(7, FS, 0.0, false, true, 0.0, 0.0, Some(SNR_LIMIT_DB)), 300.0);
        eprintln!("multiplex without RDS: {good} blocks with an exact syndrome in 300 s");
    }

    #[test]
    fn pure_noise_no_name_300s() {
        let mut mpx = Mpx::new(8, FS, 0.0, false, false, 0.0, 0.0, None);
        mpx.sigma = 0.1;
        let good = assert_nothing(mpx, 300.0);
        eprintln!("pure noise: {good} blocks with an exact syndrome in 300 s");
    }

    /// Measurement (run with --ignored --nocapture): success rate and time
    /// to decode against the multiplex SNR.
    #[test]
    #[ignore]
    fn snr_limit_sweep() {
        for snr in (0..=30).rev().map(|v| v as f64) {
            let mut ok = 0;
            let mut t_sum = 0.0;
            let mut t_max: f64 = 0.0;
            for seed in 1000..1020 {
                if let Some(t) = decode_time(seed, snr, 0.0, seed as f64 * 0.7, 4.0) {
                    ok += 1;
                    t_sum += t;
                    t_max = t_max.max(t);
                }
            }
            let m = Mpx::new(1, FS, 1.0, true, true, 0.0, 0.0, Some(snr));
            let p_rds = m.power
                - m.mono.iter().map(|t| t.amp * t.amp / 2.0).sum::<f64>()
                - m.diff.iter().map(|t| t.amp * t.amp / 4.0).sum::<f64>()
                - 0.09 * 0.09 / 2.0;
            let band_snr = 10.0 * (p_rds / (m.sigma * m.sigma * 4_800.0 / (FS / 2.0))).log10();
            eprintln!(
                "mpx SNR {snr:4.1} dB (RDS band SNR {band_snr:5.1} dB): {ok}/20 decoded, mean {:.2} s, max {:.2} s",
                if ok > 0 { t_sum / ok as f64 } else { 0.0 },
                t_max
            );
            if ok == 0 {
                break;
            }
        }
    }

    /// Measurement: decoder time per second of multiplex (release build).
    #[test]
    #[ignore]
    fn cpu_cost() {
        let mut mpx = Mpx::new(3, FS, 10.0, true, true, 0.0, 0.0, Some(30.0));
        let mut sig = vec![0f32; (10.0 * FS) as usize];
        mpx.fill(&mut sig, 0.0);
        let mut dec = RdsDecoder::new(FS).unwrap();
        let t = std::time::Instant::now();
        for _ in 0..6 {
            for c in sig.chunks(8192) {
                dec.process(c);
            }
        }
        let el = t.elapsed().as_secs_f64();
        eprintln!(
            "60 s of multiplex at {} kHz in {:.3} s: {:.3} % of one core, PS {:?}",
            FS / 1e3,
            el,
            el / 60.0 * 100.0,
            dec.ps()
        );
    }
}
