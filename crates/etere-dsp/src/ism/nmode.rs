//! Wireless M-Bus mode N (169.400-169.475 MHz: Italian gas meters and the
//! concentrators that query them): a narrow receiver per channel, not the
//! burst detector (the bursts are narrow and often weak: the generic
//! analysis reads too few of them).
//!
//! Six channels 12.5 kHz apart (169.40625 ... 169.46875 MHz), 2-GFSK at
//! 2400 or 4800 bit/s (deviation about +-2.4 kHz), NRZ, most significant bit
//! first; preamble 0101..., then a 16-bit sync, F68D for frame format A and
//! F672 for format B, then the link layer of [`wmbus`]. The editions of the
//! standard give the channels different rates: both rates are searched on
//! every channel, in both polarities.
//!
//! Chain: from the full-rate i8 stream a [`Ddc`] makes the band (about
//! 100 kS/s around 169.4375 MHz); a frequency-translating decimating FIR
//! per channel (pass +-6.5 kHz, stop +-10 kHz, 50 dB) gives about 25 kS/s;
//! a frequency discriminator; its running sum. The sync search reads the
//! sum at fixed offsets (8 bits of preamble, 16 of sync, boxcar of one bit
//! each): the preamble's mean is the carrier offset (+-5 kHz accepted), the
//! first sync bit sets the polarity, the search stops at the first bit
//! that does not match (on noise, about two bits per test). Of the
//! positions a sync is seen at, the one with the largest eye is kept; the
//! frame is read on the fractional bit grid from there, threshold halfway
//! between the means of the ones and the zeros of the preamble and sync.
//! From the tuned digital channel (already narrow, centred on the VFO) only
//! the channel stage of the VFO's channel runs.
//!
//! The same frame read on two channels or at two rates (a strong signal
//! leaking into its neighbour) within 50 ms: only the stronger is kept.

use super::proto::{wmbus, Message};
use crate::fir::{kaiser_taps, lowpass, FirStage};
use crate::{Complex32, Ddc};
use std::collections::VecDeque;
use std::f64::consts::PI;

/// Channel centres (Hz), "a" to "f".
pub const CHANNELS_HZ: [f64; 6] = [169.40625e6, 169.41875e6, 169.43125e6, 169.44375e6, 169.45625e6, 169.46875e6];
pub const BAND_LO_HZ: f64 = 169.400e6;
pub const BAND_HI_HZ: f64 = 169.475e6;
const BAND_CENTRE_HZ: f64 = 169.4375e6;
/// Rate of the band (Hz): +-40 kHz alias-free at the DDC's 0.4 passband.
const BAND_RATE: f64 = 100e3;
/// Target rate of a channel (Hz).
const CHAN_RATE: f64 = 24e3;
/// Channel filter: passband and stopband edges (Hz), attenuation (dB).
const PASS_HZ: f64 = 6.5e3;
const STOP_HZ: f64 = 10e3;
const ATTEN_DB: f64 = 50.0;
/// The bit rates searched on every channel.
pub const BIT_RATES: [f64; 2] = [2400.0, 4800.0];
/// Largest carrier offset accepted (Hz): +-2.5 kHz of meter and receiver
/// error with a margin, well inside the 6.25 kHz half-spacing.
const MAX_OFFSET_HZ: f64 = 5e3;
/// Bits of the sync window: preamble, then the 16-bit sync.
const PRE_BITS: usize = 8;
const WIN_BITS: usize = 24;
/// Preamble bits that must alternate (of 8).
const PRE_MIN: usize = 7;
/// Frames of two channels / rates with the same bytes this close (s): one
/// is a copy.
const COPY_S: f64 = 0.05;
/// A decoded frame waits this long (s of stream) for a copy before it is given out.
const HOLD_S: f64 = 0.03;
/// Decoded frames remembered for the copies and for the labels (s).
const RECENT_S: f64 = 3.0;
/// Proven on the real recording of 2026-12-17 (check C of the work order).
pub const PROVEN: bool = true;

/// Inside the band of mode N.
pub fn in_band(hz: f64) -> bool {
    (BAND_LO_HZ..=BAND_HI_HZ).contains(&hz)
}

/// The channel (0 = "a") whose centre is nearest.
pub fn nearest_channel(hz: f64) -> usize {
    let mut best = 0;
    for (i, c) in CHANNELS_HZ.iter().enumerate() {
        if (c - hz).abs() < (CHANNELS_HZ[best] - hz).abs() {
            best = i;
        }
    }
    best
}

/// The channel's letter ("a".."f").
pub fn letter(ch: usize) -> char {
    (b'a' + ch as u8) as char
}

/// A full-rate stream of `rate` centred at `centre_hz` holds the whole band
/// (with the DDC's transition) inside its usable 94 %.
pub fn covers(centre_hz: f64, rate: f64) -> bool {
    rate >= 4.0 * BAND_RATE && (BAND_CENTRE_HZ - centre_hz).abs() + 0.5 * (BAND_HI_HZ - BAND_LO_HZ) + 25e3 <= 0.47 * rate
}

/// atan2 to about 1e-5 rad (the polynomial of Abramowitz and Stegun 4.4.49:
/// the discriminator's cost).
#[inline(always)]
fn fast_atan2(y: f32, x: f32) -> f32 {
    use std::f32::consts::{FRAC_PI_2, PI};
    let (ax, ay) = (x.abs(), y.abs());
    let (mn, mx) = if ax < ay { (ax, ay) } else { (ay, ax) };
    if mx == 0.0 {
        return 0.0;
    }
    let a = mn / mx;
    let s = a * a;
    let mut r = a * (0.999_866 + s * (-0.330_299_5 + s * (0.180_141 + s * (-0.085_133 + s * 0.020_835_1))));
    if ay > ax {
        r = FRAC_PI_2 - r;
    }
    if x < 0.0 {
        r = PI - r;
    }
    if y < 0.0 {
        -r
    } else {
        r
    }
}

/// A sync seen at sample `n` (end of the sync), with the best eye so far.
#[derive(Clone, Copy)]
struct Cand {
    n: u64,
    score: f64,
    inverted: bool,
    format_b: bool,
    /// Decision threshold = carrier offset (Hz).
    mid: f64,
    /// Deviation of the tones from `mid` (Hz).
    dev: f64,
}

/// A frame being read: from `n0` (end of the sync), `need` bits.
#[derive(Clone)]
struct Pend {
    n0: f64,
    inverted: bool,
    format_b: bool,
    mid: f64,
    dev: f64,
    need: usize,
}

#[derive(Clone)]
struct RateState {
    bit_rate: f64,
    spb: f64,
    /// Offset of the start of window bit k from the newest sample (k = 0..24; 24 = 0).
    off: [usize; WIN_BITS + 1],
    inv_w: [f64; WIN_BITS],
    cand: Option<Cand>,
    pend: Vec<Pend>,
}

impl RateState {
    fn new(bit_rate: f64, chan_rate: f64) -> RateState {
        let spb = chan_rate / bit_rate;
        let mut off = [0usize; WIN_BITS + 1];
        for (k, o) in off.iter_mut().enumerate() {
            *o = ((WIN_BITS - k) as f64 * spb).round() as usize;
        }
        let mut inv_w = [0.0; WIN_BITS];
        for k in 0..WIN_BITS {
            inv_w[k] = 1.0 / (off[k] - off[k + 1]) as f64;
        }
        RateState { bit_rate, spb, off, inv_w, cand: None, pend: Vec::new() }
    }
}

/// The sync pattern after the preamble: F6 then 8D (format A) or 72 (B).
const SYNC_HI: u8 = 0xF6;
const SYNC_A_LO: u8 = 0x8D;

/// A frame read with valid CRCs, before the copies are sorted out.
struct Read {
    msg: Message,
    bytes: Vec<u8>,
    /// Stream time it was read at (s).
    read_at: f64,
}

/// A decoded frame remembered (copies, labels).
#[derive(Clone)]
pub struct Span {
    pub start: f64,
    pub end: f64,
    pub freq_hz: f64,
    bytes: Vec<u8>,
}

#[derive(Clone)]
struct Chan {
    freq_hz: f64,
    fir: FirStage,
    rot: (f64, f64),
    step: (f64, f64),
    renorm: u32,
    rate: f64,
    tmp: Vec<f32>,
    prev: Complex32,
    /// Running sums of the discriminator (Hz) and of the power, from sample
    /// `base`; the samples themselves (the data bits are decided on them).
    cum: Vec<f64>,
    pcum: Vec<f64>,
    zs: Vec<Complex32>,
    base: u64,
    noise: f64,
    seg: (f64, u32),
    rates: [RateState; 2],
    /// Stream time of the channel's first sample (s).
    t0: f64,
}

impl Chan {
    fn new(in_rate: f64, centre_hz: f64, freq_hz: f64, t0: f64) -> Chan {
        let d = ((in_rate / CHAN_RATE).floor() as usize).max(1);
        let rate = in_rate / d as f64;
        let taps = kaiser_taps(ATTEN_DB, (STOP_HZ - PASS_HZ) / in_rate);
        let h = lowpass(0.5 * (PASS_HZ + STOP_HZ) / in_rate, taps, ATTEN_DB);
        let mut fir = FirStage::new(d, 2048);
        let w = 2.0 * PI * (freq_hz - centre_hz) / in_rate;
        fir.set_shifted_taps(&h, w);
        let p = -w * d as f64;
        Chan {
            freq_hz,
            fir,
            rot: (1.0, 0.0),
            step: (p.cos(), p.sin()),
            renorm: 0,
            rate,
            tmp: Vec::with_capacity(4096),
            prev: Complex32::new(0.0, 0.0),
            cum: vec![0.0],
            pcum: vec![0.0],
            zs: Vec::new(),
            base: 0,
            noise: 0.0,
            seg: (0.0, 0),
            rates: [RateState::new(BIT_RATES[0], rate), RateState::new(BIT_RATES[1], rate)],
            t0,
        }
    }

    /// Absolute index of the newest running-sum entry (= samples so far).
    fn now(&self) -> u64 {
        self.base + self.cum.len() as u64 - 1
    }

    /// Running sum of the power at a fractional sample position (absolute).
    fn p_at(&self, x: f64) -> f64 {
        let r = (x - self.base as f64).max(0.0);
        let i = (r.floor() as usize).min(self.pcum.len() - 2);
        let f = r - i as f64;
        self.pcum[i] + f * (self.pcum[i + 1] - self.pcum[i])
    }

    fn process(&mut self, x: &[Complex32], reads: &mut Vec<Read>) {
        self.tmp.clear();
        self.fir.process_complex(x, &mut self.tmp);
        let k = self.rate / (2.0 * PI);
        let (sr, si) = self.step;
        let (mut cr, mut ci) = self.rot;
        let tmp = std::mem::take(&mut self.tmp);
        for p in tmp.as_chunks::<2>().0 {
            let (r, i) = (p[0] as f64, p[1] as f64);
            let z = Complex32::new((r * cr - i * ci) as f32, (r * ci + i * cr) as f32);
            let nr = cr * sr - ci * si;
            ci = cr * si + ci * sr;
            cr = nr;
            self.renorm += 1;
            if self.renorm == 1024 {
                self.renorm = 0;
                let m = (cr * cr + ci * ci).sqrt();
                cr /= m;
                ci /= m;
            }
            let q = z * self.prev.conj();
            self.prev = z;
            let d = fast_atan2(q.im, q.re) as f64 * k;
            let pw = z.norm_sqr() as f64;
            let last = *self.cum.last().expect("never empty");
            self.cum.push(last + d);
            let lp = *self.pcum.last().expect("never empty");
            self.pcum.push(lp + pw);
            self.zs.push(z);
            self.noise_update(pw);
            let n = self.now();
            for ri in 0..2 {
                self.search(ri, n);
            }
        }
        self.tmp = tmp;
        self.rot = (cr, ci);
        for ri in 0..2 {
            self.read_frames(ri, reads);
        }
        self.compact();
    }

    /// Noise floor of the channel: the mean power of quiet 10 ms stretches.
    fn noise_update(&mut self, pw: f64) {
        self.seg.0 += pw;
        self.seg.1 += 1;
        if self.seg.1 as f64 >= 0.01 * self.rate {
            let p = self.seg.0 / self.seg.1 as f64;
            self.seg = (0.0, 0);
            if self.noise <= 0.0 || p < self.noise {
                self.noise = if self.noise <= 0.0 { p } else { 0.7 * self.noise + 0.3 * p };
            } else if p < 3.0 * self.noise {
                self.noise += 0.02 * (p - self.noise);
            }
        }
    }

    /// The sync test with the window ending at sample `n`.
    #[inline]
    fn search(&mut self, ri: usize, n: u64) {
        let rs = &self.rates[ri];
        // A candidate whose eye nothing beat for a bit is final.
        if let Some(c) = rs.cand {
            if (n - c.n) as f64 > rs.spb {
                let rs = &mut self.rates[ri];
                rs.pend.push(Pend { n0: c.n as f64, inverted: c.inverted, format_b: c.format_b, mid: c.mid, dev: c.dev, need: 8 });
                rs.cand = None;
            }
        }
        let rs = &self.rates[ri];
        let len = self.cum.len();
        if len <= rs.off[0] + 1 {
            return;
        }
        let top = len - 1;
        let cum = &self.cum;
        let c = |o: usize| cum[top - o];
        let dc = (c(rs.off[PRE_BITS]) - c(rs.off[0])) / (rs.off[0] - rs.off[PRE_BITS]) as f64;
        if dc.abs() > MAX_OFFSET_HZ {
            return;
        }
        let v = |k: usize| (c(rs.off[k + 1]) - c(rs.off[k])) * rs.inv_w[k] - dc;
        let v8 = v(PRE_BITS);
        let inverted = v8 < 0.0;
        let bit = |x: f64| (x > 0.0) != inverted;
        let mut score = v8.abs();
        for j in 1..8 {
            let x = v(PRE_BITS + j);
            if bit(x) != ((SYNC_HI >> (7 - j)) & 1 == 1) {
                return;
            }
            score += x.abs();
        }
        let x16 = v(PRE_BITS + 8);
        let format_b = !bit(x16);
        let lo = if format_b { !SYNC_A_LO } else { SYNC_A_LO };
        score += x16.abs();
        for j in 1..8 {
            let x = v(PRE_BITS + 8 + j);
            if bit(x) != ((lo >> (7 - j)) & 1 == 1) {
                return;
            }
            score += x.abs();
        }
        // Preamble: alternating, in either phase.
        let mut m = 0;
        for k in 0..PRE_BITS {
            if bit(v(k)) == (k % 2 == 1) {
                m += 1;
            }
        }
        if m < PRE_MIN && m > PRE_BITS - PRE_MIN {
            return;
        }
        // Threshold: halfway between the ones and the zeros of the window.
        let (mut s1, mut n1, mut s0, mut n0) = (0.0, 0, 0.0, 0);
        for k in 0..WIN_BITS {
            let x = v(k) + dc;
            let one = if k < PRE_BITS {
                (k % 2 == 1) == (m >= PRE_MIN)
            } else if k < PRE_BITS + 8 {
                (SYNC_HI >> (7 - (k - PRE_BITS))) & 1 == 1
            } else {
                (lo >> (7 - (k - PRE_BITS - 8))) & 1 == 1
            };
            if one != inverted {
                s1 += x;
                n1 += 1;
            } else {
                s0 += x;
                n0 += 1;
            }
        }
        let mid = 0.5 * (s1 / n1 as f64 + s0 / n0 as f64);
        // Deviation: the middle of the sync's first run of four ones.
        let dev = (0.5 * (v(PRE_BITS + 1) + v(PRE_BITS + 2)) + dc - mid).abs().clamp(1e3, 4e3);
        let cand = Cand { n, score, inverted, format_b, mid, dev };
        let rs = &mut self.rates[ri];
        match rs.cand {
            Some(c) if c.score >= score => {}
            _ => rs.cand = Some(cand),
        }
    }

    /// Bit `j` after the sync of `p` (true = 1): the energies of the two
    /// tones over the bit (noncoherent, better than the discriminator near
    /// the noise).
    fn bit(&self, p: &Pend, spb: f64, j: usize) -> bool {
        let a = p.n0 + j as f64 * spb;
        let i0 = (a.round() as u64).max(self.base) - self.base;
        let i1 = (((a + spb).round() as u64).max(self.base) - self.base).min(self.zs.len() as u64);
        let k = -2.0 * PI / self.rate;
        let (s1, c1) = (k * (p.mid + p.dev)).sin_cos();
        let (s0, c0) = (k * (p.mid - p.dev)).sin_cos();
        let (st1, st0) = (Complex32::new(c1 as f32, s1 as f32), Complex32::new(c0 as f32, s0 as f32));
        let (mut r1, mut r0) = (Complex32::new(1.0, 0.0), Complex32::new(1.0, 0.0));
        let (mut a1, mut a0) = (Complex32::new(0.0, 0.0), Complex32::new(0.0, 0.0));
        for z in &self.zs[i0 as usize..i1 as usize] {
            a1 += z * r1;
            a0 += z * r0;
            r1 *= st1;
            r0 *= st0;
        }
        (a1.norm_sqr() > a0.norm_sqr()) != p.inverted
    }

    fn bytes(&self, p: &Pend, spb: f64, n: usize) -> Vec<u8> {
        (0..n).map(|b| (0..8).fold(0u8, |acc, k| (acc << 1) | self.bit(p, spb, 8 * b + k) as u8)).collect()
    }

    /// Reads the frames whose bits have all arrived.
    fn read_frames(&mut self, ri: usize, reads: &mut Vec<Read>) {
        let now = self.now() as f64;
        let spb = self.rates[ri].spb;
        let mut pend = std::mem::take(&mut self.rates[ri].pend);
        pend.retain_mut(|p| {
            loop {
                if p.n0 + p.need as f64 * spb + 1.0 > now {
                    return true;
                }
                if p.need == 8 {
                    let l = self.bytes(p, spb, 1)[0];
                    if l < 10 {
                        return false;
                    }
                    p.need = 8 * wmbus::frame_len(l, p.format_b);
                    continue;
                }
                let bytes = self.bytes(p, spb, p.need / 8);
                if let Some(link) = wmbus::parse(&bytes, p.format_b) {
                    reads.push(self.make(p, spb, ri, &link, bytes));
                }
                return false;
            }
        });
        self.rates[ri].pend = pend;
    }

    fn make(&self, p: &Pend, spb: f64, ri: usize, link: &wmbus::Link, bytes: Vec<u8>) -> Read {
        let start = p.n0 - 16.0 * spb;
        let end = p.n0 + p.need as f64 * spb;
        let pw = (self.p_at(end) - self.p_at(start)) / (end - start).max(1.0);
        let level_db = if self.noise > 0.0 { (10.0 * (pw / self.noise - 1.0).max(1e-3).log10()) as f32 } else { 0.0 };
        let mut fields = link.fields();
        fields.push(("speed", format!("{:.0} bit/s", self.rates[ri].bit_rate)));
        let msg = Message {
            time: self.t0 + start / self.rate,
            freq_hz: self.freq_hz + p.mid,
            protocol: wmbus::NAME_N,
            synthetic_only: !PROVEN,
            id: link.short_id(),
            fields,
            validation: link.validation(),
            level_db,
            raw: Vec::new(),
        };
        Read { msg, bytes, read_at: self.t0 + self.now() as f64 / self.rate }
    }

    /// Drops the running sums nothing will read again.
    fn compact(&mut self) {
        if self.cum.len() < 1 << 16 {
            return;
        }
        let now = self.now();
        let mut keep = now.saturating_sub(self.rates[0].off[0] as u64 + 8);
        for rs in &self.rates {
            if let Some(c) = rs.cand {
                keep = keep.min(c.n.saturating_sub(rs.off[0] as u64 + 8));
            }
            for p in &rs.pend {
                keep = keep.min((p.n0 - 20.0 * rs.spb).max(0.0) as u64);
            }
        }
        let drop = keep.saturating_sub(self.base) as usize;
        if drop > 0 {
            self.cum.drain(..drop);
            self.pcum.drain(..drop);
            self.zs.drain(..drop.min(self.zs.len()));
            self.base += drop as u64;
        }
    }
}

/// Gate of the full-rate receiver: it runs only on the periods of the
/// burst detector's band watch ([`super::detect::Detector::set_watch`])
/// where the band is busy, from `PRE_S` before (the raw input is kept) to
/// `HANG_S` after; each opening starts the filters afresh. The periods are
/// fixed in the stream, so the result does not depend on the block size.
struct Gate {
    /// Samples per watch period.
    per: u64,
    pre: u64,
    hang: u64,
    /// Raw input from sample `base`.
    ring: Vec<i8>,
    base: u64,
    open: bool,
    prev_hot: bool,
    last_hot: u64,
    /// Where the last opening ended: a new one never reads before it (a
    /// frame read twice).
    closed_at: u64,
    /// The band DDC and channels as built, copied at each opening (no new
    /// filter design per frame).
    fresh: Box<(Ddc, Vec<Chan>)>,
    /// Openings so far.
    opens: u64,
    /// Watch periods processed (open) and in all.
    busy: u64,
    periods: u64,
}

/// A watch period is busy when two adjacent ~8 kHz bins hold this much more
/// than their floor (their mean over the period: 32 powers, about 0.18 of
/// spread on noise, so 1.8 is 4.4 spreads; a frame at 6 dB in 12.5 kHz gives
/// about 4).
const GATE_RATIO: f32 = 1.8;
/// Input processed before the first busy period (s): the start of a frame
/// that did not yet fill a period, plus the filters' settling.
const PRE_S: f64 = 0.012;
/// Input processed after the last busy period (s): the end of the frame
/// and its reading.
const HANG_S: f64 = 0.008;

/// The receiver of mode N.
pub struct NReceiver {
    ddc: Option<Ddc>,
    gate: Option<Gate>,
    chans: Vec<Chan>,
    buf: Vec<Complex32>,
    reads: Vec<Read>,
    held: Vec<Read>,
    recent: VecDeque<Span>,
    /// Stream time (s) of the newest sample.
    now_s: f64,
    in_rate: f64,
    in_samples: u64,
}

impl NReceiver {
    /// From the full-rate i8 stream (`rate`, centred at `centre_hz`; see
    /// [`covers`]): all six channels.
    pub fn full_rate(rate: f64, centre_hz: f64) -> NReceiver {
        let mut r = NReceiver { ddc: None, gate: None, chans: Vec::new(), buf: Vec::new(), reads: Vec::new(), held: Vec::new(), recent: VecDeque::new(), now_s: 0.0, in_rate: rate, in_samples: 0 };
        r.restart(centre_hz);
        r
    }

    /// As [`NReceiver::full_rate`], run only on the busy periods of a band
    /// watch of `per` samples (see [`NReceiver::process_gated`]).
    pub fn gated(rate: f64, centre_hz: f64, per: usize) -> NReceiver {
        let mut r = Self::full_rate(rate, centre_hz);
        let per = per.max(1) as u64;
        let pre = ((PRE_S * rate) as u64).div_ceil(per) * per;
        let hang = ((HANG_S * rate) as u64).div_ceil(per) * per;
        r.gate = Some(Gate { per, pre, hang, ring: Vec::new(), base: 0, open: false, prev_hot: false, last_hot: 0, closed_at: 0, fresh: Box::new((r.ddc.take().expect("built"), std::mem::take(&mut r.chans))), opens: 0, busy: 0, periods: 0 });
        r
    }

    /// The band (in the watch's terms): offsets from the input centre (Hz).
    pub fn band_offsets(centre_hz: f64) -> (f64, f64) {
        (BAND_LO_HZ - centre_hz, BAND_HI_HZ - centre_hz)
    }

    /// Share of the watch periods the receiver ran on, and its openings.
    pub fn busy_share(&self) -> (f64, u64) {
        self.gate.as_ref().map_or((1.0, 0), |g| (g.busy as f64 / g.periods.max(1) as f64, g.opens))
    }

    /// New band DDC and channels.
    fn restart(&mut self, centre_hz: f64) {
        let rate = self.in_rate;
        let ddc = Ddc::new(rate, BAND_RATE, BAND_CENTRE_HZ - centre_hz);
        let br = ddc.output_rate();
        self.chans = CHANNELS_HZ.iter().map(|&f| Chan::new(br, BAND_CENTRE_HZ, f, 0.0)).collect();
        self.ddc = Some(ddc);
    }

    /// Full-rate i8 IQ in, with the band watch's reports for it (the
    /// detector has seen the same input); the messages given out appended
    /// to `out`.
    pub fn process_gated(&mut self, iq: &[i8], watch: &[(u64, f32)], out: &mut Vec<Message>) {
        let Some(mut g) = self.gate.take() else {
            self.process_i8(iq, out);
            return;
        };
        g.ring.extend_from_slice(&iq[..iq.len() & !1]);
        let mut decided = None;
        for &(end, ratio) in watch {
            let start = end.saturating_sub(g.per);
            let hot = ratio > GATE_RATIO;
            let prev_hot = std::mem::replace(&mut g.prev_hot, hot);
            g.periods += 1;
            // Two busy periods in a row open it (a frame lasts tens of them;
            // a lone one is mostly noise), from the first one.
            let from = if hot && prev_hot && !g.open {
                g.open = true;
                let at = start.saturating_sub(g.per + g.pre).max(g.base).max(g.closed_at);
                let (d, mut chans) = (*g.fresh).clone();
                let t0 = at as f64 / self.in_rate;
                chans.iter_mut().for_each(|c| c.t0 = t0);
                self.ddc = Some(d);
                self.chans = chans;
                g.opens += 1;
                Some(at)
            } else if g.open {
                Some(start)
            } else {
                None
            };
            if hot {
                g.last_hot = end;
            }
            if let Some(a) = from {
                g.busy += 1;
                let i0 = 2 * (a - g.base) as usize;
                let i1 = (2 * (end - g.base) as usize).min(g.ring.len());
                let mut buf = std::mem::take(&mut self.buf);
                buf.clear();
                if let Some(d) = self.ddc.as_mut() {
                    d.process(&g.ring[i0..i1], &mut buf);
                }
                for c in &mut self.chans {
                    c.process(&buf, &mut self.reads);
                }
                self.buf = buf;
            }
            if g.open && !hot && end - g.last_hot >= g.hang {
                g.open = false;
                g.closed_at = end;
            }
            decided = Some(end);
        }
        if let Some(d) = decided {
            // Keep the pre-roll of the next opening.
            let keep = d.saturating_sub(g.pre + g.per).max(g.base);
            g.ring.drain(..2 * (keep - g.base) as usize);
            g.base = keep;
            self.in_samples = d;
        }
        self.gate = Some(g);
        self.sort_reads(out);
    }

    /// From a narrow complex stream (the tuned digital channel, `rate`,
    /// centred at `centre_hz`): only the channel `ch`.
    pub fn one_channel(rate: f64, centre_hz: f64, ch: usize) -> NReceiver {
        let chans = vec![Chan::new(rate, centre_hz, CHANNELS_HZ[ch], 0.0)];
        NReceiver { ddc: None, gate: None, chans, buf: Vec::new(), reads: Vec::new(), held: Vec::new(), recent: VecDeque::new(), now_s: 0.0, in_rate: rate, in_samples: 0 }
    }

    /// Full-rate i8 IQ in; the messages given out appended to `out`.
    pub fn process_i8(&mut self, iq: &[i8], out: &mut Vec<Message>) {
        let mut buf = std::mem::take(&mut self.buf);
        buf.clear();
        if let Some(d) = self.ddc.as_mut() {
            d.process(iq, &mut buf);
        }
        self.in_samples += (iq.len() / 2) as u64;
        self.run(&buf, out);
        self.buf = buf;
    }

    /// Complex samples of the narrow stream in.
    pub fn process(&mut self, x: &[Complex32], out: &mut Vec<Message>) {
        self.in_samples += x.len() as u64;
        self.run(x, out);
    }

    /// End of the stream: what is held goes out.
    pub fn flush(&mut self, out: &mut Vec<Message>) {
        self.now_s = f64::INFINITY;
        self.give_out(out);
    }

    /// Decoded frames of the last seconds (for the labels of the bursts).
    pub fn recent(&self) -> impl Iterator<Item = &Span> {
        self.recent.iter()
    }

    fn run(&mut self, x: &[Complex32], out: &mut Vec<Message>) {
        for c in &mut self.chans {
            c.process(x, &mut self.reads);
        }
        self.sort_reads(out);
    }

    fn sort_reads(&mut self, out: &mut Vec<Message>) {
        self.now_s = self.in_samples as f64 / self.in_rate;
        // Copies: the same bytes on two channels / rates, the stronger kept.
        for r in std::mem::take(&mut self.reads) {
            let t = r.msg.time;
            if let Some(h) = self.held.iter_mut().find(|h| h.bytes == r.bytes && (h.msg.time - t).abs() <= COPY_S) {
                if r.msg.level_db > h.msg.level_db {
                    *h = r;
                }
                continue;
            }
            if self.recent.iter().any(|s| s.bytes == r.bytes && (s.start - t).abs() <= COPY_S) {
                continue;
            }
            self.held.push(r);
        }
        self.give_out(out);
    }

    fn give_out(&mut self, out: &mut Vec<Message>) {
        let now = self.now_s;
        let mut i = 0;
        while i < self.held.len() {
            if self.held[i].read_at + HOLD_S <= now {
                let r = self.held.remove(i);
                let secs = (r.bytes.len() * 8 + 16) as f64 / speed(&r.msg);
                self.recent.push_back(Span { start: r.msg.time, end: r.msg.time + secs, freq_hz: r.msg.freq_hz, bytes: r.bytes });
                out.push(r.msg);
            } else {
                i += 1;
            }
        }
        let keep = if now.is_finite() { now - RECENT_S } else { f64::NEG_INFINITY };
        while self.recent.front().is_some_and(|s| s.end < keep) {
            self.recent.pop_front();
        }
    }
}

fn speed(m: &Message) -> f64 {
    m.fields.iter().find(|f| f.0 == "speed").and_then(|f| f.1.split(' ').next()?.parse().ok()).unwrap_or(2400.0)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ism::{gen, synth};

    #[test]
    fn atan2_is_close() {
        for k in 0..1000 {
            let a = -3.1 + 6.2 * k as f64 / 1000.0;
            let (y, x) = ((a.sin() * 3.0) as f32, (a.cos() * 3.0) as f32);
            assert!((fast_atan2(y, x) - y.atan2(x)).abs() < 1e-4, "{a}");
        }
    }

    /// Cost of the stages on noise (run by hand: `--ignored --nocapture`).
    #[test]
    #[ignore]
    fn cost_of_the_stages() {
        let rate = 2e6;
        let mut rng = synth::Rng(5);
        let sc = synth::Scene::new(rate, 1.0);
        let iq = sc.to_iq(10.0, &mut rng);
        let mut rx = NReceiver::full_rate(rate, 169.7e6);
        let (mut t_ddc, mut t_fir, mut t_rest) = (0.0, 0.0, 0.0);
        let mut out = Vec::new();
        let secs = 20;
        for _ in 0..secs {
            for c in iq.chunks(262_144) {
                let t0 = std::time::Instant::now();
                let mut buf = Vec::new();
                rx.ddc.as_mut().unwrap().process(c, &mut buf);
                let t1 = std::time::Instant::now();
                t_ddc += (t1 - t0).as_secs_f64();
                for ch in &mut rx.chans {
                    let a = std::time::Instant::now();
                    ch.tmp.clear();
                    ch.fir.process_complex(&buf, &mut ch.tmp);
                    let b = std::time::Instant::now();
                    t_fir += (b - a).as_secs_f64();
                }
                let t2 = std::time::Instant::now();
                rx.run(&buf, &mut out);
                t_rest += (std::time::Instant::now() - t2).as_secs_f64();
            }
        }
        // `run` repeats the FIR: its share is taken out.
        let s = secs as f64;
        eprintln!("DDC {:.3} %, channel FIRs {:.3} %, discriminator+search {:.3} % of a core", 100.0 * t_ddc / s, 100.0 * t_fir / s, 100.0 * (t_rest - t_fir) / s);
    }

    #[test]
    fn coverage_and_channels() {
        assert!(covers(169.7e6, 2e6));
        assert!(covers(169.32e6, 2e6) && covers(169.56e6, 2e6));
        assert!(!covers(169.7e6, 250e3) && !covers(433.92e6, 2e6) && !covers(170.4e6, 2e6));
        assert_eq!(nearest_channel(169.43125e6), 2);
        assert_eq!(nearest_channel(169.400e6), 0);
        assert_eq!(nearest_channel(169.475e6), 5);
        assert_eq!(letter(2), 'c');
    }

    /// Every generator, every channel, both rates, polarities and formats:
    /// read with the fields sent; the same whatever the block size.
    #[test]
    fn synthetic_frames_are_read() {
        let rate = 2e6;
        let centre = 169.7e6;
        let mut rng = synth::Rng(11);
        for name in ["wmbus-n-a2400", "wmbus-n-a4800", "wmbus-n-b2400", "wmbus-n-b4800"] {
            for _ in 0..3 {
                let f = gen::make(name, &mut rng).expect("generator");
                let at = f.at_hz.expect("mode N frames have a frequency");
                let mut sc = synth::Scene::new(rate, f.secs + 0.3);
                let amp = synth::amplitude_for(20.0, 10.0, f.bw_hz, rate);
                gen::place(&mut sc, &f, 0.1, at - centre, amp);
                let iq = sc.to_iq(10.0, &mut rng);
                let mut got = Vec::new();
                for block in [262_144usize, 4096] {
                    let mut rx = NReceiver::full_rate(rate, centre);
                    let mut out = Vec::new();
                    for c in iq.chunks(block) {
                        rx.process_i8(c, &mut out);
                    }
                    rx.flush(&mut out);
                    got.push(out);
                }
                assert_eq!(got[0].len(), 1, "{name}: {:?}", got[0]);
                let m = &got[0][0];
                assert_eq!((m.protocol, m.id.as_str()), (f.protocol, f.id.as_str()), "{name}");
                assert_eq!(m.fields, f.fields, "{name}");
                assert!((m.time - 0.1 - f.sync_s).abs() < 0.002, "{name}: time {}", m.time);
                assert!((m.freq_hz - at).abs() < 300.0, "{name}: {} vs {at}", m.freq_hz);
                let key = |v: &Vec<Message>| v.iter().map(|m| format!("{:.4} {:?} {}", m.time, m.fields, m.validation)).collect::<Vec<_>>();
                assert_eq!(key(&got[0]), key(&got[1]), "{name}: block size");
            }
        }
    }
}
