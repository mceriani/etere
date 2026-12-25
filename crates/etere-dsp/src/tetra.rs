//! TETRA V+D downlink recognition (ETSI EN 300 392-2).
//!
//! Only what identifies the system is processed: the burst synchronisation
//! (training sequences) and the broadcast synchronisation channel (BSCH:
//! the SYNC PDU with colour code, TDMA position, MCC and MNC, which every
//! base station sends in clear). Traffic and other signalling are never
//! decoded.
//!
//! Input: complex baseband of one 25 kHz channel at any rate of at least
//! 4 x 18000 samples/s (the DDC output; integer sps is not required), the
//! channel roughly centred (see [`Tetra::stats`] for the carrier offset that
//! is tracked).
//!
//! Chain, per input sample:
//! 1. NCO removing the tracked carrier offset;
//! 2. root-raised-cosine matched filter (roll-off 0.35, clause 5.4.2);
//! 3. Gardner symbol timing recovery with cubic interpolation, at the
//!    input rate (fractional samples per symbol);
//! 4. differential detection `d_k = y_k * conj(y_{k-1})`, normalised to unit
//!    magnitude: pi/4-DQPSK carries each dibit in the phase change
//!    (clause 5.5.2.3: 00 -> +pi/4, 01 -> +3pi/4, 10 -> -pi/4, 11 -> -3pi/4);
//! 5. correlation of the differential symbols with the downlink training
//!    sequences (clause 9.4.4.3). The correlation is the magnitude of the
//!    coherent sum `sum d_k * conj(r_k)`: a residual carrier offset rotates
//!    every `d_k` by the same angle, so the magnitude does not depend on it
//!    and its argument measures it (data-aided frequency tracking, unambiguous
//!    up to +-9 kHz).
//!
//! Burst structure (continuous downlink, 255 symbols per slot, dibit index
//! 1..=255 within the slot):
//! * normal training sequence 3 (`q`): dibits 251..255 of a slot followed by
//!   dibits 1..6 of the next one, i.e. 11 contiguous dibits across every slot
//!   boundary;
//! * normal downlink burst: normal training sequence 1 (`n`) or 2 (`p`) at
//!   dibits 123..133;
//! * synchronisation downlink burst: synchronisation training sequence (`y`,
//!   19 dibits) at dibits 108..126.
//!
//! A "burst" hit requires the slot-boundary `q` and the mid-slot sequence at
//! their fixed distance, summed coherently: far less likely by chance than a
//! single 11-dibit sequence.

use crate::fir::FirStage;
use crate::fsk4::rrc;
use num_complex::Complex32;
use std::f64::consts::PI;

/// Modulation rate (clause 5.2).
pub const SYMBOL_RATE: f64 = 18_000.0;
/// Symbols per timeslot (510 bits).
pub const SLOT_SYMBOLS: usize = 255;
/// Root-raised-cosine roll-off (clause 5.4.2).
const ROLLOFF: f64 = 0.35;
/// Matched filter span, symbols on each side of the centre.
const RRC_HALF_SPAN: f64 = 6.0;
/// Lowest accepted input rate, samples per symbol.
pub const MIN_SPS: f64 = 4.0;

/// Normal training sequence 1, n1..n22 (clause 9.4.4.3.2).
pub(crate) const SEQ_N: [u8; 22] = [1, 1, 0, 1, 0, 0, 0, 0, 1, 1, 1, 0, 1, 0, 0, 1, 1, 1, 0, 1, 0, 0];
/// Normal training sequence 2, p1..p22 (clause 9.4.4.3.2).
pub(crate) const SEQ_P: [u8; 22] = [0, 1, 1, 1, 1, 0, 1, 0, 0, 1, 0, 0, 0, 0, 1, 1, 0, 1, 1, 1, 1, 0];
/// Normal training sequence 3, q1..q22 (clause 9.4.4.3.2).
pub(crate) const SEQ_Q: [u8; 22] = [1, 0, 1, 1, 0, 1, 1, 1, 0, 0, 0, 0, 0, 1, 1, 0, 1, 0, 1, 1, 0, 1];
/// Synchronisation training sequence, y1..y38 (clause 9.4.4.3.4).
pub(crate) const SEQ_Y: [u8; 38] = [
    1, 1, 0, 0, 0, 0, 0, 1, 1, 0, 0, 1, 1, 1, 0, 0, 1, 1, 1, 0, 1, 0, 0, 1, 1, 1, 0, 0, 0, 0, 0, 1, 1, 0, 0, 1, 1, 1,
];

/// Dibits from the start of the slot-boundary `q` to the start of `n`/`p`.
const Q_TO_NP: usize = 127;
/// Dibits from the start of the slot-boundary `q` to the start of `y`.
const Q_TO_Y: usize = 112;

/// Index of each training sequence in the counters.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Seq {
    /// Normal training sequence 3 (slot boundary).
    Q = 0,
    /// Normal training sequence 1.
    N = 1,
    /// Normal training sequence 2.
    P = 2,
    /// Synchronisation training sequence.
    Y = 3,
}

/// Single-sequence correlation threshold (normalised magnitude, 0..1).
/// Measured with `--tetra-test` on the recording `tetra_390.7_2M.iq`
/// (2026-12-07, 30 s): slot-boundary `q` hits 71.4/s on the carrier at
/// 390.9974 MHz (45 dB over noise), 68.3/s at 390.5224 MHz (13 dB), 4.7/s on
/// the empty channel 390.4474 MHz; 0.0/s on a DMR carrier, 1.1/s on NFM
/// speech, 0.1/s on FM broadcast.
pub const SEQ_THRESHOLD: f32 = 0.8;
/// Burst (q + mid-slot sequence) correlation threshold. Same measurement:
/// n+p+sync burst hits 70.5/s at 390.9974 MHz (70.6/s expected: one burst
/// every 14.17 ms), 70.5/s at 390.5224 MHz, 0.2/s on the empty channel,
/// 0.0/s on the three non-TETRA recordings.
pub const BURST_THRESHOLD: f32 = 0.7;

/// Phase change of a dibit (clause 5.5.2.3).
pub fn dibit_phase(b1: u8, b2: u8) -> f64 {
    match (b1 & 1, b2 & 1) {
        (0, 0) => PI / 4.0,
        (0, 1) => 3.0 * PI / 4.0,
        (1, 0) => -PI / 4.0,
        _ => -3.0 * PI / 4.0,
    }
}

/// Dibit decided from a differential symbol.
pub fn decide(d: Complex32) -> (u8, u8) {
    match (d.re >= 0.0, d.im >= 0.0) {
        (true, true) => (0, 0),
        (false, true) => (0, 1),
        (true, false) => (1, 0),
        (false, false) => (1, 1),
    }
}

/// Conjugated unit phasors of a bit sequence, one per dibit.
fn reference(bits: &[u8]) -> Vec<Complex32> {
    bits.chunks(2)
        .map(|c| {
            let p = dibit_phase(c[0], c[1]);
            Complex32::new(p.cos() as f32, -(p.sin() as f32))
        })
        .collect()
}

/// Counters and estimates, cumulative since construction.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct TetraStats {
    /// Symbols demodulated.
    pub symbols: u64,
    /// Single training sequence hits, indexed by [`Seq`].
    pub seq_hits: [u64; 4],
    /// Burst hits (slot-boundary q + mid-slot sequence): normal burst with
    /// training sequence 1, with 2, synchronisation burst.
    pub burst_hits: [u64; 3],
    /// Carrier offset currently removed (Hz, relative to the input centre).
    pub carrier_offset_hz: f64,
    /// Symbol rate recovered by the timing loop (symbols/s).
    pub symbol_rate: f64,
    /// RMS phase error of the differential symbols at burst hits (degrees):
    /// a quality figure of the demodulation.
    pub phase_error_deg: f64,
    /// BSCH blocks decoded (one per synchronisation burst hit).
    pub bsch_tried: u64,
    /// BSCH blocks whose CRC is exact.
    pub bsch_valid: u64,
    /// The last SYNC PDU with an exact CRC.
    pub last_sync: Option<SyncPdu>,
    /// Network identity, once two valid SYNC PDUs carried the same one.
    pub network: Option<NetworkId>,
}

/// Network identity broadcast in the SYNC PDU.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct NetworkId {
    pub mcc: u16,
    pub mnc: u16,
    pub colour_code: u8,
}

/// The fields of the SYNC PDU (clause 21.4.4.2, MAC part, and the D-MLE-SYNC
/// network identity, clause 18.4.2.1) that identify the network and the
/// position in the TDMA structure.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SyncPdu {
    pub system_code: u8,
    pub colour_code: u8,
    /// Timeslot number 1..=4.
    pub timeslot: u8,
    /// Frame number 1..=18.
    pub frame: u8,
    /// Multiframe number 1..=60.
    pub multiframe: u8,
    pub mcc: u16,
    pub mnc: u16,
}

impl SyncPdu {
    pub fn network(&self) -> NetworkId {
        NetworkId { mcc: self.mcc, mnc: self.mnc, colour_code: self.colour_code }
    }
}

pub struct Tetra {
    fs: f64,
    sps: f64,
    // Carrier NCO.
    nco_phase: f64,
    freq_hz: f64,
    // Matched filter.
    mf: FirStage,
    mf_out: Vec<f32>,
    buf: Vec<Complex32>,
    // Timing loop: position of the next symbol in `buf` (samples).
    t: f64,
    integ: f64,
    period_avg: f64,
    power: f32,
    prev: Complex32,
    // Differential symbols, ring indexed by absolute symbol number.
    ring: Vec<Complex32>,
    nsym: u64,
    refs: [Vec<Complex32>; 4],
    // Correlation sums ending at each symbol, per sequence.
    sums: [Vec<Complex32>; 4],
    // Metrics of the last two symbols (peak picking), per sequence / burst.
    seq_m: [[f32; 2]; 4],
    burst_m: [[f32; 2]; 3],
    perr_acc: f64,
    perr_n: u64,
    /// Identity of the previous valid SYNC PDU.
    prev_id: Option<NetworkId>,
    /// Diagnostics: derotated differential symbols of every synchronisation
    /// burst (from the slot-boundary q to the end of y), when enabled.
    dump: Option<Vec<Vec<Complex32>>>,
    /// Whole bursts for the lower MAC ([`Tetra::enable_bursts`]): those
    /// detected and still waiting for their last symbols, and those ready.
    pending: Vec<(u64, BurstKind, Complex32)>,
    bursts: Option<Vec<Burst>>,
    stats: TetraStats,
}

/// Kind of a detected downlink burst, from its training sequence.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BurstKind {
    /// Normal downlink burst with normal training sequence 1: one full-slot
    /// block (SCH/F or TCH).
    Normal1,
    /// Normal downlink burst with normal training sequence 2: two half-slot
    /// blocks.
    Normal2,
    /// Synchronisation downlink burst: BSCH + BNCH (or SCH/HD).
    Sync,
}

/// One whole timeslot of a detected burst, for the lower MAC.
#[derive(Clone, Debug)]
pub struct Burst {
    pub kind: BurstKind,
    /// Absolute index of the slot's first dibit (symbol counter of the
    /// demodulator: consecutive slots are 255 apart).
    pub symbol: u64,
    /// The 510 bits of the slot, soft (positive = 0), from the
    /// differential symbols derotated by the burst's residual frequency
    /// error. Bit 0 is the first bit of the slot (inside the slot-boundary
    /// training sequence 3).
    pub soft: Vec<f32>,
}

/// Bits per timeslot.
pub const SLOT_BITS: usize = 2 * SLOT_SYMBOLS;
/// Dibits from the slot's first dibit to the first dibit of training
/// sequence 1/2 (bit 244) and of the synchronisation sequence (bit 214).
const SLOT_TO_NP: u64 = 122;
const SLOT_TO_Y: u64 = 107;

const RING: usize = 512;

impl Tetra {
    /// `fs`: input sample rate (>= `MIN_SPS` x 18000).
    pub fn new(fs: f64) -> Self {
        assert!(fs >= MIN_SPS * SYMBOL_RATE, "TETRA input rate too low");
        let sps = fs / SYMBOL_RATE;
        let half = (RRC_HALF_SPAN * sps).ceil() as i64;
        let mut h: Vec<f32> = (-half..=half).map(|k| rrc(k as f64 / sps, ROLLOFF) as f32).collect();
        let g: f32 = h.iter().sum();
        for v in &mut h {
            *v /= g;
        }
        let mut mf = FirStage::new(1, 4096);
        mf.set_real_taps(&h);
        let refs = [reference(&SEQ_Q), reference(&SEQ_N), reference(&SEQ_P), reference(&SEQ_Y)];
        Tetra {
            fs,
            sps,
            nco_phase: 0.0,
            freq_hz: 0.0,
            mf,
            mf_out: Vec::new(),
            buf: Vec::new(),
            t: 2.0 + sps,
            integ: 0.0,
            period_avg: sps,
            power: 0.0,
            prev: Complex32::new(0.0, 0.0),
            ring: vec![Complex32::new(0.0, 0.0); RING],
            nsym: 0,
            refs,
            sums: std::array::from_fn(|_| vec![Complex32::new(0.0, 0.0); RING]),
            seq_m: [[0.0; 2]; 4],
            burst_m: [[0.0; 2]; 3],
            perr_acc: 0.0,
            perr_n: 0,
            prev_id: None,
            dump: None,
            pending: Vec::new(),
            bursts: None,
            stats: TetraStats::default(),
        }
    }

    pub fn stats(&self) -> TetraStats {
        let mut s = self.stats;
        s.symbols = self.nsym;
        s.carrier_offset_hz = self.freq_hz;
        s.symbol_rate = self.fs / self.period_avg;
        s.phase_error_deg = if self.perr_n > 0 { (self.perr_acc / self.perr_n as f64).sqrt().to_degrees() } else { 0.0 };
        s
    }

    /// Diagnostics: starts keeping the symbols of each synchronisation burst.
    pub fn enable_dump(&mut self) {
        self.dump = Some(Vec::new());
    }

    /// Diagnostics: the synchronisation bursts kept since the last call.
    pub fn take_dump(&mut self) -> Vec<Vec<Complex32>> {
        self.dump.as_mut().map(std::mem::take).unwrap_or_default()
    }

    /// Starts handing out whole bursts ([`Tetra::take_bursts`]).
    pub fn enable_bursts(&mut self) {
        self.bursts = Some(Vec::new());
    }

    /// The bursts completed since the last call (empty unless enabled).
    pub fn take_bursts(&mut self) -> Vec<Burst> {
        self.bursts.as_mut().map(std::mem::take).unwrap_or_default()
    }

    /// Sets the carrier offset to remove (Hz); tracking continues from it.
    pub fn set_carrier_offset(&mut self, hz: f64) {
        self.freq_hz = hz;
    }

    pub fn process(&mut self, x: &[Complex32]) {
        // 1. NCO, block-wise into a scratch (the matched filter copies anyway).
        let w = -2.0 * PI * self.freq_hz / self.fs;
        let mut tmp: Vec<Complex32> = Vec::with_capacity(x.len());
        let (mut c, mut s) = (self.nco_phase.cos(), self.nco_phase.sin());
        let (cw, sw) = (w.cos(), w.sin());
        for (i, v) in x.iter().enumerate() {
            tmp.push(Complex32::new(
                (v.re as f64 * c - v.im as f64 * s) as f32,
                (v.re as f64 * s + v.im as f64 * c) as f32,
            ));
            let nc = c * cw - s * sw;
            s = s * cw + c * sw;
            c = nc;
            if i & 1023 == 1023 {
                let r = 1.0 / (c * c + s * s).sqrt();
                c *= r;
                s *= r;
            }
        }
        self.nco_phase = (self.nco_phase + w * x.len() as f64).rem_euclid(2.0 * PI);
        // 2. Matched filter.
        self.mf_out.clear();
        self.mf.process_complex(&tmp, &mut self.mf_out);
        for p in self.mf_out.as_chunks::<2>().0 {
            self.buf.push(Complex32::new(p[0], p[1]));
        }
        // 3. Timing recovery.
        let half = self.sps / 2.0;
        while self.t + 2.0 < self.buf.len() as f64 {
            let y = interp(&self.buf, self.t);
            let m = interp(&self.buf, self.t - half);
            let p = y.norm_sqr();
            self.power += 0.005 * (p - self.power);
            let pw = self.power.max(1e-20);
            let e = ((y - self.prev) * m.conj()).re / pw;
            let e = (e as f64).clamp(-1.0, 1.0);
            // Proportional-integral loop (late sampling gives e > 0).
            self.integ += 2e-4 * e;
            self.integ = self.integ.clamp(-0.05 * self.sps, 0.05 * self.sps);
            let step = self.sps - self.integ - 0.02 * e;
            self.period_avg += 1e-3 * (step - self.period_avg);
            self.t += step;
            let d = y * self.prev.conj();
            self.prev = y;
            let n = d.norm();
            let d = if n > 0.0 { d / n } else { Complex32::new(0.0, 0.0) };
            self.symbol(d);
        }
        // Drop consumed samples, keeping what interpolation still reads.
        let keep_from = (self.t - half).floor() as i64 - 2;
        if keep_from > 0 {
            let k = (keep_from as usize).min(self.buf.len());
            self.buf.drain(..k);
            self.t -= k as f64;
        }
    }

    fn symbol(&mut self, d: Complex32) {
        let i = self.nsym;
        self.ring[(i as usize) % RING] = d;
        self.nsym += 1;
        if !self.pending.is_empty() {
            self.flush_pending();
        }
        if i < SLOT_SYMBOLS as u64 {
            return;
        }
        // Correlations ending at symbol i.
        for s in 0..4 {
            let r = &self.refs[s];
            let l = r.len();
            let mut acc = Complex32::new(0.0, 0.0);
            for (j, rv) in r.iter().enumerate() {
                acc += self.ring[((i - (l - 1 - j) as u64) as usize) % RING] * rv;
            }
            self.sums[s][(i as usize) % RING] = acc;
            let m = acc.norm() / l as f32;
            let [m2, m1] = self.seq_m[s];
            // Peak at i-1.
            if m1 >= SEQ_THRESHOLD && m1 >= m2 && m1 > m {
                self.stats.seq_hits[s] += 1;
            }
            self.seq_m[s] = [m1, m];
        }
        // Bursts: q at the slot boundary + mid-slot sequence ending at i.
        let lq = self.refs[0].len() as u64;
        for (b, (s, off)) in [(1usize, Q_TO_NP), (2, Q_TO_NP), (3, Q_TO_Y)].into_iter().enumerate() {
            let l = self.refs[s].len() as u64;
            let start = i + 1 - l;
            let q_end = start - off as u64 + lq - 1;
            let acc = self.sums[s][(i as usize) % RING] + self.sums[0][(q_end as usize) % RING];
            let m = acc.norm() / (l + lq) as f32;
            let [m2, m1] = self.burst_m[b];
            if m1 >= BURST_THRESHOLD && m1 >= m2 && m1 > m {
                self.stats.burst_hits[b] += 1;
                self.on_burst(b, i - 1);
            }
            self.burst_m[b] = [m1, m];
        }
    }

    /// A burst whose mid-slot sequence ended at symbol `end`: frequency
    /// tracking and quality from its known symbols.
    fn on_burst(&mut self, b: usize, end: u64) {
        let s = b + 1;
        let off = if b == 2 { Q_TO_Y } else { Q_TO_NP } as u64;
        let l = self.refs[s].len() as u64;
        let lq = self.refs[0].len() as u64;
        let start = end + 1 - l;
        let q_start = start - off;
        // Residual rotation per symbol from the coherent sum.
        let acc = self.sums[s][(end as usize) % RING] + self.sums[0][((q_start + lq - 1) as usize) % RING];
        let rot = (acc.im as f64).atan2(acc.re as f64);
        self.freq_hz += 0.3 * rot / (2.0 * PI) * SYMBOL_RATE;
        // Phase error of the known symbols after removing the rotation.
        let derot = Complex32::new(rot.cos() as f32, -(rot.sin() as f32));
        let add = |k0: u64, r: &[Complex32], acc: &mut f64, n: &mut u64| {
            for (j, rv) in r.iter().enumerate() {
                let z = self.ring[((k0 + j as u64) as usize) % RING] * rv * derot;
                let e = (z.im as f64).atan2(z.re as f64);
                *acc += e * e;
                *n += 1;
            }
        };
        let (mut a, mut n) = (self.perr_acc, self.perr_n);
        add(q_start, &self.refs[0], &mut a, &mut n);
        add(start, &self.refs[s], &mut a, &mut n);
        self.perr_acc = a;
        self.perr_n = n;
        if self.bursts.is_some() {
            let (kind, slot0) = match b {
                0 => (BurstKind::Normal1, start - SLOT_TO_NP),
                1 => (BurstKind::Normal2, start - SLOT_TO_NP),
                _ => (BurstKind::Sync, start - SLOT_TO_Y),
            };
            // Two kinds can peak on the same slot (rare): keep the first.
            if !self.pending.iter().any(|p| p.0 == slot0) {
                self.pending.push((slot0, kind, derot));
            }
        }
        if b == 2 {
            // Synchronisation burst: the BSCH block is the 60 dibits before y.
            let mut soft = [0f32; BSCH_BITS];
            for k in 0..BSCH_BITS / 2 {
                let z = self.ring[((start - (BSCH_BITS / 2) as u64 + k as u64) as usize) % RING] * derot;
                // 00 -> +pi/4: b1 is the sign of Im, b2 the sign of Re
                // (positive soft value = bit 0).
                soft[2 * k] = z.im;
                soft[2 * k + 1] = z.re;
            }
            if let Some(d) = self.dump.as_mut() {
                d.push((q_start..=end).map(|k| self.ring[(k as usize) % RING] * derot).collect());
            }
            self.stats.bsch_tried += 1;
            if let Some(pdu) = decode_bsch(&soft) {
                self.stats.bsch_valid += 1;
                self.stats.last_sync = Some(pdu);
                let id = pdu.network();
                if self.prev_id == Some(id) {
                    self.stats.network = Some(id);
                }
                self.prev_id = Some(id);
            }
        }
    }
}

impl Tetra {
    /// Moves the pending bursts whose last dibit has been demodulated into
    /// the ready list.
    fn flush_pending(&mut self) {
        let n = self.nsym;
        let Some(out) = self.bursts.as_mut() else {
            self.pending.clear();
            return;
        };
        let ring = &self.ring;
        self.pending.retain(|&(slot0, kind, derot)| {
            if slot0 + (SLOT_SYMBOLS as u64) > n {
                return true;
            }
            let mut soft = Vec::with_capacity(SLOT_BITS);
            for k in slot0..slot0 + SLOT_SYMBOLS as u64 {
                let z = ring[(k as usize) % RING] * derot;
                soft.push(z.im);
                soft.push(z.re);
            }
            out.push(Burst { kind, symbol: slot0, soft });
            false
        });
    }
}

/// Cubic Lagrange interpolation of `x` at fractional index `t` (needs
/// `1 <= t < len - 2`).
#[inline]
fn interp(x: &[Complex32], t: f64) -> Complex32 {
    let i = t.floor() as usize;
    let mu = (t - i as f64) as f32;
    let (xm1, x0, x1, x2) = (x[i - 1], x[i], x[i + 1], x[i + 2]);
    let c0 = -mu * (mu - 1.0) * (mu - 2.0) / 6.0;
    let c1 = (mu + 1.0) * (mu - 1.0) * (mu - 2.0) / 2.0;
    let c2 = -(mu + 1.0) * mu * (mu - 2.0) / 2.0;
    let c3 = (mu + 1.0) * mu * (mu - 1.0) / 6.0;
    xm1 * c0 + x0 * c1 + x1 * c2 + x2 * c3
}

/// Length of the piece of signal the scan looks at (one snapshot).
pub const PIECE_SECONDS: f64 = 0.25;
/// Burst hits that make a piece of [`PIECE_SECONDS`] "TETRA recognised from
/// its synchronisation". Measured with `--tetra-test` (every 0.25 s piece
/// starting every 50 ms, each from a fresh state; worst case over all
/// positions): 16 on the carriers at 390.9974 and 390.3724 MHz, 16 at
/// 390.6474 and 390.1724, 14 at 390.5224 (13 dB over noise); at most 1 on
/// the empty channel 390.4474 MHz and on NFM speech, 0 on a DMR carrier and
/// on FM broadcast; up to 3 on 390.7474 MHz (no valid BSCH there). A
/// continuous downlink gives 17.6 bursts per 0.25 s. The threshold sits in
/// the measured gap (3 .. 14).
pub const PIECE_MIN_BURSTS: u64 = 6;

/// Cheap verdict on one piece of signal (complex baseband of one channel at
/// `fs`, typically [`PIECE_SECONDS`] long): the burst hits it contains and
/// whether they reach [`PIECE_MIN_BURSTS`].
pub fn recognise_piece(x: &[Complex32], fs: f64) -> (u64, bool) {
    let v = analyse_piece(x, fs);
    (v.bursts, v.recognised)
}

/// What one piece of signal showed.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PieceVerdict {
    /// Burst hits (slot-boundary q + mid-slot training sequence).
    pub bursts: u64,
    /// `bursts >= PIECE_MIN_BURSTS`.
    pub recognised: bool,
    /// BSCH blocks decoded / with an exact CRC.
    pub bsch_tried: u64,
    pub bsch_valid: u64,
    /// Network identity of the last BSCH with an exact CRC in the piece.
    pub network: Option<NetworkId>,
}

/// [`recognise_piece`] with the BSCH results of the piece.
pub fn analyse_piece(x: &[Complex32], fs: f64) -> PieceVerdict {
    let mut t = Tetra::new(fs);
    t.process(x);
    let s = t.stats();
    let bursts: u64 = s.burst_hits.iter().sum();
    PieceVerdict {
        bursts,
        recognised: bursts >= PIECE_MIN_BURSTS,
        bsch_tried: s.bsch_tried,
        bsch_valid: s.bsch_valid,
        network: s.last_sync.map(|p| p.network()),
    }
}

/// Network identities seen in this process, so that a 16-bit code can
/// stand for one (the scan log's per-snapshot `extra`).
static NETWORKS: std::sync::Mutex<Vec<NetworkId>> = std::sync::Mutex::new(Vec::new());

/// A non-zero 15-bit code for `id`, stable for the life of the process
/// (0 if the table is full: identity not kept).
pub fn network_code(id: NetworkId) -> u16 {
    let mut v = NETWORKS.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(i) = v.iter().position(|&n| n == id) {
        return i as u16 + 1;
    }
    if v.len() >= 0x7FFF {
        return 0;
    }
    v.push(id);
    v.len() as u16
}

/// The identity a [`network_code`] stands for.
pub fn network_from_code(code: u16) -> Option<NetworkId> {
    if code == 0 {
        return None;
    }
    NETWORKS.lock().unwrap_or_else(|e| e.into_inner()).get(code as usize - 1).copied()
}

// ---------------------------------------------------------------------------
// BSCH channel coding (clause 8): 60 type-1 bits -> +16 CRC +4 tail (80) ->
// rate 2/3 RCPC (120) -> block interleaving (K=120, a=11) -> scrambling.

/// Type-5 bits of the BSCH.
pub const BSCH_BITS: usize = 120;
/// SYNC PDU length (type-1 bits).
const SYNC_BITS: usize = 60;
/// Type-2 bits: PDU + CRC + tail.
const TYPE2_BITS: usize = SYNC_BITS + 16 + 4;
/// Block interleaver parameter of the BSCH (clause 8.2.4.1).
const INTERLEAVE_A: usize = 11;
/// Scrambling initialisation of the BSCH (clause 8.2.5.2): the 30 colour
/// code bits are all zero, the two fixed ones are the oldest register bits,
/// p(k-31) and p(k-32), in the history register of [`scrambling`]. Validated
/// on the real recording: with the ones at the newest positions instead
/// (p(k-1), p(k-2)) no block passes the CRC.
pub(crate) const BSCH_SCRAMB_INIT: u32 = 0xC000_0000;
/// CRC-16 residue of a correct block (ITU-T X.25 FCS: register preset to
/// ones, parity transmitted complemented; clause 8.2.3.3). Validated on the
/// real recording.
pub(crate) const CRC_GOOD: u16 = 0xF0B8;
/// Puncturing of the rate-2/3 code: period 3, P = (1, 2, 5) over each
/// group of 8 mother-code bits (clause 8.2.3.1.3).
const PUNCT: [usize; 3] = [1, 2, 5];

/// Scrambling sequence p(1..n) (clause 8.2.5.1): p(k) = sum c_i p(k-i) over
/// c(x) = 1 + x + x^2 + x^4 + x^5 + x^7 + x^8 + x^10 + x^11 + x^12 + x^16
///        + x^22 + x^23 + x^26 + x^32.
/// `hist` holds p(k-1) in bit 0 ... p(k-32) in bit 31.
pub(crate) fn scrambling(mut hist: u32, n: usize) -> Vec<u8> {
    const TAPS: u32 = {
        let exps = [1, 2, 4, 5, 7, 8, 10, 11, 12, 16, 22, 23, 26, 32];
        let mut m = 0u32;
        let mut i = 0;
        while i < exps.len() {
            m |= 1 << (exps[i] - 1);
            i += 1;
        }
        m
    };
    (0..n)
        .map(|_| {
            let bit = (hist & TAPS).count_ones() & 1;
            hist = (hist << 1) | bit;
            bit as u8
        })
        .collect()
}

/// CRC register (reflected CCITT polynomial, preset 0xFFFF) over `bits`.
pub(crate) fn crc16(bits: &[u8]) -> u16 {
    let mut crc = 0xFFFFu16;
    for &b in bits {
        crc ^= (b & 1) as u16;
        crc = if crc & 1 != 0 { (crc >> 1) ^ 0x8408 } else { crc >> 1 };
    }
    crc
}

/// Rate-1/4 mother code outputs for input `u` in state `s` (bit 0 of `s` =
/// previous input): G1 = 1+D+D^4, G2 = 1+D^2+D^3+D^4, G3 = 1+D+D^2+D^4,
/// G4 = 1+D+D^3+D^4 (clause 8.2.3.1.1).
pub(crate) fn conv_out(s: usize, u: u8) -> [u8; 4] {
    let d = |k: usize| ((s >> (k - 1)) & 1) as u8;
    [u ^ d(1) ^ d(4), u ^ d(2) ^ d(3) ^ d(4), u ^ d(1) ^ d(2) ^ d(4), u ^ d(1) ^ d(3) ^ d(4)]
}

/// Mother-code index (0-based) of punctured bit j (0-based).
pub(crate) fn punct_index(j: usize) -> usize {
    8 * (j / 3) + PUNCT[j % 3] - 1
}

/// Soft-decision Viterbi on the mother code; `soft` holds one value per
/// mother-code bit (positive = 0, zero = punctured). The encoder starts and
/// ends (tail bits) in state 0.
pub(crate) fn viterbi(soft: &[f32], nbits: usize) -> Vec<u8> {
    const NS: usize = 16;
    let mut metric = [f32::NEG_INFINITY; NS];
    metric[0] = 0.0;
    let mut dec = vec![[0u8; NS]; nbits];
    for (k, decs) in dec.iter_mut().enumerate() {
        let mut next = [f32::NEG_INFINITY; NS];
        let r = &soft[4 * k..4 * k + 4];
        for (s, &m) in metric.iter().enumerate() {
            if m == f32::NEG_INFINITY {
                continue;
            }
            for u in 0..2u8 {
                let o = conv_out(s, u);
                let bm: f32 = (0..4).map(|i| if o[i] == 0 { r[i] } else { -r[i] }).sum();
                let ns = ((s << 1) | u as usize) & (NS - 1);
                if m + bm > next[ns] {
                    next[ns] = m + bm;
                    decs[ns] = (s >> 3) as u8;
                }
            }
        }
        metric = next;
    }
    let mut out = vec![0u8; nbits];
    let mut s = 0usize;
    for k in (0..nbits).rev() {
        out[k] = (s & 1) as u8;
        s = (s >> 1) | ((dec[k][s] as usize) << 3);
    }
    out
}

pub(crate) fn field(bits: &[u8], from: usize, len: usize) -> u32 {
    bits[from..from + len].iter().fold(0u32, |a, &b| (a << 1) | b as u32)
}

/// Decodes a received BSCH block (soft type-5 bits, positive = 0). Returns
/// the SYNC PDU only when the CRC is exact.
pub fn decode_bsch(soft5: &[f32; BSCH_BITS]) -> Option<SyncPdu> {
    let p = scrambling(BSCH_SCRAMB_INIT, BSCH_BITS);
    // Descramble, then de-interleave: b4(k) = b3(i), k = 1 + (a*i mod K).
    let mut b3 = [0f32; BSCH_BITS];
    for (i, v) in b3.iter_mut().enumerate() {
        let k = (INTERLEAVE_A * (i + 1)) % BSCH_BITS;
        *v = if p[k] == 1 { -soft5[k] } else { soft5[k] };
    }
    // De-puncture into the rate-1/4 mother code.
    let mut mother = vec![0f32; 4 * TYPE2_BITS];
    for (j, &v) in b3.iter().enumerate() {
        mother[punct_index(j)] = v;
    }
    let b2 = viterbi(&mother, TYPE2_BITS);
    if crc16(&b2[..SYNC_BITS + 16]) != CRC_GOOD {
        return None;
    }
    let b = &b2[..SYNC_BITS];
    Some(SyncPdu {
        system_code: field(b, 0, 4) as u8,
        colour_code: field(b, 4, 6) as u8,
        timeslot: field(b, 10, 2) as u8 + 1,
        frame: field(b, 12, 5) as u8,
        multiframe: field(b, 17, 6) as u8,
        // MAC part: sharing mode 2, TS reserved frames 3, U-plane DTX 1,
        // frame 18 extension 1, reserved 1 -> D-MLE-SYNC from bit 31.
        mcc: field(b, 31, 10) as u16,
        mnc: field(b, 41, 14) as u16,
    })
}

/// Test-side encoder: SYNC PDU bits -> type-5 BSCH bits.
#[cfg(test)]
pub(crate) fn encode_bsch(pdu: &[u8; SYNC_BITS]) -> [u8; BSCH_BITS] {
    let mut b2 = pdu.to_vec();
    let fcs = !crc16(pdu);
    b2.extend((0..16).map(|i| ((fcs >> i) & 1) as u8));
    b2.extend([0u8; 4]);
    let mut mother = Vec::with_capacity(4 * TYPE2_BITS);
    let mut s = 0usize;
    for &u in &b2 {
        mother.extend(conv_out(s, u));
        s = ((s << 1) | u as usize) & 15;
    }
    let b3: Vec<u8> = (0..BSCH_BITS).map(|j| mother[punct_index(j)]).collect();
    let p = scrambling(BSCH_SCRAMB_INIT, BSCH_BITS);
    let mut b5 = [0u8; BSCH_BITS];
    for (i, &v) in b3.iter().enumerate() {
        let k = (INTERLEAVE_A * (i + 1)) % BSCH_BITS;
        b5[k] = v ^ p[k];
    }
    b5
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    pub(crate) struct Rng(pub(crate) u64);
    impl Rng {
        pub(crate) fn next(&mut self) -> u64 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            self.0
        }
        pub(crate) fn bit(&mut self) -> u8 {
            (self.next() >> 33) as u8 & 1
        }
        fn uniform(&mut self) -> f64 {
            ((self.next() >> 11) as f64 + 0.5) / (1u64 << 53) as f64
        }
        pub(crate) fn gauss(&mut self) -> f64 {
            (-2.0 * self.uniform().ln()).sqrt() * (2.0 * PI * self.uniform()).cos()
        }
    }

    pub(crate) const ID: NetworkId = NetworkId { mcc: 222, mnc: 10_123, colour_code: 37 };

    pub(crate) fn push(bits: &mut Vec<u8>, v: u32, n: usize) {
        bits.extend((0..n).rev().map(|i| ((v >> i) & 1) as u8));
    }

    pub(crate) fn sync_pdu(id: NetworkId, tn: u8, fnum: u8, mn: u8) -> [u8; SYNC_BITS] {
        let mut b = Vec::new();
        push(&mut b, 0b0011, 4);
        push(&mut b, id.colour_code as u32, 6);
        push(&mut b, (tn - 1) as u32, 2);
        push(&mut b, fnum as u32, 5);
        push(&mut b, mn as u32, 6);
        push(&mut b, 0, 2 + 3 + 1 + 1 + 1);
        push(&mut b, id.mcc as u32, 10);
        push(&mut b, id.mnc as u32, 14);
        push(&mut b, 0b01101, 5);
        b.try_into().unwrap()
    }

    /// Continuous downlink: slot kinds cycle sync, n, p, n; random payload.
    pub(crate) fn downlink_bits(slots: usize, rng: &mut Rng) -> Vec<u8> {
        let mut out = Vec::with_capacity(slots * 510);
        for s in 0..slots {
            let mut b: Vec<u8> = (0..510).map(|_| rng.bit()).collect();
            b[..12].copy_from_slice(&SEQ_Q[10..]);
            b[500..].copy_from_slice(&SEQ_Q[..10]);
            match s % 4 {
                0 => {
                    for (i, v) in b[14..94].iter_mut().enumerate() {
                        *v = u8::from(!(8..72).contains(&i));
                    }
                    let tn = (s % 4) as u8 + 1;
                    let fnum = ((s / 4) % 18) as u8 + 1;
                    let mn = ((s / 72) % 60) as u8 + 1;
                    b[94..214].copy_from_slice(&encode_bsch(&sync_pdu(ID, tn, fnum, mn)));
                    b[214..252].copy_from_slice(&SEQ_Y);
                }
                1 | 3 => b[244..266].copy_from_slice(&SEQ_N),
                _ => b[244..266].copy_from_slice(&SEQ_P),
            }
            out.extend(b);
        }
        out
    }

    /// pi/4-DQPSK with RRC pulses at `fs`, carrier offset, white noise at
    /// `snr_db` in the 18 kHz symbol bandwidth.
    pub(crate) fn modulate(bits: &[u8], fs: f64, offset_hz: f64, snr_db: f64, rng: &mut Rng) -> Vec<Complex32> {
        let mut ph = 0.0f64;
        let syms: Vec<(f64, f64)> = bits
            .chunks(2)
            .map(|c| {
                ph += dibit_phase(c[0], c[1]);
                (ph.cos(), ph.sin())
            })
            .collect();
        let n = (syms.len() as f64 / SYMBOL_RATE * fs) as usize;
        let mut x = Vec::with_capacity(n);
        let mut p = 0.0;
        for i in 0..n {
            let ts = i as f64 / fs * SYMBOL_RATE;
            let k0 = (ts.floor() as i64 - 7).max(0) as usize;
            let k1 = ((ts.ceil() as i64 + 7) as usize).min(syms.len() - 1);
            let (mut re, mut im) = (0.0, 0.0);
            for (k, s) in syms.iter().enumerate().take(k1 + 1).skip(k0) {
                let h = rrc(ts - k as f64, ROLLOFF);
                re += s.0 * h;
                im += s.1 * h;
            }
            let w = 2.0 * PI * offset_hz * i as f64 / fs;
            let (c, s) = (w.cos(), w.sin());
            let v = (re * c - im * s, re * s + im * c);
            p += v.0 * v.0 + v.1 * v.1;
            x.push(v);
        }
        let p = p / n as f64;
        let sigma = (p / 10f64.powf(snr_db / 10.0) * fs / SYMBOL_RATE / 2.0).sqrt();
        x.into_iter().map(|(re, im)| Complex32::new((re + sigma * rng.gauss()) as f32, (im + sigma * rng.gauss()) as f32)).collect()
    }

    fn run(x: &[Complex32], fs: f64) -> TetraStats {
        let mut t = Tetra::new(fs);
        for c in x.chunks(4000) {
            t.process(c);
        }
        t.stats()
    }

    #[test]
    fn bsch_round_trip_and_error_correction() {
        let pdu = sync_pdu(ID, 3, 18, 41);
        let b5 = encode_bsch(&pdu);
        let mut soft = [0f32; BSCH_BITS];
        for (s, &b) in soft.iter_mut().zip(&b5) {
            *s = if b == 0 { 1.0 } else { -1.0 };
        }
        let got = decode_bsch(&soft).expect("clean block");
        assert_eq!(got.network(), ID);
        assert_eq!((got.timeslot, got.frame, got.multiframe), (3, 18, 41));
        // A few spread bit errors are corrected by the code.
        for k in [3, 40, 77, 110] {
            soft[k] = -soft[k];
        }
        assert_eq!(decode_bsch(&soft).map(|p| p.network()), Some(ID));
        // Corrupting the block heavily never yields a wrong identity.
        let mut rng = Rng(99);
        let mut valid = 0;
        for _ in 0..20_000 {
            let r: [f32; BSCH_BITS] = std::array::from_fn(|_| rng.gauss() as f32);
            valid += decode_bsch(&r).is_some() as u32;
        }
        assert!(valid <= 2, "{valid} random blocks passed the CRC");
    }

    #[test]
    fn decodes_network_identity_with_noise_and_offset() {
        let fs = 83_333.333;
        for (offset, snr) in [(1000.0, 15.0), (-2700.0, 15.0), (300.0, 10.0)] {
            let mut rng = Rng(12345);
            let bits = downlink_bits(160, &mut rng);
            let x = modulate(&bits, fs, offset, snr, &mut rng);
            let s = run(&x, fs);
            let bursts: u64 = s.burst_hits.iter().sum();
            assert!(bursts >= 150, "offset {offset}: bursts {bursts} {s:?}");
            assert!(s.bsch_valid + 3 >= s.bsch_tried && s.bsch_valid >= 35, "offset {offset}: {s:?}");
            assert_eq!(s.network, Some(ID), "offset {offset}");
            assert!((s.carrier_offset_hz - offset).abs() < 50.0, "{s:?}");
            let (n, ok) = recognise_piece(&x[40_000..40_000 + (PIECE_SECONDS * fs) as usize], fs);
            assert!(ok, "piece: {n} bursts");
        }
    }

    fn noise_seconds() -> f64 {
        // The full 120 s in release builds (cargo test --release); debug
        // builds are about 30 times slower.
        if cfg!(debug_assertions) { 10.0 } else { 120.0 }
    }

    #[test]
    fn white_noise_gives_no_bsch() {
        let fs = 72_000.0;
        let mut rng = Rng(777);
        let mut t = Tetra::new(fs);
        let mut buf = vec![Complex32::new(0.0, 0.0); 7200];
        for _ in 0..(noise_seconds() * 10.0) as usize {
            for v in &mut buf {
                *v = Complex32::new(rng.gauss() as f32, rng.gauss() as f32) * 0.01;
            }
            t.process(&buf);
        }
        let s = t.stats();
        eprintln!("white noise: {s:?}");
        assert_eq!(s.bsch_valid, 0);
        assert_eq!(s.network, None);
        let (n, ok) = recognise_piece(&buf[..], fs);
        assert!(!ok && n < PIECE_MIN_BURSTS);
    }

    #[test]
    fn four_level_fsk_gives_no_bsch() {
        let fs = 72_000.0;
        let mut rng = Rng(4242);
        let mut t = Tetra::new(fs);
        let mut buf = vec![Complex32::new(0.0, 0.0); 7200];
        let dev = [-1944.0, -648.0, 648.0, 1944.0];
        let spsym = fs / 4800.0;
        let (mut ph, mut f, mut next) = (0.0f64, 0.0f64, 0.0f64);
        let mut i = 0u64;
        for _ in 0..(noise_seconds() * 10.0) as usize {
            for v in &mut buf {
                if i as f64 >= next {
                    f = dev[(rng.next() >> 40) as usize & 3];
                    next += spsym;
                }
                ph = (ph + 2.0 * PI * f / fs) % (2.0 * PI);
                *v = Complex32::new((ph.cos() + 0.05 * rng.gauss()) as f32, (ph.sin() + 0.05 * rng.gauss()) as f32);
                i += 1;
            }
            t.process(&buf);
        }
        let s = t.stats();
        eprintln!("4FSK: {s:?}");
        assert_eq!(s.bsch_valid, 0);
        assert_eq!(s.network, None);
    }
}
