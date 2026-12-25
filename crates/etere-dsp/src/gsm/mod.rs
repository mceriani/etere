//! GSM cell information broadcast in clear on timeslot 0 of a cell's
//! information carrier: frequency-correction burst, synchronisation burst,
//! system information and common control blocks (TS 45.002, 45.003,
//! 44.018).
//!
//! Only timeslot 0 is ever demodulated, with one exception: the four bursts
//! of the public message channel's block (`cb`), on the timeslot SI 4
//! announces, once per 51-multiframe. Before the control channel
//! configuration (SI 3) is known only the blocks at frames 2, 6, 12 and 16
//! of the 51-multiframe are read; when the cell shares timeslot 0 with
//! dedicated channels (CCCH-CONF 1) frames 22-49 are never demodulated,
//! except frames 32..35 when they carry the public message channel.
//! Paging requests and assignments are only counted: no identity of a
//! phone is ever copied out of a block.
//!
//! The result does not depend on how the input is cut into calls: the
//! decoder works by steps at fixed positions of the stream and computes the
//! first stage only where a step needs it.

pub mod burst;
pub mod cb;
pub mod coding;
pub mod freqlist;
pub mod front;
pub mod msg;
pub mod synth;

use burst::{BurstKind, BurstOut, ChannelFilter, Equaliser, ToneDetector};
use coding::{BURST_BITS, FN_MODULUS_U64};
use msg::{IdCounts, Kind, SysInfo};
use num_complex::Complex32;
use std::collections::BTreeMap;

pub use coding::FN_MODULUS;

/// Symbol rate (Hz).
pub const SYMBOL_RATE: f64 = 1625e3 / 6.0;
/// Symbols per TDMA frame.
pub const FRAME_SYMBOLS: f64 = 1250.0;
/// Symbols per timeslot.
pub const TIMESLOT_SYMBOLS: f64 = 156.25;
/// Without a valid synchronisation burst or block for this long the cell is lost (s).
pub const LOSS_S: f64 = 3.0;
/// Searching this long without lock: no cell information on this carrier (s).
pub const NO_CELL_S: f64 = 3.0;

/// Nearest carrier of the 200 kHz raster.
pub fn raster(hz: f64) -> f64 {
    (hz / 200e3).round() * 200e3
}

/// Channel number of a downlink carrier, if it is in a known band.
pub fn arfcn_of(hz: f64) -> Option<u16> {
    let k = (raster(hz) / 200e3).round() as i64; // units of 200 kHz
    // 935.0 MHz = 4675; 1805.2 MHz = 9026.
    let n = k - 4675;
    if (0..=124).contains(&n) {
        return Some(n as u16);
    }
    if (-69..=-1).contains(&n) {
        return Some((1024 + n) as u16);
    }
    let d = k - 9026;
    if (0..=373).contains(&d) {
        return Some((512 + d) as u16);
    }
    None
}

/// Downlink frequency of a channel number (Hz), if known.
pub fn freq_of(arfcn: u16) -> Option<f64> {
    let n = arfcn as f64;
    match arfcn {
        0..=124 => Some(935e6 + 200e3 * n),
        955..=1023 => Some(935e6 + 200e3 * (n - 1024.0)),
        512..=885 => Some(1805.2e6 + 200e3 * (n - 512.0)),
        _ => None,
    }
}

/// Channel of the 1800 MHz band.
pub fn is_1800(arfcn: u16) -> bool {
    (512..=885).contains(&arfcn)
}

/// "949.0 MHz" or "channel n".
pub fn channel_text(arfcn: u16) -> String {
    match freq_of(arfcn) {
        Some(f) => format!("{:.1} MHz", f / 1e6),
        None => format!("channel {arfcn}"),
    }
}

/// Maximum power of the phones (dBm) of a power code (TS 45.005).
pub fn max_power_dbm(code: u8, band_1800: bool) -> i32 {
    let n = code as i32;
    if band_1800 {
        match n {
            0..=15 => 30 - 2 * n,
            16..=28 => 0,
            29 => 36,
            30 => 34,
            _ => 32,
        }
    } else {
        match n {
            0..=2 => 39,
            3..=19 => 43 - 2 * n,
            _ => 5,
        }
    }
}

/// Minimum access level (dBm) of a level code.
pub fn rxlev_dbm(code: u8) -> i32 {
    -110 + code as i32
}

/// "Italy" etc. for the country codes the program knows.
pub fn country_name(mcc: u16) -> Option<&'static str> {
    Some(match mcc {
        222 => "Italy",
        228 => "Switzerland",
        208 => "France",
        232 => "Austria",
        262 => "Germany",
        293 => "Slovenia",
        292 => "San Marino",
        1 => "test network",
        _ => return None,
    })
}

/// Operator name for the network codes the program knows.
pub fn operator_name(mcc: u16, mnc: u16) -> Option<&'static str> {
    if mcc != 222 {
        return None;
    }
    Some(match mnc {
        1 => "TIM",
        10 => "Vodafone",
        50 => "Iliad",
        88 | 99 => "WindTre",
        30 => "RFI (railways)",
        _ => return None,
    })
}

#[derive(Clone, Copy, Debug)]
pub struct GsmConfig {
    /// Input sampling rate (Hz).
    pub rate: f64,
    /// Centre of the input (Hz).
    pub centre_hz: f64,
    /// Requested frequency, as an offset from the centre (Hz): the carrier
    /// read is the raster carrier nearest to centre + offset.
    pub offset_hz: f64,
}

impl GsmConfig {
    pub fn new(rate: f64, centre_hz: f64, offset_hz: f64) -> Self {
        GsmConfig { rate, centre_hz, offset_hz }
    }

    /// Carrier read (Hz).
    pub fn carrier_hz(&self) -> f64 {
        raster(self.centre_hz + self.offset_hz)
    }
}

/// State of the decoder.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum State {
    Searching,
    Locked,
    /// Reported once when a locked cell is lost; the decoder searches again.
    Lost,
}

impl State {
    pub fn label(self) -> &'static str {
        match self {
            State::Searching => "searching",
            State::Locked => "locked",
            State::Lost => "lost",
        }
    }
}

/// A block with a valid check. Octets are kept only for system information.
#[derive(Clone, Debug, PartialEq)]
pub struct GsmBlock {
    /// Frame number of the first burst.
    pub fn_: u32,
    /// Stream time of the first burst (s).
    pub time: f64,
    pub kind: Kind,
    /// Identities paged (counts only).
    pub ids: IdCounts,
    /// The 23 octets, system information only.
    pub octets: Option<[u8; 23]>,
}

impl GsmBlock {
    /// The `--blocks` line (`block <fn> <time> <kind> <ids>`).
    pub fn line(&self) -> String {
        format!("block {} {:.4} {} {}", self.fn_, self.time, self.kind.label(), self.ids.label())
    }
}

#[derive(Clone, Debug, PartialEq)]
pub enum GsmEvent {
    State { time: f64, state: State },
    /// Searching for `NO_CELL_S` without lock.
    NoCell { time: f64 },
    /// Valid synchronisation burst.
    Sync { time: f64, fn_: u32, bsic: u8 },
    Block(GsmBlock),
    /// Valid block of the public message channel.
    CbBlock(cb::CbBlock),
    /// A page of a public message.
    CbPage(cb::CbPage),
    /// A public message became listed (new message or new update).
    CbListed(cb::CbListed),
}

/// A value with the stream time it was last read.
#[derive(Clone, Debug, PartialEq)]
pub struct Stamped<T> {
    pub value: T,
    pub time: f64,
}

/// Counters of the decoder.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct GsmStats {
    pub tones_found: u64,
    pub sync_valid: u64,
    pub sync_tried: u64,
    pub blocks_valid: u64,
    pub blocks_read: u64,
    pub train_errors: u64,
    pub train_bits: u64,
    /// Synchronisation bursts read while locked: frame number and colour as expected / not.
    pub fn_consistent: u64,
    pub fn_inconsistent: u64,
    /// Public message channel: blocks read, valid, of them message
    /// protocol (LPD 01) and other protocol.
    pub cb_read: u64,
    pub cb_valid: u64,
    pub cb_public: u64,
    pub cb_other: u64,
    /// Stream time spent searching and locked (s).
    pub searching_s: f64,
    pub locked_s: f64,
}

/// Everything read from the cell (kept when the cell is lost, until cleared).
#[derive(Clone, Debug, Default, PartialEq)]
pub struct CellInfo {
    /// Colour code (BSIC) and last frame number.
    pub sync: Option<Stamped<(u8, u32)>>,
    pub si1: Option<Stamped<msg::Si1>>,
    pub si2: Option<Stamped<msg::Si2x>>,
    pub si2bis: Option<Stamped<msg::Si2x>>,
    pub si2ter: Option<Stamped<msg::Si2x>>,
    pub si2quater: Option<Stamped<msg::Si2quater>>,
    pub si3: Option<Stamped<msg::Si3>>,
    pub si4: Option<Stamped<msg::Si4>>,
    pub si13: Option<Stamped<msg::Si13>>,
    /// Messages by kind.
    pub kinds: BTreeMap<Kind, u64>,
    /// Identities paged, by type.
    pub ids: IdCounts,
    /// Immediate assignments of all three kinds.
    pub assignments: u64,
    /// Mean frequency error of the carrier (Hz) and number of measurements.
    pub freq_err_sum: f64,
    pub freq_err_n: u64,
    /// Sums of signal and noise power of the bursts read (for S/N).
    pub sig_sum: f64,
    pub noise_sum: f64,
    pub snr_n: u64,
    /// Public messages read (forgotten with the rest).
    pub cb: cb::CbStore,
}

impl CellInfo {
    /// Neighbour carriers: union of SI 2, 2bis, 2ter, sorted.
    pub fn neighbours(&self) -> Vec<u16> {
        let mut v: Vec<u16> = [&self.si2, &self.si2bis, &self.si2ter].iter().filter_map(|s| s.as_ref()).flat_map(|s| s.value.neighbours.arfcns.iter().copied()).collect();
        v.sort_unstable();
        v.dedup();
        v
    }

    /// Mean carrier error (Hz).
    pub fn freq_error_hz(&self) -> Option<f64> {
        (self.freq_err_n > 0).then(|| self.freq_err_sum / self.freq_err_n as f64)
    }
}

/// Block start frames of the 51-multiframe (BCCH at 2, CCCH after).
const BLOCK_STARTS: [u64; 10] = [2, 6, 12, 16, 22, 26, 32, 36, 42, 46];

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Ccch {
    /// SI 3 not read yet: only 2, 6, 12, 16.
    Unknown,
    Separate,
    /// Timeslot 0 shared with dedicated channels: only 2, 6, 12, 16.
    Combined,
}

#[derive(Clone, Copy, Debug)]
enum Mode {
    Search,
    /// Synchronisation burst expected at this Fi position; `first` holds the
    /// first valid one (BSIC, frame number) until the next confirms it.
    Acquire { t0: f64, first: Option<(u8, u32)> },
    Locked,
}

struct PendingBlock {
    start: u64,
    soft: [[f32; 114]; 4],
    have: u8,
}

/// Search samples per step.
const SEARCH_STEP: u64 = 1024;
/// Symbols searched around the expected position.
const ACQ_SEARCH: i32 = 12;
const SYNC_SEARCH: i32 = 3;
const NORMAL_SEARCH: i32 = 2;

pub struct GsmDecoder {
    cfg: GsmConfig,
    carrier_hz: f64,
    fe: front::FrontEnd,
    fi: f64,
    cf: ChannelFilter,
    eq: Equaliser,
    tone: ToneDetector,
    mode: Mode,
    /// Carrier error (Hz, in the receiver's units).
    f_err: f64,
    /// Timing: TS 0 of frame `f_ref` starts at Fi position `t_ref`.
    t_ref: f64,
    f_ref: u64,
    next_frame: u64,
    last_good: f64,
    bsic: u8,
    ccch: Ccch,
    block: Option<PendingBlock>,
    search_since: f64,
    no_cell_sent: bool,
    started: bool,
    /// Fi position up to which the stream time has been accounted.
    accounted: f64,
    stats: GsmStats,
    info: CellInfo,
    /// Times everything read was forgotten because another cell appeared.
    forgotten: u64,
    /// Public message channel: where it is read, the block being read, the
    /// frame whose channel burst is the next step, pages being collected.
    cb: cb::CbChannel,
    cb_block: Option<PendingBlock>,
    cb_frame: Option<u64>,
    cb_asm: cb::Assembler,
    scratch: Vec<Complex32>,
    sym: Vec<Complex32>,
}

impl GsmDecoder {
    pub fn new(cfg: GsmConfig) -> Self {
        let carrier_hz = cfg.carrier_hz();
        let fe = front::FrontEnd::new(cfg.rate, carrier_hz - cfg.centre_hz);
        let fi = fe.fi();
        GsmDecoder {
            cfg,
            carrier_hz,
            fe,
            fi,
            cf: ChannelFilter::new(fi),
            eq: Equaliser::new(),
            tone: ToneDetector::new(fi / 2.0, 0),
            mode: Mode::Search,
            f_err: 0.0,
            t_ref: 0.0,
            f_ref: 0,
            next_frame: 0,
            last_good: 0.0,
            bsic: 0,
            ccch: Ccch::Unknown,
            block: None,
            search_since: 0.0,
            no_cell_sent: false,
            started: false,
            accounted: 0.0,
            stats: GsmStats::default(),
            info: CellInfo::default(),
            forgotten: 0,
            cb: cb::CbChannel::NotAnnounced,
            cb_block: None,
            cb_frame: None,
            cb_asm: cb::Assembler::default(),
            scratch: Vec::new(),
            sym: Vec::new(),
        }
    }

    pub fn config(&self) -> &GsmConfig {
        &self.cfg
    }

    /// Carrier read (Hz).
    pub fn carrier_hz(&self) -> f64 {
        self.carrier_hz
    }

    pub fn arfcn(&self) -> Option<u16> {
        arfcn_of(self.carrier_hz)
    }

    pub fn state(&self) -> State {
        match self.mode {
            Mode::Locked => State::Locked,
            _ => State::Searching,
        }
    }

    pub fn stats(&self) -> GsmStats {
        self.stats
    }

    pub fn info(&self) -> &CellInfo {
        &self.info
    }

    /// Forgets everything read (the decoder state is not changed).
    pub fn clear(&mut self) {
        self.info = CellInfo::default();
        self.update_cb();
    }

    /// The public message channel as read from SI 4 (and SI 3).
    pub fn cb_channel(&self) -> cb::CbChannel {
        self.cb
    }

    /// Follows SI 4 / SI 3: a new description starts the channel again.
    fn update_cb(&mut self) {
        let c = cb::channel_of(&self.info, self.arfcn());
        if c != self.cb {
            self.cb = c;
            self.cb_reset();
        }
    }

    /// Drops the channel's block being read and the pages being collected.
    fn cb_reset(&mut self) {
        self.cb_block = None;
        self.cb_frame = None;
        self.cb_asm.reset();
    }

    /// Frame `f` carries a burst of the public message channel's block.
    fn is_cb_frame(&self, f: u64) -> bool {
        match self.cb {
            cb::CbChannel::Read { first, .. } => (first as u64..first as u64 + 4).contains(&(f % 51)),
            _ => false,
        }
    }

    /// Fi position of the channel's burst in frame `f`.
    fn cb_start(&self, f: u64) -> f64 {
        let ts = match self.cb {
            cb::CbChannel::Read { timeslot, .. } => timeslot as f64,
            _ => 0.0,
        };
        self.frame_start(f) + ts * TIMESLOT_SYMBOLS * self.t_sym()
    }

    /// How many times everything read was forgotten because another cell
    /// appeared on the carrier (other colour code at lock, or SI 3 / SI 4
    /// with another network, area or cell).
    pub fn forgotten(&self) -> u64 {
        self.forgotten
    }

    fn forget_other_cell(&mut self) {
        self.info = CellInfo::default();
        self.forgotten += 1;
        self.update_cb();
    }

    /// The stream has a hole (input lost): back to searching at once from
    /// the newest input, keeping everything read. A lock is reported lost.
    pub fn resync(&mut self, out: &mut Vec<GsmEvent>) {
        let m = (self.fe.input_end().max(0) as u64 / self.fe.decim() as u64).max(self.fe.next());
        let pos = m as f64;
        let time = self.time_of(pos).max(0.0);
        let was = std::mem::replace(&mut self.mode, Mode::Search);
        if matches!(was, Mode::Locked) {
            out.push(GsmEvent::State { time, state: State::Lost });
            out.push(GsmEvent::State { time, state: State::Searching });
            self.search_since = pos;
            self.no_cell_sent = false;
        }
        self.block = None;
        self.ccch = Ccch::Unknown;
        self.cb_reset();
        self.tone.restart(m.div_ceil(2));
    }

    /// Receiver oscillator error (ppm, positive = fast), from the mean carrier error.
    pub fn receiver_ppm(&self) -> Option<f64> {
        self.info.freq_error_hz().map(|e| -e / self.carrier_hz * 1e6)
    }

    /// Signal-to-noise ratio in the symbol-rate bandwidth (dB).
    pub fn snr_db(&self) -> Option<f64> {
        (self.info.snr_n > 0 && self.info.noise_sum > 0.0).then(|| 10.0 * (self.info.sig_sum / self.info.noise_sum * self.cf.noise_bw / SYMBOL_RATE).log10())
    }

    /// Interleaved signed 8-bit IQ.
    pub fn process_iq(&mut self, iq: &[i8], out: &mut Vec<GsmEvent>) {
        self.fe.push_iq(iq);
        self.pump(out);
    }

    /// Complex baseband (full scale = 1).
    pub fn process(&mut self, x: &[Complex32], out: &mut Vec<GsmEvent>) {
        self.fe.push_c32(x);
        self.pump(out);
    }

    /// End of the input (an incomplete step is dropped).
    pub fn flush(&mut self, _out: &mut Vec<GsmEvent>) {}

    fn time_of(&self, fi_pos: f64) -> f64 {
        self.fe.input_position(fi_pos) / self.cfg.rate
    }

    /// Fi samples per symbol, corrected by the receiver error.
    fn t_sym(&self) -> f64 {
        let eps = -self.f_err / self.carrier_hz.max(1.0);
        self.fi / SYMBOL_RATE * (1.0 + eps)
    }

    fn frame_start(&self, f: u64) -> f64 {
        self.t_ref + (f as f64 - self.f_ref as f64) * FRAME_SYMBOLS * self.t_sym()
    }

    fn burst_window(&self, t0: f64, search: i32) -> (u64, u64) {
        let t = self.t_sym();
        let margin = (search + 6) as f64;
        let lo = (t0 - margin * t).floor() - burst::HALF as f64 - 2.0;
        let hi = (t0 + (BURST_BITS as f64 + margin) * t).ceil() + burst::HALF as f64 + 2.0;
        (lo.max(0.0) as u64, hi.max(0.0) as u64)
    }

    /// Fi range the next step needs.
    fn need(&mut self) -> (u64, u64) {
        match self.mode {
            Mode::Search => {
                let n = self.tone.n;
                ((2 * n).saturating_sub(burst::HALF as u64 + 2), 2 * (n + SEARCH_STEP) + burst::HALF as u64 + 2)
            }
            Mode::Acquire { t0, .. } => self.burst_window(t0, ACQ_SEARCH),
            Mode::Locked => {
                if let Some(f) = self.cb_frame {
                    return self.burst_window(self.cb_start(f), NORMAL_SEARCH);
                }
                let f = self.advance_to_interesting();
                let t0 = self.frame_start(f);
                self.burst_window(t0, SYNC_SEARCH.max(NORMAL_SEARCH))
            }
        }
    }

    fn pump(&mut self, out: &mut Vec<GsmEvent>) {
        if !self.started {
            self.started = true;
            out.push(GsmEvent::State { time: 0.0, state: State::Searching });
        }
        loop {
            let (lo, hi) = self.need();
            if !self.fe.produce(lo, hi) {
                break;
            }
            self.fe.discard_before(lo);
            let mode_locked = matches!(self.mode, Mode::Locked);
            match self.mode {
                Mode::Search => self.search_step(lo, hi, out),
                Mode::Acquire { t0, first } => self.acquire_step(t0, first, lo, hi, out),
                Mode::Locked => self.locked_step(lo, hi, out),
            }
            let reached = hi as f64;
            if reached > self.accounted {
                let d = (reached - self.accounted) / self.fi;
                if mode_locked {
                    self.stats.locked_s += d;
                } else {
                    self.stats.searching_s += d;
                }
                self.accounted = reached;
            }
        }
    }

    /// Copies Fi samples `lo..hi` into the scratch buffer, shifted by the
    /// carrier error when `correct`.
    fn fill_scratch(&mut self, lo: u64, hi: u64, correct: bool) {
        self.scratch.clear();
        let w = -2.0 * std::f64::consts::PI * self.f_err / self.fi;
        let ph0 = if correct { -2.0 * std::f64::consts::PI * ((self.f_err / self.fi * lo as f64).fract()) } else { 0.0 };
        let (mut c, s) = ((ph0.cos(), ph0.sin()), (w.cos(), w.sin()));
        for m in lo..hi {
            let v = self.fe.y(m);
            if correct {
                self.scratch.push(v * Complex32::new(c.0 as f32, c.1 as f32));
                c = (c.0 * s.0 - c.1 * s.1, c.0 * s.1 + c.1 * s.0);
            } else {
                self.scratch.push(v);
            }
        }
    }

    fn search_step(&mut self, lo: u64, hi: u64, out: &mut Vec<GsmEvent>) {
        self.fill_scratch(lo, hi, false);
        let n0 = self.tone.n;
        for n in n0..n0 + SEARCH_STEP {
            let v = self.cf.at(&self.scratch, (2 * n - lo) as f64);
            if let Some(t) = self.tone.push(v) {
                self.stats.tones_found += 1;
                self.f_err = t.error_hz;
                let ts = self.t_sym();
                let start = 2.0 * t.centre - 73.5 * ts;
                self.mode = Mode::Acquire { t0: start + FRAME_SYMBOLS * ts, first: None };
                return;
            }
        }
        let pos = 2.0 * self.tone.n as f64;
        if !self.no_cell_sent && pos - self.search_since > NO_CELL_S * self.fi {
            self.no_cell_sent = true;
            out.push(GsmEvent::NoCell { time: self.time_of(pos) });
        }
    }

    /// Symbol-spaced, derotated samples of a burst starting at Fi position
    /// `t0`, with `margin` symbols on each side, into `self.sym`.
    fn symbols(&mut self, t0: f64, lo: u64, margin: usize) {
        let t = self.t_sym();
        self.sym.clear();
        for j in 0..BURST_BITS + 2 * margin {
            let i = j as i64 - margin as i64;
            let v = self.cf.at(&self.scratch, t0 + i as f64 * t - lo as f64);
            // Remove +90 degrees per symbol.
            let r = match i.rem_euclid(4) {
                0 => v,
                1 => Complex32::new(v.im, -v.re),
                2 => -v,
                _ => Complex32::new(-v.im, v.re),
            };
            self.sym.push(r);
        }
    }

    fn demod(&mut self, t0: f64, lo: u64, hi: u64, kind: BurstKind, search: i32) -> Option<BurstOut> {
        let o = self.demod_raw(t0, lo, hi, kind, search)?;
        self.stats.train_errors += o.train_errors as u64;
        self.stats.train_bits += o.train_bits as u64;
        Some(o)
    }

    /// A burst without touching the counters of timeslot 0.
    fn demod_raw(&mut self, t0: f64, lo: u64, hi: u64, kind: BurstKind, search: i32) -> Option<BurstOut> {
        self.fill_scratch(lo, hi, true);
        let margin = search as usize + 4;
        self.symbols(t0, lo, margin);
        self.eq.demod(&self.sym, margin, kind, search)
    }

    /// Decodes the synchronisation channel: (BSIC, frame number).
    fn decode_sch(o: &BurstOut) -> Option<(u8, u32)> {
        let soft: Vec<f32> = (0..78).map(|k| o.soft[coding::sb_position(k)]).collect();
        let mut u = [0u8; 39];
        let errs = coding::viterbi(&soft, &mut u);
        if errs > 16 || u[35..].iter().any(|&b| b != 0) || !coding::sch_parity_ok(&u) {
            return None;
        }
        let (bsic, f) = coding::sch_info_parse(&u[..25]);
        matches!(f % 51, 1 | 11 | 21 | 31 | 41).then_some((bsic, f))
    }

    /// A synchronisation burst after a tone. The first valid one is only a
    /// candidate (its 10-bit check passes by chance about once in a thousand
    /// tries): the cell is locked when the next one, ten or eleven frames
    /// later, carries the same colour code and the expected frame number.
    fn acquire_step(&mut self, t0: f64, first: Option<(u8, u32)>, lo: u64, hi: u64, out: &mut Vec<GsmEvent>) {
        self.stats.sync_tried += 1;
        let res = self.demod(t0, lo, hi, BurstKind::Sync, ACQ_SEARCH);
        let ok = res.as_ref().filter(|o| o.snr() > 1.0).and_then(|o| Self::decode_sch(o).map(|v| (o.clone(), v)));
        if let Some((o, (bsic, f))) = ok {
            let confirmed = match first {
                None => false,
                Some((b0, f0)) => b0 == bsic && f == Self::next_sch_frame(f0),
            };
            let ts = self.t_sym();
            let t_ref = t0 + o.timing as f64 * ts;
            if !confirmed && first.is_none() {
                // Candidate: look at the next synchronisation burst.
                let gap = (Self::next_sch_frame(f) as u64 + FN_MODULUS_U64 - f as u64) % FN_MODULUS_U64;
                self.mode = Mode::Acquire { t0: t_ref + gap as f64 * FRAME_SYMBOLS * ts, first: Some((bsic, f)) };
                return;
            }
            if confirmed {
                if self.info.sync.as_ref().is_some_and(|s| s.value.0 != bsic) {
                    self.forget_other_cell();
                }
                self.stats.sync_valid += 2;
                self.t_ref = t_ref;
                self.f_ref = f as u64;
                self.next_frame = f as u64 + 1;
                self.last_good = self.t_ref;
                self.bsic = bsic;
                self.ccch = Ccch::Unknown;
                self.block = None;
                self.cb_reset();
                self.mode = Mode::Locked;
                let time = self.time_of(self.t_ref);
                self.add_snr(&o);
                self.info.sync = Some(Stamped { value: (bsic, f), time });
                out.push(GsmEvent::State { time, state: State::Locked });
                out.push(GsmEvent::Sync { time, fn_: f, bsic });
                return;
            }
        }
        // Back to searching after the window.
        self.mode = Mode::Search;
        self.tone.restart(hi.div_ceil(2));
    }

    fn add_snr(&mut self, o: &BurstOut) {
        self.info.sig_sum += o.power as f64;
        self.info.noise_sum += o.noise as f64;
        self.info.snr_n += 1;
    }

    fn block_allowed(&self, start_t3: u64) -> bool {
        match self.ccch {
            Ccch::Separate => true,
            Ccch::Unknown | Ccch::Combined => start_t3 <= 16,
        }
    }

    /// Frame number of the synchronisation burst after the one in frame `f`.
    fn next_sch_frame(f: u32) -> u32 {
        let gap = if f % 51 == 41 { 11 } else { 10 };
        ((f as u64 + gap) % FN_MODULUS_U64) as u32
    }

    /// Frame of the next locked step (from `next_frame` on).
    fn advance_to_interesting(&mut self) -> u64 {
        loop {
            let f = self.next_frame;
            let t3 = f % 51;
            if t3 != 50 && (t3.is_multiple_of(10) || t3 % 10 == 1) {
                return f;
            }
            if let Some(b) = &self.block {
                if f >= b.start && f < b.start + 4 {
                    return f;
                }
            }
            if BLOCK_STARTS.contains(&t3) && self.block_allowed(t3) {
                return f;
            }
            if self.is_cb_frame(f) {
                return f;
            }
            self.next_frame += 1;
        }
    }

    fn update_timing(&mut self, f: u64, t0: f64, o: &BurstOut, gain: f64) {
        if o.snr() < 2.0 || o.timing.abs() > 2.5 {
            return;
        }
        self.t_ref = t0 + gain * o.timing as f64 * self.t_sym();
        self.f_ref = f;
    }

    fn locked_step(&mut self, lo: u64, hi: u64, out: &mut Vec<GsmEvent>) {
        if let Some(f) = self.cb_frame.take() {
            self.cb_step(f, lo, hi, out);
            return;
        }
        let f = self.next_frame;
        self.next_frame += 1;
        let t0 = self.frame_start(f);
        if t0 - self.last_good > LOSS_S * self.fi {
            let time = self.time_of(t0);
            out.push(GsmEvent::State { time, state: State::Lost });
            out.push(GsmEvent::State { time, state: State::Searching });
            self.mode = Mode::Search;
            self.block = None;
            self.ccch = Ccch::Unknown;
            self.search_since = t0;
            self.no_cell_sent = false;
            self.cb_reset();
            self.tone.restart((t0 / 2.0).ceil() as u64);
            return;
        }
        if self.is_cb_frame(f) {
            // The channel's burst of this frame is the next step.
            self.cb_frame = Some(f);
        }
        let t3 = f % 51;
        if t3.is_multiple_of(10) && t3 != 50 {
            self.measure_tone(t0, lo, hi);
            return;
        }
        if t3 % 10 == 1 && t3 != 51 {
            self.stats.sync_tried += 1;
            let Some(o) = self.demod(t0, lo, hi, BurstKind::Sync, SYNC_SEARCH) else { return };
            if let Some((bsic, fnum)) = Self::decode_sch(&o) {
                if bsic == self.bsic && fnum as u64 == f % FN_MODULUS_U64 {
                    self.stats.sync_valid += 1;
                    self.stats.fn_consistent += 1;
                    self.update_timing(f, t0, &o, 0.5);
                    self.last_good = t0;
                    self.add_snr(&o);
                    let time = self.time_of(t0);
                    self.info.sync = Some(Stamped { value: (bsic, fnum), time });
                    out.push(GsmEvent::Sync { time, fn_: fnum, bsic });
                } else {
                    self.stats.fn_inconsistent += 1;
                }
            }
            return;
        }
        // A burst of a block.
        if BLOCK_STARTS.contains(&t3) && self.block.as_ref().is_none_or(|b| f >= b.start + 4) {
            if !self.block_allowed(t3) {
                return;
            }
            self.block = Some(PendingBlock { start: f, soft: [[0.0; 114]; 4], have: 0 });
        }
        let Some(start) = self.block.as_ref().map(|b| b.start) else { return };
        let k = (f - start) as usize;
        if k >= 4 {
            self.block = None;
            return;
        }
        let tsc = self.bsic & 7;
        let res = self.demod(t0, lo, hi, BurstKind::Normal(tsc), NORMAL_SEARCH);
        if let Some(o) = &res {
            self.update_timing(f, t0, o, 0.3);
            if let Some(b) = self.block.as_mut() {
                for (j, v) in b.soft[k].iter_mut().enumerate() {
                    *v = o.soft[coding::nb_position(j)];
                }
                b.have |= 1 << k;
            }
        }
        if k == 3 {
            let b = self.block.take().expect("pending block");
            self.decode_block(b, res.as_ref(), out);
        }
    }

    fn measure_tone(&mut self, t0: f64, lo: u64, hi: u64) {
        self.fill_scratch(lo, hi, true);
        let margin = (SYNC_SEARCH + 4) as usize;
        self.symbols(t0, lo, margin);
        let s = &self.sym[margin + 8..margin + 140];
        let (mut a1, mut a8, mut e) = (Complex32::new(0.0, 0.0), Complex32::new(0.0, 0.0), 0f32);
        for i in 8..s.len() {
            a1 += s[i] * s[i - 1].conj();
            a8 += s[i] * s[i - 8].conj();
            e += s[i].norm_sqr();
        }
        if e <= 0.0 || a1.norm() / e < 0.6 {
            return;
        }
        let ts = self.t_sym() / self.fi;
        let res = a8.arg() as f64 / (2.0 * std::f64::consts::PI * 8.0 * ts);
        if res.abs() > 3000.0 {
            return;
        }
        self.f_err += 0.5 * res;
        self.info.freq_err_sum += self.f_err + 0.5 * res;
        self.info.freq_err_n += 1;
    }

    fn decode_block(&mut self, b: PendingBlock, last: Option<&BurstOut>, out: &mut Vec<GsmEvent>) {
        self.stats.blocks_read += 1;
        if b.have != 15 {
            return;
        }
        let mut c = [0f32; 456];
        coding::deinterleave(&b.soft, &mut c);
        let mut u = [0u8; 228];
        coding::viterbi(&c, &mut u);
        if u[224..].iter().any(|&x| x != 0) || !coding::fire_ok(&u) {
            return;
        }
        let mut octets = coding::bits_to_octets(&u);
        u.fill(0);
        self.stats.blocks_valid += 1;
        let t0 = self.frame_start(b.start);
        self.last_good = self.frame_start(b.start + 3);
        if let Some(o) = last {
            self.add_snr(o);
        }
        let time = self.time_of(t0);
        let fn_ = (b.start % FN_MODULUS_U64) as u32;
        let kind = msg::classify(&octets);
        let ids = msg::paging_counts(&octets).unwrap_or_default();
        // System information first: it may show that another cell is here
        // (everything read before is then forgotten, this block counts).
        let keep = kind.is_system_information();
        if keep {
            if let Some(si) = msg::parse_si(&octets) {
                self.store_si(si, time);
            }
        }
        *self.info.kinds.entry(kind).or_insert(0) += 1;
        self.info.ids.add(&ids);
        if kind.is_assignment() {
            self.info.assignments += 1;
        }
        let block = GsmBlock { fn_, time, kind, ids, octets: keep.then_some(octets) };
        // Nothing of a non-system-information block stays in memory.
        octets.fill(0);
        out.push(GsmEvent::Block(block));
    }

    fn store_si(&mut self, si: SysInfo, time: f64) {
        // Another network, area or cell: what was read belongs to another cell.
        let other = |a: &msg::Lai, b: &msg::Lai| (a.mcc, a.mnc, a.mnc_digits, a.lac) != (b.mcc, b.mnc, b.mnc_digits, b.lac);
        let changed = match &si {
            SysInfo::Si3(v) => {
                self.info.si3.as_ref().is_some_and(|s| s.value.cell_id != v.cell_id || other(&s.value.lai, &v.lai))
                    || self.info.si4.as_ref().is_some_and(|s| other(&s.value.lai, &v.lai))
            }
            SysInfo::Si4(v) => self.info.si3.as_ref().is_some_and(|s| other(&s.value.lai, &v.lai)) || self.info.si4.as_ref().is_some_and(|s| other(&s.value.lai, &v.lai)),
            _ => false,
        };
        if changed {
            let sync = self.info.sync.take();
            self.forget_other_cell();
            self.info.sync = sync;
        }
        let i = &mut self.info;
        match si {
            SysInfo::Si1(v) => i.si1 = Some(Stamped { value: v, time }),
            SysInfo::Si2(v) => i.si2 = Some(Stamped { value: v, time }),
            SysInfo::Si2bis(v) => i.si2bis = Some(Stamped { value: v, time }),
            SysInfo::Si2ter(v) => i.si2ter = Some(Stamped { value: v, time }),
            SysInfo::Si2quater(v) => i.si2quater = Some(Stamped { value: v, time }),
            SysInfo::Si3(v) => {
                self.ccch = if v.control.combined() { Ccch::Combined } else { Ccch::Separate };
                i.si3 = Some(Stamped { value: v, time });
            }
            SysInfo::Si4(v) => i.si4 = Some(Stamped { value: v, time }),
            SysInfo::Si13(v) => i.si13 = Some(Stamped { value: v, time }),
        }
        self.update_cb();
    }

    /// One burst of the public message channel's block (frame `f`). Only the
    /// four bursts of that block are ever demodulated on its timeslot.
    fn cb_step(&mut self, f: u64, lo: u64, hi: u64, out: &mut Vec<GsmEvent>) {
        let (tsc, first) = match self.cb {
            cb::CbChannel::Read { tsc, first, .. } => (tsc, first as u64),
            _ => return,
        };
        let Some(k) = (f % 51).checked_sub(first).filter(|&k| k < 4) else { return };
        if k == 0 {
            self.cb_block = Some(PendingBlock { start: f, soft: [[0.0; 114]; 4], have: 0 });
        }
        if self.cb_block.as_ref().is_none_or(|b| f != b.start + k) {
            self.cb_block = None;
            return;
        }
        let t0 = self.cb_start(f);
        if let Some(o) = self.demod_raw(t0, lo, hi, BurstKind::Normal(tsc), NORMAL_SEARCH) {
            if let Some(b) = self.cb_block.as_mut() {
                for (j, v) in b.soft[k as usize].iter_mut().enumerate() {
                    *v = o.soft[coding::nb_position(j)];
                }
                b.have |= 1 << k;
            }
        }
        if k == 3 {
            if let Some(b) = self.cb_block.take() {
                self.decode_cb_block(b, out);
            }
        }
    }

    fn decode_cb_block(&mut self, b: PendingBlock, out: &mut Vec<GsmEvent>) {
        self.stats.cb_read += 1;
        let fn_ = (b.start % FN_MODULUS_U64) as u32;
        let chan = if cb::tb_of(fn_) < 4 { cb::CbChan::Basic } else { cb::CbChan::Ext };
        let mut octets = None;
        if b.have == 15 {
            let mut c = [0f32; 456];
            coding::deinterleave(&b.soft, &mut c);
            let mut u = [0u8; 228];
            coding::viterbi(&c, &mut u);
            if u[224..].iter().all(|&x| x == 0) && coding::fire_ok(&u) {
                octets = Some(coding::bits_to_octets(&u));
            }
            u.fill(0);
        }
        let Some(mut o) = octets else {
            // A failed block ends the page being collected.
            self.cb_asm.end(chan);
            return;
        };
        self.stats.cb_valid += 1;
        let time = self.time_of(self.cb_start(b.start));
        self.info.cb.valid_block(time);
        let block_type = o[0];
        let kind = cb::CbKind::of(block_type);
        if kind == cb::CbKind::Other {
            // Another protocol: only its first octet was looked at.
            o.fill(0);
            self.stats.cb_other += 1;
            self.cb_asm.end(chan);
            out.push(GsmEvent::CbBlock(cb::CbBlock { fn_, time, chan, block_type, kind, octets: None }));
            return;
        }
        self.stats.cb_public += 1;
        out.push(GsmEvent::CbBlock(cb::CbBlock { fn_, time, chan, block_type, kind, octets: kind.seq().map(|_| o) }));
        if let Some(p) = self.cb_asm.push(fn_, &o).and_then(|p| cb::CbPage::parse(&p, fn_, time, chan)) {
            if let Some(l) = self.info.cb.add(&p) {
                out.push(GsmEvent::CbPage(p));
                out.push(GsmEvent::CbListed(l));
            } else {
                out.push(GsmEvent::CbPage(p));
            }
        }
    }
}

#[cfg(test)]
mod tests;
