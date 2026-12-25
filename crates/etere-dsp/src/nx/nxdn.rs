//! NXDN 4800 bps (6.25 kHz) frame decoder: frame sync, LICH, SACCH,
//! FACCH1, UDCH/FACCH2, CAC and the voice channel (VCH) positions; layer-3
//! messages read only with a valid CRC.
//!
//! # Method
//!
//! The frame sync word (FSW, 10 symbols) is searched at every sample of the
//! matched-filtered frequency by normalised correlation (fit `a * pattern +
//! b`). A candidate becomes a frame grid (192 symbols = 80 ms per frame)
//! only if its LICH has a valid parity and names a defined channel and at
//! least one functional channel of the same frame passes its CRC with few
//! corrected errors, or if the FSW is found again one frame later with a
//! valid LICH. On the grid each frame is re-timed on its own FSW (searched
//! within +-1.5 symbols with a lower threshold); without it the predicted
//! timing is kept (flywheel) for up to [`MAX_MISSES`] frames. Symbol levels
//! are refitted on all 192 symbols of the frame (decision-directed least
//! squares), the air-interface scrambler is removed and the functional
//! channels are decoded with a soft-decision Viterbi decoder.
//!
//! # Sources
//!
//! NXDN Technical Specifications, Part 1 Sub-part A "Common Air Interface",
//! version 1.3 (NXDN Forum, November 2011): frame sync word (4.4.4), frame
//! formats (4.4, figure 4.6-2), channel coding of CAC, SACCH, FACCH1,
//! UDCH/FACCH2 (4.5.1-4.5.2: CRC polynomials, K = 5 convolutional code,
//! puncturing matrices, interleaving depths), LICH coding (4.5.3: seven bits
//! plus even parity over the four most significant, one bit per symbol:
//! 1 -> -3, 0 -> +3), CRC preset and order (4.5.5), scrambler (4.6: PN
//! x^9 + x^4 + 1, preset 0x0E4, sign inversion per symbol after the FSW),
//! LICH contents (5.2), SR information (6.3), message formats (6.4.1: VCALL,
//! VCALL_IV, TX_REL, TX_REL_EX, IDLE) and their elements (6.5: unit and
//! group ID, CC option, call type, voice call option, cipher type, key ID),
//! vocoder (7.1: AMBE+2 EHR, 49 bits per 20 ms in 72 channel bits). The
//! 72-bit VCH frame was checked against the specification's EHR test
//! patterns (7.2.1): its bit order is the one of the DMR voice frame, so
//! [`crate::dmr::ambe::decode_frame`] applies unchanged.

use super::conv::{self, Puncture, CRC12, CRC15, CRC16, CRC6, PUNCT_7, PUNCT_FACCH1, PUNCT_SACCH};
use super::{fit, nearest_level, pattern, soft_dibit, Fit, SymbolStream, FRAME_SYMBOLS, OUTER_DEVIATION_HZ};
use crate::dmr::ambe::{self, AmbeFrame};

/// Start of the first VCH within a frame (symbol 48), seconds.
const VCH_OFFSET_S: f64 = 48.0 / super::SYMBOL_RATE;

/// Frame sync word, 10 symbols (TS 1-A table 4.4-2).
pub const FSW: u64 = 0xCDF59;
pub const FSW_SYMBOLS: usize = 10;

/// Acquisition threshold of the FSW correlation.
pub const ACQUIRE_R: f32 = 0.90;
/// Re-timing threshold on the frame grid.
pub const TRACK_R: f32 = 0.60;
/// Frames kept on the predicted timing without a valid LICH.
pub const MAX_MISSES: u32 = 3;
/// Accepted outer deviation (fit), Hz.
pub const MIN_DEVIATION_HZ: f64 = OUTER_DEVIATION_HZ / 1.6;
pub const MAX_DEVIATION_HZ: f64 = OUTER_DEVIATION_HZ * 1.35;
/// Accepted carrier offset, Hz.
pub const MAX_OFFSET_HZ: f32 = 2_500.0;
/// Corrected coded bits beyond which a CRC-valid functional channel is still
/// not trusted for acquisition (per 60 received bits).
const ACQUIRE_MAX_ERRORS_PER_60: u32 = 6;
/// Corrected coded bits beyond which a functional channel is rejected even
/// with a matching CRC (per 60 received bits). On random input the Viterbi
/// path disagrees with ~25-30 % of the received bits.
const MAX_ERRORS_PER_60: u32 = 8;
/// A frame whose symbols sit farther than this from the four levels (rms,
/// level units) is not decoded: not this kind of signal, or too weak.
pub const MAX_EYE_RMS: f32 = 0.7;
/// FSW correlation that keeps a frame good without any CRC passing.
const GOOD_R: f32 = 0.8;

/// Scrambler sequence over symbols 10..191 of a frame (TS 1-A 4.6): register
/// S8..S0 preset to 0 1 1 1 0 0 1 0 0, output S0, feedback S0 xor S4 into S8.
pub fn scrambler() -> [bool; FRAME_SYMBOLS - FSW_SYMBOLS] {
    let mut s: u16 = 0x0E4;
    let mut out = [false; FRAME_SYMBOLS - FSW_SYMBOLS];
    for o in out.iter_mut() {
        let b = s & 1;
        *o = b == 1;
        let fb = b ^ (s >> 4 & 1);
        s = s >> 1 | fb << 8;
    }
    out
}

// ------------------------------------------------------------------ LICH

/// RF channel type (LICH bits 6-5).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RfChannel {
    /// Control channel (trunked).
    Rcch,
    /// Traffic channel (trunked).
    Rtch,
    /// Direct / conventional channel.
    Rdch,
    /// Composite control channel.
    RtchC,
}

/// Decoded LICH (seven bits, parity checked).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Lich {
    pub raw: u8,
}

impl Lich {
    /// From the 8 received bits (MSB first); `None` if the parity fails.
    pub fn from_bits(b8: u8) -> Option<Lich> {
        let parity = (b8 >> 7 ^ b8 >> 6 ^ b8 >> 5 ^ b8 >> 4) & 1;
        (parity == b8 & 1).then_some(Lich { raw: b8 >> 1 })
    }

    pub fn to_bits(self) -> u8 {
        let p = (self.raw >> 6 ^ self.raw >> 5 ^ self.raw >> 4 ^ self.raw >> 3) & 1;
        self.raw << 1 | p
    }

    pub fn rf(self) -> RfChannel {
        match self.raw >> 5 & 3 {
            0 => RfChannel::Rcch,
            1 => RfChannel::Rtch,
            2 => RfChannel::Rdch,
            _ => RfChannel::RtchC,
        }
    }

    /// Functional channel type (bits 4-3).
    pub fn fct(self) -> u8 {
        self.raw >> 3 & 3
    }

    /// Option (bits 2-1).
    pub fn option(self) -> u8 {
        self.raw >> 1 & 3
    }

    /// Outbound (repeater / base to the radios).
    pub fn outbound(self) -> bool {
        self.raw & 1 == 1
    }

    /// The frame layout named by this LICH, or `None` for a combination the
    /// specification does not define (table 5.2-1).
    pub fn layout(self) -> Option<Layout> {
        match self.rf() {
            RfChannel::Rcch => match (self.fct(), self.outbound()) {
                (0, true) => Some(Layout::Cac),
                (1, false) | (3, false) => Some(Layout::CacInbound),
                _ => None,
            },
            _ => match self.fct() {
                0 | 2 | 3 => {
                    let sf = self.fct() != 0;
                    let (first, second) = match self.option() {
                        3 => (false, false),
                        2 => (false, true),
                        1 => (true, false),
                        _ => (true, true),
                    };
                    Some(Layout::Voice { superframe: sf, facch_first: first, facch_second: second })
                }
                _ => match self.option() {
                    3 => Some(Layout::Udch),
                    0 => Some(Layout::Facch2),
                    _ => None,
                },
            },
        }
    }
}

/// What the 348 bits after FSW and LICH carry.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Layout {
    /// SACCH (superframe or single) then two halves, each FACCH1 or two VCH.
    Voice { superframe: bool, facch_first: bool, facch_second: bool },
    Udch,
    Facch2,
    /// Outbound control channel.
    Cac,
    /// Inbound control channel (not decoded).
    CacInbound,
}

// ------------------------------------------------------------------ messages

/// Functional channel a message came from.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Channel {
    /// Single (non-superframe) SACCH: 18 message bits only.
    Sacch,
    /// SACCH superframe: four frames, 72 message bits.
    SacchSuperframe,
    Facch1,
    Udch,
    Facch2,
    Cac,
}

/// Call type (TS 1-A 6.5.12).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CallType {
    Broadcast,
    Conference,
    Unspecified,
    Individual,
    Interconnect,
    SpeedDial,
    Reserved(u8),
}

impl CallType {
    pub fn from_bits(v: u8) -> CallType {
        match v & 7 {
            0 => CallType::Broadcast,
            1 => CallType::Conference,
            2 => CallType::Unspecified,
            4 => CallType::Individual,
            6 => CallType::Interconnect,
            7 => CallType::SpeedDial,
            r => CallType::Reserved(r),
        }
    }

    /// Group call (the destination is a group ID).
    pub fn is_group(self) -> bool {
        matches!(self, CallType::Broadcast | CallType::Conference)
    }
}

/// Cipher type (TS 1-A 6.5.27).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Cipher {
    None,
    Scramble,
    Des,
    Aes,
}

impl Cipher {
    pub fn from_bits(v: u8) -> Cipher {
        match v & 3 {
            0 => Cipher::None,
            1 => Cipher::Scramble,
            2 => Cipher::Des,
            _ => Cipher::Aes,
        }
    }

    /// Anything but "non-ciphered": the voice is not decoded.
    pub fn is_encrypted(self) -> bool {
        self != Cipher::None
    }
}

/// Fields common to the call-control messages (octets 1-6).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CallFields {
    /// CC option: emergency (bit 7), inter-system (bit 6), priority paging (bit 5).
    pub cc_option: u8,
    pub call_type: CallType,
    pub source: u16,
    pub destination: u16,
}

/// A layer-3 message read with a valid CRC.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Message {
    /// Voice call (type 0x01) with its cipher declaration.
    Vcall { call: CallFields, voice_option: u8, cipher: Cipher, key_id: u8 },
    /// Initialisation vector of an encrypted call (type 0x03).
    VcallIv,
    /// Transmission release (type 0x08).
    TxRel { call: CallFields },
    /// Transmission release extension (type 0x07).
    TxRelEx { call: CallFields },
    /// Idle (type 0x10).
    Idle,
    /// A message whose type is known but whose body is not decoded here, or
    /// an 18-bit single SACCH (only the type is complete).
    Other { msg_type: u8, octets: Vec<u8> },
}

impl Message {
    /// Message type of octet 0 (bits 5-0).
    pub fn type_of(octets: &[u8]) -> u8 {
        octets.first().map(|o| o & 0x3F).unwrap_or(0)
    }

    /// Parses `octets` (octet 0 first). `complete`: all octets of the
    /// message format are present (false for the 18-bit single SACCH).
    pub fn parse(octets: &[u8], complete: bool) -> Message {
        let t = Self::type_of(octets);
        let call = |o: &[u8]| CallFields {
            cc_option: o[1],
            call_type: CallType::from_bits(o[2] >> 5),
            source: u16::from_be_bytes([o[3], o[4]]),
            destination: u16::from_be_bytes([o[5], o[6]]),
        };
        match t {
            0x10 => Message::Idle,
            0x01 if complete && octets.len() >= 8 => Message::Vcall {
                call: call(octets),
                voice_option: octets[2] & 0x1F,
                cipher: Cipher::from_bits(octets[7] >> 6),
                key_id: octets[7] & 0x3F,
            },
            0x03 if complete => Message::VcallIv,
            0x08 if complete && octets.len() >= 7 => Message::TxRel { call: call(octets) },
            0x07 if complete && octets.len() >= 7 => Message::TxRelEx { call: call(octets) },
            _ => Message::Other { msg_type: t, octets: octets.to_vec() },
        }
    }

    /// Short name (the specification's alias).
    pub fn name(&self) -> String {
        match self {
            Message::Vcall { .. } => "VCALL".into(),
            Message::VcallIv => "VCALL_IV".into(),
            Message::TxRel { .. } => "TX_REL".into(),
            Message::TxRelEx { .. } => "TX_REL_EX".into(),
            Message::Idle => "IDLE".into(),
            Message::Other { msg_type, .. } => format!("type {msg_type:02X}"),
        }
    }
}

// ------------------------------------------------------------------ events

/// Per-frame report (analysis and statistics).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FrameReport {
    /// The FSW was found at this frame (false: predicted timing).
    pub found: bool,
    /// FSW correlation and its symbol errors (hard decisions).
    pub r: f32,
    pub fsw_errors: u8,
    /// Outer deviation and carrier offset from the frame's level fit, Hz.
    pub deviation_hz: f32,
    pub offset_hz: f32,
    /// Samples per symbol in use.
    pub sps: f64,
    /// RMS distance of the 192 symbols from the nearest level (level units;
    /// the levels are 2 apart).
    pub eye_rms: f32,
    /// LICH as received (8 bits) and decoded (parity valid).
    pub lich_bits: u8,
    pub lich: Option<Lich>,
    /// Functional channels attempted / passing their CRC in this frame.
    pub crc_tried: u8,
    pub crc_ok: u8,
    /// Coded bits corrected by the Viterbi decoder over the CRC-valid
    /// channels.
    pub corrected: u32,
    /// Voice frames (VCH) in this frame and how many had no Golay errors.
    pub vch: u8,
    pub vch_clean: u8,
    /// Spectral sense inverted.
    pub inverted: bool,
    /// Deviation and eye within limits: the frame was decoded.
    pub plausible: bool,
    /// Functional channels whose CRC matched but whose corrected-bit count
    /// exceeded the limit (rejected).
    pub capped: u8,
}

/// Why a transmission ended.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EndReason {
    /// TX_REL / TX_REL_EX read with a valid CRC.
    Released,
    /// Frame synchronisation lost ([`MAX_MISSES`] frames, 240 ms, without a
    /// good frame) or end of input.
    SyncLost,
    /// A VCALL with different identities started another call.
    NewCall,
}

/// Why a voice frame was not passed on.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Withheld {
    /// No VCALL with a valid CRC has declared the call yet.
    Undeclared,
    /// The call is declared encrypted (cipher type other than 0).
    Encrypted,
}

/// Voice frames of a call.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct VoiceCount {
    pub frames: u32,
    /// Passed on as [`Event::Voice`] (declared in clear).
    pub delivered: u32,
    pub undeclared: u32,
    pub encrypted: u32,
}

/// A call as declared by a VCALL read with a valid CRC.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CallInfo {
    pub call: CallFields,
    pub voice_option: u8,
    pub cipher: Cipher,
    pub key_id: u8,
}

#[derive(Clone, Debug, PartialEq)]
pub enum Event {
    Frame(FrameReport),
    /// A message read with a valid CRC; `ran` from the SR field when the
    /// channel has one.
    Message { channel: Channel, ran: Option<u8>, msg: Message },
    /// A voice frame (49 bits) of a call declared in clear; `index` 0-3
    /// within the frame.
    Voice { frame: AmbeFrame, index: u8 },
    /// A voice frame not passed on (its bits are not given).
    VoiceWithheld { reason: Withheld, index: u8 },
    /// First VCALL of a call (valid CRC).
    CallStart { ran: Option<u8>, info: CallInfo },
    /// End of a call (a transmission with a VCALL or voice frames).
    CallEnd { ran: Option<u8>, info: Option<CallInfo>, reason: EndReason, duration: f64, voice: VoiceCount, iv: bool },
    /// End of a transmission without voice and without VCALL (e.g. a
    /// repeater's idle transmission: IDLE then TX_REL).
    Idle { ran: Option<u8>, frames: u32, duration: f64, reason: EndReason, released_ids: Option<(u16, u16)> },
    /// Frame synchronisation lost.
    Lost,
}

#[derive(Clone, Debug, PartialEq)]
pub struct NxdnEvent {
    /// Seconds from the start of the input (start of the frame's FSW).
    pub time: f64,
    pub event: Event,
}

// ------------------------------------------------------------------ decoder

#[derive(Clone, Copy, Debug)]
struct Grid {
    /// Absolute stream index of the next frame's FSW symbol 0.
    pos: f64,
    sps: f64,
    a: f32,
    b: f32,
    misses: u32,
    /// The previous frame's FSW was found (its position is `pos - 192 sps`).
    last_found: Option<f64>,
}

/// Outcome of decoding one frame.
struct FrameOut {
    report: FrameReport,
    /// Messages with their channel.
    msgs: Vec<(Channel, Option<u8>, Message)>,
    voice: Vec<(u8, AmbeFrame)>,
    /// A functional channel passed its CRC with few corrections.
    trusted: bool,
}

pub struct Nxdn {
    s: SymbolStream,
    fsw: Vec<f32>,
    pn: [bool; FRAME_SYMBOLS - FSW_SYMBOLS],
    search_at: usize,
    grid: Option<Grid>,
    /// Pending candidate (acquired on LICH alone, awaiting the next FSW).
    tentative: Option<(Grid, FrameOut)>,
    sacch_parts: [Option<u32>; 4],
    sacch_ran: Option<u8>,
    tx: Option<TxState>,
    /// A TX_REL closed the last transmission: frames without voice or VCALL
    /// do not open another until synchronisation is lost.
    released: bool,
    /// Channels rejected by the error cap in the frame being decoded.
    capped: u8,
    /// Acquisition counters (diagnostics).
    pub stats: AcqStats,
    out: Vec<NxdnEvent>,
    // scratch
    u: Vec<f32>,
    soft: Vec<f32>,
    tmp: Vec<f32>,
    dec: Vec<u8>,
}

impl Nxdn {
    /// `rate`: sample rate of the frequency samples given to [`Nxdn::process`].
    pub fn new(rate: f64) -> Self {
        Nxdn {
            s: SymbolStream::new(rate),
            fsw: pattern(FSW, FSW_SYMBOLS),
            pn: scrambler(),
            search_at: 0,
            grid: None,
            tentative: None,
            sacch_parts: [None; 4],
            sacch_ran: None,
            tx: None,
            released: false,
            capped: 0,
            stats: AcqStats::default(),
            out: Vec::new(),
            u: Vec::with_capacity(FRAME_SYMBOLS),
            soft: Vec::with_capacity(400),
            tmp: Vec::with_capacity(400),
            dec: Vec::with_capacity(200),
        }
    }

    pub fn rate(&self) -> f64 {
        self.s.rate()
    }

    /// A frame grid is held (or a candidate awaits confirmation): the
    /// signal must keep being fed without gaps.
    pub fn locked(&self) -> bool {
        self.grid.is_some() || self.tentative.is_some()
    }

    /// Feeds instantaneous frequency samples (Hz); events are appended to `out`.
    pub fn process(&mut self, freq_hz: &[f32], out: &mut Vec<NxdnEvent>) {
        self.s.push(freq_hz);
        self.run();
        out.append(&mut self.out);
        let keep = self.keep_from();
        self.s.discard_before(keep);
    }

    /// The same decoder on a symbol stream shared with another decoder of
    /// the family (dPMR): the caller pushes the samples (same rate as
    /// [`Nxdn::new`]) and discards before the smallest of the returned
    /// index and the other decoder's. The decoder's own stream is not used.
    pub fn run_on(&mut self, s: &mut SymbolStream, out: &mut Vec<NxdnEvent>) -> usize {
        std::mem::swap(&mut self.s, s);
        self.run();
        let keep = self.keep_from();
        std::mem::swap(&mut self.s, s);
        out.append(&mut self.out);
        keep
    }

    /// The oldest stream index still needed.
    fn keep_from(&self) -> usize {
        let keep = match self.grid {
            Some(g) => (g.pos - 4.0 * g.sps).max(0.0) as usize,
            None => self.search_at,
        };
        keep.saturating_sub(4 * self.s.sps().ceil() as usize)
    }

    /// End of input: nothing is pending beyond the last complete frame.
    pub fn finish(&mut self, out: &mut Vec<NxdnEvent>) {
        if self.grid.is_some() {
            let t = self.time(self.grid.map(|g| g.pos).unwrap_or(0.0));
            self.out.push(NxdnEvent { time: t, event: Event::Lost });
        }
        self.grid = None;
        self.close(EndReason::SyncLost);
        self.released = false;
        out.append(&mut self.out);
    }

    fn time(&self, pos: f64) -> f64 {
        (pos + self.s.delay()) / self.s.rate()
    }

    fn frame_span(&self, sps: f64) -> f64 {
        FRAME_SYMBOLS as f64 * sps + 2.0 * sps + 2.0
    }

    fn run(&mut self) {
        loop {
            let progressed = if self.grid.is_some() { self.track() } else { self.search() };
            if !progressed {
                break;
            }
        }
    }

    /// Searches for an FSW; true if it consumed something (call again).
    fn search(&mut self) -> bool {
        let sps = self.s.sps();
        let win = sps.ceil() as usize;
        // One frame of look-ahead: a frame with a good CRC is accepted at
        // once; one that needs the next FSW waits for it (`deferred`).
        let span = self.frame_span(sps) as usize + 2 * win;
        let start = self.search_at.max(self.s.start() + 1);
        if self.s.end() < start + span {
            return false;
        }
        let last = self.s.end() - span;
        let mut i = start;
        while i <= last {
            let Some(f) = fit(&self.s, i as f64, sps, &self.fsw) else { break };
            if f.r.abs() < ACQUIRE_R {
                i += 1;
                continue;
            }
            // Best offset within one symbol, then a parabola through |r|.
            let mut best = (i, f.r.abs());
            for j in i + 1..i + win {
                if let Some(g) = fit(&self.s, j as f64, sps, &self.fsw) {
                    if g.r.abs() > best.1 {
                        best = (j, g.r.abs());
                    }
                }
            }
            let pos = self.refine(best.0, sps);
            let f = fit(&self.s, pos, sps, &self.fsw).unwrap_or(f);
            if !plausible(&f) {
                i += 1;
                continue;
            }
            let g = Grid { pos, sps, a: f.a, b: f.b, misses: 0, last_found: None };
            let fo = self.decode_frame(pos, sps, f, true);
            let lich_ok = fo.report.plausible && fo.report.lich.is_some_and(|l| l.layout().is_some());
            if lich_ok && !fo.trusted && (self.s.end() as f64) <= pos + 2.0 * self.frame_span(sps) + 2.0 * sps {
                // The next FSW is not there yet: evaluated again from here
                // later (nothing counted yet).
                self.search_at = i;
                return false;
            }
            self.stats.candidates += 1;
            if !fo.report.plausible {
                self.stats.implausible += 1;
                let r = &fo.report;
                if (MIN_DEVIATION_HZ..=MAX_DEVIATION_HZ).contains(&(r.deviation_hz as f64)) {
                    let k = ((r.eye_rms - MAX_EYE_RMS) / 0.1).floor().clamp(0.0, 3.0) as usize;
                    self.stats.eye_rejected[k] += 1;
                }
            } else if !lich_ok {
                self.stats.bad_lich += 1;
            }
            self.stats.capped += fo.report.capped as u32;
            if lich_ok && fo.trusted {
                self.stats.acquired_crc += 1;
                self.accept(g, fo);
                return true;
            }
            if lich_ok {
                // Wait for the next FSW to confirm.
                self.tentative = Some((g, fo));
                let next = Grid { pos: pos + FRAME_SYMBOLS as f64 * sps, last_found: Some(pos), ..g };
                if self.confirm(next) {
                    return true;
                }
                self.tentative = None;
            }
            i += 1;
        }
        self.search_at = last + 1;
        false
    }

    /// Fractional position of the FSW around integer `i`.
    fn refine(&self, i: usize, sps: f64) -> f64 {
        let r = |k: usize| fit(&self.s, k as f64, sps, &self.fsw).map(|f| f.r.abs() as f64).unwrap_or(0.0);
        let (rm, r0, rp) = (r(i.saturating_sub(1)), r(i), r(i + 1));
        let den = rm - 2.0 * r0 + rp;
        let mut pos = i as f64;
        if i > 0 && den < 0.0 {
            pos += (0.5 * (rm - rp) / den).clamp(-0.5, 0.5);
        }
        pos
    }

    /// Looks for the FSW of the frame after a tentative one (the samples must
    /// be there: `search` keeps two frames of look-ahead). True if confirmed.
    fn confirm(&mut self, next: Grid) -> bool {
        if self.s.end() as f64 <= next.pos + self.frame_span(next.sps) + 2.0 * next.sps {
            // Not enough look-ahead yet: retry later from here.
            return false;
        }
        let Some((pos, f)) = self.find_near(next.pos, next.sps, next.a) else { return false };
        if f.r * next.a.signum() < ACQUIRE_R {
            return false;
        }
        let fo2 = self.decode_frame(pos, next.sps, f, true);
        if !(fo2.report.plausible && fo2.report.lich.is_some_and(|l| l.layout().is_some())) {
            return false;
        }
        let (g, fo) = self.tentative.take().expect("set by search");
        self.stats.acquired_two_fsw += 1;
        self.accept(g, fo);
        // The second frame is decoded again by `track` from the grid.
        true
    }

    /// Best FSW within +-1.5 symbols of `pred` with the polarity of `a`.
    fn find_near(&self, pred: f64, sps: f64, a: f32) -> Option<(f64, Fit)> {
        let lo = (pred - 1.5 * sps).floor().max(self.s.start() as f64 + 1.0) as usize;
        let hi = (pred + 1.5 * sps).ceil() as usize;
        let mut best: Option<(usize, f32)> = None;
        for j in lo..=hi {
            let Some(g) = fit(&self.s, j as f64, sps, &self.fsw) else { continue };
            let r = g.r * a.signum();
            if best.is_none_or(|b| r > b.1) {
                best = Some((j, r));
            }
        }
        let (j, r) = best?;
        if r < TRACK_R {
            return None;
        }
        let pos = self.refine(j, sps);
        let f = fit(&self.s, pos, sps, &self.fsw)?;
        plausible(&f).then_some((pos, f))
    }

    fn accept(&mut self, g: Grid, fo: FrameOut) {
        let t = self.time(g.pos);
        self.emit(t, fo, true);
        self.grid = Some(Grid { pos: g.pos + FRAME_SYMBOLS as f64 * g.sps, last_found: Some(g.pos), ..g });
    }

    /// Reports a frame and runs the call tracking: messages that declare a
    /// call first, then the voice frames, then a release.
    fn emit(&mut self, t: f64, fo: FrameOut, good: bool) {
        self.out.push(NxdnEvent { time: t, event: Event::Frame(fo.report) });
        if !good {
            return;
        }
        let declares = fo.msgs.iter().any(|m| matches!(m.2, Message::Vcall { .. }));
        if self.tx.is_none() && (!self.released || declares || !fo.voice.is_empty()) {
            self.tx = Some(TxState::new(t));
            self.released = false;
        }
        let Some(tx) = self.tx.as_mut() else {
            for (channel, ran, msg) in fo.msgs {
                self.out.push(NxdnEvent { time: t, event: Event::Message { channel, ran, msg } });
            }
            return;
        };
        tx.frames += 1;
        tx.last = t + FRAME_SYMBOLS as f64 / super::SYMBOL_RATE;
        let mut release = None;
        for (channel, ran, msg) in fo.msgs {
            if ran.is_some() {
                self.tx.as_mut().expect("open").ran = ran;
            }
            match &msg {
                Message::Vcall { call, voice_option, cipher, key_id } => {
                    let info = CallInfo { call: *call, voice_option: *voice_option, cipher: *cipher, key_id: *key_id };
                    let cur = self.tx.as_ref().and_then(|x| x.info);
                    let same = cur.is_some_and(|c| (c.call.call_type, c.call.source, c.call.destination) == (call.call_type, call.source, call.destination));
                    if cur.is_some() && !same {
                        self.close(EndReason::NewCall);
                        self.tx = Some(TxState::new(t));
                    }
                    let x = self.tx.as_mut().expect("open");
                    if x.info.is_none() {
                        x.info = Some(info);
                        let ran = x.ran;
                        self.out.push(NxdnEvent { time: t, event: Event::CallStart { ran, info } });
                    }
                }
                Message::VcallIv => self.tx.as_mut().expect("open").iv = true,
                Message::TxRel { call } | Message::TxRelEx { call } => release = Some((call.source, call.destination)),
                _ => {}
            }
            self.out.push(NxdnEvent { time: t, event: Event::Message { channel, ran, msg } });
        }
        let x = self.tx.as_mut().expect("open");
        for (index, frame) in fo.voice {
            x.voice.frames += 1;
            let tv = t + (VCH_OFFSET_S) + index as f64 * 0.02;
            let ev = match x.info.map(|i| i.cipher.is_encrypted()) {
                Some(false) => {
                    x.voice.delivered += 1;
                    Event::Voice { frame, index }
                }
                Some(true) => {
                    x.voice.encrypted += 1;
                    Event::VoiceWithheld { reason: Withheld::Encrypted, index }
                }
                None => {
                    x.voice.undeclared += 1;
                    Event::VoiceWithheld { reason: Withheld::Undeclared, index }
                }
            };
            self.out.push(NxdnEvent { time: tv, event: ev });
        }
        if let Some(ids) = release {
            self.tx.as_mut().expect("open").released_ids = Some(ids);
            self.close(EndReason::Released);
            self.released = true;
        }
    }

    /// Ends the open transmission, if any.
    fn close(&mut self, reason: EndReason) {
        let Some(x) = self.tx.take() else { return };
        let duration = x.last - x.start;
        let event = if x.info.is_some() || x.voice.frames > 0 {
            Event::CallEnd { ran: x.ran, info: x.info, reason, duration, voice: x.voice, iv: x.iv }
        } else {
            Event::Idle { ran: x.ran, frames: x.frames, duration, reason, released_ids: x.released_ids }
        };
        self.out.push(NxdnEvent { time: x.last, event });
    }

    /// One frame on the grid; true if consumed.
    fn track(&mut self) -> bool {
        let g = self.grid.expect("tracking");
        if (self.s.end() as f64) < g.pos + self.frame_span(g.sps) + 2.0 * g.sps {
            return false;
        }
        let (pos, f, found) = match self.find_near(g.pos, g.sps, g.a) {
            Some((p, f)) => (p, f, true),
            None => {
                let f = Fit { r: fit(&self.s, g.pos, g.sps, &self.fsw).map(|f| f.r).unwrap_or(0.0), a: g.a, b: g.b };
                (g.pos, f, false)
            }
        };
        let mut sps = g.sps;
        if found {
            if let Some(prev) = g.last_found {
                let m = (pos - prev) / (FRAME_SYMBOLS as f64 * sps);
                let n = m.round().max(1.0);
                let meas = (pos - prev) / (n * FRAME_SYMBOLS as f64);
                let nominal = self.s.sps();
                sps = (0.8 * sps + 0.2 * meas).clamp(nominal * 0.995, nominal * 1.005);
            }
        }
        let fo = self.decode_frame(pos, sps, f, found);
        let rep = &fo.report;
        let ok = rep.plausible && rep.lich.is_some_and(|l| l.layout().is_some()) && (rep.crc_ok > 0 || (found && rep.r * g.a.signum() >= GOOD_R));
        let a = if found { fo.report.deviation_hz / 3.0 * g.a.signum() } else { g.a };
        let b = fo.report.offset_hz;
        let misses = if ok { 0 } else { g.misses + 1 };
        let t = self.time(pos);
        self.emit(t, fo, ok);
        let next = FRAME_SYMBOLS as f64 * sps;
        if misses >= MAX_MISSES {
            self.grid = None;
            self.sacch_parts = [None; 4];
            self.search_at = (pos + next) as usize;
            self.out.push(NxdnEvent { time: self.time(pos + next), event: Event::Lost });
            self.close(EndReason::SyncLost);
            self.released = false;
        } else {
            // Only consecutive found frames update the symbol rate.
            self.grid = Some(Grid { pos: pos + next, sps, a, b, misses, last_found: found.then_some(pos) });
        }
        true
    }

    /// Decodes the frame whose FSW starts at `pos`.
    fn decode_frame(&mut self, pos: f64, sps: f64, f: Fit, found: bool) -> FrameOut {
        self.capped = 0;
        // Received values, then a decision-directed least-squares level fit
        // over the whole frame.
        let mut v = [0f32; FRAME_SYMBOLS];
        for (k, x) in v.iter_mut().enumerate() {
            *x = self.s.at(pos + k as f64 * sps).unwrap_or(f.b);
        }
        let (mut a, mut b) = (f.a, f.b);
        for _ in 0..2 {
            if a == 0.0 {
                break;
            }
            let (mut sl, mut sll, mut sv, mut slv) = (0f32, 0f32, 0f32, 0f32);
            for &x in &v {
                let l = nearest_level((x - b) / a) as f32;
                sl += l;
                sll += l * l;
                sv += x;
                slv += l * x;
            }
            let n = FRAME_SYMBOLS as f32;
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
        self.u.clear();
        let mut e2 = 0f32;
        for &x in &v {
            let u = if a != 0.0 { (x - b) / a } else { 0.0 };
            let d = u - nearest_level(u) as f32;
            e2 += d * d;
            self.u.push(u);
        }
        let eye_rms = (e2 / FRAME_SYMBOLS as f32).sqrt();
        let fsw_errors = self.u[..FSW_SYMBOLS].iter().zip(&self.fsw).filter(|(u, p)| nearest_level(**u) as f32 != **p).count() as u8;
        // Descramble (sign inversion).
        for (k, &p) in self.pn.iter().enumerate() {
            if p {
                self.u[FSW_SYMBOLS + k] = -self.u[FSW_SYMBOLS + k];
            }
        }
        let mut lich_bits = 0u8;
        for k in 0..8 {
            lich_bits = lich_bits << 1 | (self.u[FSW_SYMBOLS + k] < 0.0) as u8;
        }
        let lich = Lich::from_bits(lich_bits);
        let mut report = FrameReport {
            found,
            r: f.r,
            fsw_errors,
            deviation_hz: 3.0 * a.abs(),
            offset_hz: b,
            sps,
            eye_rms,
            lich_bits,
            lich,
            crc_tried: 0,
            crc_ok: 0,
            capped: 0,
            corrected: 0,
            vch: 0,
            vch_clean: 0,
            inverted: a < 0.0,
            plausible: (MIN_DEVIATION_HZ..=MAX_DEVIATION_HZ).contains(&(3.0 * a.abs() as f64)) && eye_rms <= MAX_EYE_RMS,
        };
        let mut fo = FrameOut { report, msgs: Vec::new(), voice: Vec::new(), trusted: false };
        let Some(layout) = lich.and_then(|l| l.layout()).filter(|_| report.plausible) else { return fo };
        // Soft bits of symbols 18..191 (348 bits).
        let mut bits = Vec::with_capacity(348);
        for &u in &self.u[18..] {
            let (h, l) = soft_dibit(u);
            bits.push(h);
            bits.push(l);
        }
        match layout {
            Layout::Voice { superframe, facch_first, facch_second } => {
                report.crc_tried += 1;
                if let Some((d, errs)) = self.channel(&bits[..60], 5, 12, PUNCT_SACCH, 36, CRC6, 26) {
                    report.crc_ok += 1;
                    report.corrected += errs;
                    fo.trusted |= errs <= ACQUIRE_MAX_ERRORS_PER_60;
                    let sr = conv::value(&d[..8]) as u8;
                    let ran = sr & 0x3F;
                    let structure = sr >> 6;
                    let part = conv::value(&d[8..26]) as u32;
                    if !superframe {
                        let mut o = Vec::new();
                        let w = (part as u64) << 6;
                        o.extend_from_slice(&w.to_be_bytes()[5..8]);
                        fo.msgs.push((Channel::Sacch, Some(ran), Message::parse(&o, false)));
                        self.sacch_parts = [None; 4];
                    } else {
                        // Structure 3 = 1/4 (head) ... 0 = 4/4.
                        let idx = 3 - structure as usize;
                        if idx == 0 {
                            self.sacch_parts = [None; 4];
                        }
                        if self.sacch_ran.is_some_and(|r| r != ran) {
                            self.sacch_parts = [None; 4];
                        }
                        self.sacch_ran = Some(ran);
                        self.sacch_parts[idx] = Some(part);
                        if idx == 3 {
                            if let [Some(p0), Some(p1), Some(p2), Some(p3)] = self.sacch_parts {
                                let w: u128 = (p0 as u128) << 54 | (p1 as u128) << 36 | (p2 as u128) << 18 | p3 as u128;
                                let o: Vec<u8> = (0..9).map(|i| (w >> (64 - 8 * i)) as u8).collect();
                                fo.msgs.push((Channel::SacchSuperframe, Some(ran), Message::parse(&o, true)));
                            }
                            self.sacch_parts = [None; 4];
                        }
                    }
                }
                for (half, facch) in [(0usize, facch_first), (1, facch_second)] {
                    let part = &bits[60 + 144 * half..60 + 144 * (half + 1)];
                    if facch {
                        report.crc_tried += 1;
                        if let Some((d, errs)) = self.channel(part, 9, 16, PUNCT_FACCH1, 96, CRC12, 80) {
                            report.crc_ok += 1;
                            report.corrected += errs;
                            fo.trusted |= errs * 60 <= ACQUIRE_MAX_ERRORS_PER_60 * 144;
                            let o: Vec<u8> = d[..80].chunks(8).map(|c| conv::value(c) as u8).collect();
                            fo.msgs.push((Channel::Facch1, None, Message::parse(&o, true)));
                        }
                    } else {
                        for q in 0..2 {
                            let vb: Vec<u8> = part[72 * q..72 * (q + 1)].iter().map(|&s| (s > 0.0) as u8).collect();
                            let fr = ambe::decode_frame(&vb);
                            report.vch += 1;
                            if fr.errors() == 0 {
                                report.vch_clean += 1;
                            }
                            fo.voice.push(((2 * half + q) as u8, fr));
                        }
                    }
                }
            }
            Layout::Udch | Layout::Facch2 => {
                report.crc_tried += 1;
                if let Some((d, errs)) = self.channel(&bits, 29, 12, PUNCT_7, 203, CRC15, 184) {
                    report.crc_ok += 1;
                    report.corrected += errs;
                    fo.trusted |= errs * 60 <= ACQUIRE_MAX_ERRORS_PER_60 * 348;
                    let sr = conv::value(&d[..8]) as u8;
                    let o: Vec<u8> = d[8..184].chunks(8).map(|c| conv::value(c) as u8).collect();
                    let ch = if layout == Layout::Udch { Channel::Udch } else { Channel::Facch2 };
                    fo.msgs.push((ch, Some(sr & 0x3F), Message::parse(&o, true)));
                }
            }
            Layout::Cac => {
                report.crc_tried += 1;
                if let Some((d, errs)) = self.channel(&bits[..300], 25, 12, PUNCT_7, 175, CRC16, 155) {
                    report.crc_ok += 1;
                    report.corrected += errs;
                    fo.trusted |= errs * 60 <= ACQUIRE_MAX_ERRORS_PER_60 * 300;
                    let sr = conv::value(&d[..8]) as u8;
                    let o: Vec<u8> = d[8..152].chunks(8).map(|c| conv::value(c) as u8).collect();
                    fo.msgs.push((Channel::Cac, Some(sr & 0x3F), Message::parse(&o, true)));
                }
            }
            Layout::CacInbound => {}
        }
        report.capped = self.capped;
        fo.report = report;
        fo
    }

    /// Deinterleave, depuncture, Viterbi and CRC of one functional channel:
    /// `rx` soft bits in transmission order; `pairs` coded pairs (tail
    /// included); the CRC covers the first `covered` decoded bits and follows
    /// them. Returns the decoded bits and the corrected coded bits.
    #[allow(clippy::too_many_arguments)]
    fn channel(&mut self, rx: &[f32], rows: usize, cols: usize, p: Puncture, pairs: usize, crc: (u32, u32), covered: usize) -> Option<(Vec<u8>, u32)> {
        conv::deinterleave(rx, rows, cols, &mut self.tmp);
        p.depuncture(&self.tmp, pairs, &mut self.soft);
        let errs = conv::viterbi(&self.soft, &mut self.dec);
        let n = crc.1 as usize;
        let got = conv::value(&self.dec[covered..covered + n]) as u32;
        if conv::crc(&self.dec[..covered], crc.0, crc.1) != got {
            return None;
        }
        if errs * 60 > MAX_ERRORS_PER_60 * rx.len() as u32 {
            self.capped += 1;
            return None;
        }
        Some((self.dec.clone(), errs))
    }
}

/// Acquisition counters: FSW candidates (correlation and fitted deviation
/// within limits) and what happened to them.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct AcqStats {
    pub candidates: u32,
    /// Rejected: frame deviation or eye out of limits.
    pub implausible: u32,
    /// Of those, deviation in range but eye rms in 0.7-0.8, 0.8-0.9,
    /// 0.9-1.0, above 1.0 (how close false candidates come to the limit).
    pub eye_rejected: [u32; 4],
    /// Rejected: LICH parity or undefined LICH.
    pub bad_lich: u32,
    /// Channels whose CRC matched but over the error cap.
    pub capped: u32,
    /// Grids started on a CRC-valid channel / on two FSW one frame apart.
    pub acquired_crc: u32,
    pub acquired_two_fsw: u32,
}

/// One transmission being followed.
struct TxState {
    start: f64,
    /// End of the last good frame.
    last: f64,
    ran: Option<u8>,
    frames: u32,
    info: Option<CallInfo>,
    voice: VoiceCount,
    iv: bool,
    released_ids: Option<(u16, u16)>,
}

impl TxState {
    fn new(t: f64) -> Self {
        TxState { start: t, last: t, ran: None, frames: 0, info: None, voice: VoiceCount::default(), iv: false, released_ids: None }
    }
}

fn plausible(f: &Fit) -> bool {
    let dev = 3.0 * f.a.abs() as f64;
    (MIN_DEVIATION_HZ..=MAX_DEVIATION_HZ).contains(&dev) && f.b.abs() <= MAX_OFFSET_HZ
}

// ------------------------------------------------------------------ encoder

/// Builds frames for tests and the synthetic generator: symbol levels
/// (+-1, +-3) of one 192-symbol frame.
pub mod encode {
    use super::*;

    /// Encodes one functional channel: `data` (bits covered by the CRC),
    /// CRC, tail, convolutional code, puncturing and interleaving.
    pub fn channel(data: &[u8], crc: (u32, u32), p: Puncture, rows: usize, cols: usize) -> Vec<u8> {
        let mut x = data.to_vec();
        let c = conv::crc(data, crc.0, crc.1);
        conv::push_bits(c as u64, crc.1 as usize, &mut x);
        x.extend([0, 0, 0, 0]);
        let coded = conv::encode(&x);
        conv::interleave(&p.puncture(&coded), rows, cols)
    }

    /// SACCH of one frame: SR (structure, RAN) and 18 message bits.
    pub fn sacch(structure: u8, ran: u8, part: u32) -> Vec<u8> {
        let mut d = Vec::with_capacity(26);
        conv::push_bits(((structure & 3) << 6 | (ran & 0x3F)) as u64, 8, &mut d);
        conv::push_bits(part as u64 & 0x3FFFF, 18, &mut d);
        channel(&d, CRC6, PUNCT_SACCH, 5, 12)
    }

    /// FACCH1 carrying 10 octets.
    pub fn facch1(octets: &[u8; 10]) -> Vec<u8> {
        let mut d = Vec::with_capacity(80);
        for &o in octets {
            conv::push_bits(o as u64, 8, &mut d);
        }
        channel(&d, CRC12, PUNCT_FACCH1, 9, 16)
    }

    /// A complete frame: LICH, then 348 payload bits; returns the 192
    /// symbol levels (scrambled, FSW first).
    pub fn frame(lich: Lich, payload: &[u8]) -> Vec<i8> {
        assert_eq!(payload.len(), 348);
        let mut lv: Vec<i8> = crate::fsk4::bits_to_levels(FSW, FSW_SYMBOLS);
        let lb = lich.to_bits();
        for k in 0..8 {
            lv.push(if lb >> (7 - k) & 1 == 1 { -3 } else { 3 });
        }
        for d in payload.chunks(2) {
            lv.push(crate::fsk4::dibit_level(d[0] << 1 | d[1]));
        }
        let pn = scrambler();
        for (k, &p) in pn.iter().enumerate() {
            if p {
                lv[FSW_SYMBOLS + k] = -lv[FSW_SYMBOLS + k];
            }
        }
        lv
    }

    /// Voice call message octets (VCALL, 9 octets incl. one spare).
    pub fn vcall(call_type: u8, source: u16, destination: u16, cipher: u8, key_id: u8) -> [u8; 9] {
        let s = source.to_be_bytes();
        let d = destination.to_be_bytes();
        [0x01, 0x00, (call_type & 7) << 5, s[0], s[1], d[0], d[1], (cipher & 3) << 6 | (key_id & 0x3F), 0]
    }

    /// The 18-bit SACCH part `i` (0-3) of a 72-bit message.
    pub fn sacch_part(msg: &[u8; 9], i: usize) -> u32 {
        let w = msg.iter().fold(0u128, |v, &o| v << 8 | o as u128);
        (w >> (54 - 18 * i) & 0x3FFFF) as u32
    }

    /// A 72-bit VCH frame from 49 parameter bits.
    pub fn vch(bits49: u64) -> [u8; 72] {
        ambe::encode_frame(bits49)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn scrambler_starts_as_specified() {
        // First nine outputs are S0..S8 of the preset 0 1 1 1 0 0 1 0 0
        // (S8..S0).
        let pn = scrambler();
        let first: Vec<u8> = pn[..9].iter().map(|&b| b as u8).collect();
        assert_eq!(first, vec![0, 0, 1, 0, 0, 1, 1, 1, 0]);
        // Period 511, so no repetition inside one frame.
        assert_ne!(&pn[..20], &pn[9..29]);
    }

    #[test]
    fn lich_parity_and_layout() {
        for raw in 0..128u8 {
            let l = Lich { raw };
            assert_eq!(Lich::from_bits(l.to_bits()), Some(l));
            assert_eq!(Lich::from_bits(l.to_bits() ^ 0x80), None);
        }
        // Conventional repeater outbound, non-superframe SACCH, two FACCH1.
        let l = Lich { raw: 0b100_0001 };
        assert_eq!(l.rf(), RfChannel::Rdch);
        assert_eq!(l.layout(), Some(Layout::Voice { superframe: false, facch_first: true, facch_second: true }));
        // Voice only, superframe.
        assert_eq!(Lich { raw: 0b101_0110 }.layout(), Some(Layout::Voice { superframe: true, facch_first: false, facch_second: false }));
    }

    #[test]
    fn vch_bit_order_matches_the_specification_test_patterns() {
        // TS 1-A 7.2.1: EHR tone and silence patterns, 49 bits and the
        // 72-bit frame after the FEC.
        for (fec, bits49) in [(0xCE_A8FE_83AC_C458_200Au128, 0xF_EE21_2121_2100u64), (0xB9_E881_5261_7300_2A6B, 0xF_801A_99F8_CE08)] {
            let f: Vec<u8> = (0..72).map(|i| (fec >> (71 - i) & 1) as u8).collect();
            let d = ambe::decode_frame(&f);
            assert_eq!(d.bits << 7, bits49 << 4, "{fec:X}");
            assert_eq!(d.errors(), 0);
        }
    }

    #[test]
    fn message_parse() {
        let m = encode::vcall(1, 0x1234, 0x0042, 0, 0);
        match Message::parse(&m, true) {
            Message::Vcall { call, cipher, .. } => {
                assert_eq!(call.call_type, CallType::Conference);
                assert_eq!((call.source, call.destination), (0x1234, 0x0042));
                assert_eq!(cipher, Cipher::None);
            }
            other => panic!("{other:?}"),
        }
        let m = encode::vcall(4, 1, 2, 1, 5);
        assert!(matches!(Message::parse(&m, true), Message::Vcall { cipher: Cipher::Scramble, key_id: 5, .. }));
    }
}
