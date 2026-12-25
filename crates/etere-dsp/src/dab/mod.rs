//! DAB+ digital radio in band III (ETSI EN 300 401 transmission mode I,
//! ETSI TS 102 563 for DAB+ audio): the station list of a multiplex from
//! the FIC, and one chosen DAB+ station decoded to audio with its text.
//!
//! `ofdm.rs` front end and demodulation, `coding.rs` codes and
//! interleaving, `fig.rs` the FIC's contents, `superframe.rs` DAB+
//! super-frames, `aac.rs` the guarded audio decoder, `pad.rs` the station
//! text and its tags, `mot.rs` the pictures, `text.rs` character sets,
//! `synth.rs` the synthetic transmitter.

pub mod aac;
pub mod coding;
pub mod fig;
pub mod mot;
pub mod ofdm;
pub mod pad;
pub mod superframe;
pub mod synth;
pub mod text;
#[cfg(test)]
mod tests;

use coding::{depuncture, fire_ok, pack, prbs, Deinterleaver, Profile, Viterbi};
use fig::{Ensemble, Kind, Row, SubChannel};
use num_complex::Complex32;
use ofdm::{FrameBits, Front, Ofdm, FS, SYMBOL_BITS, TF};
use crate::plus::{OnAir, TagStore};
use mot::{Mot, MotStats, Received};
use pad::{DlEvent, DynamicLabel, XPad};
use std::collections::{BTreeMap, VecDeque};
use superframe::{AudioParams, SuperFrame, SuperFrames};

/// The band III blocks (centre frequencies, Hz).
pub const BLOCKS: [(&str, f64); 38] = [
    ("5A", 174.928e6), ("5B", 176.640e6), ("5C", 178.352e6), ("5D", 180.064e6),
    ("6A", 181.936e6), ("6B", 183.648e6), ("6C", 185.360e6), ("6D", 187.072e6),
    ("7A", 188.928e6), ("7B", 190.640e6), ("7C", 192.352e6), ("7D", 194.064e6),
    ("8A", 195.936e6), ("8B", 197.648e6), ("8C", 199.360e6), ("8D", 201.072e6),
    ("9A", 202.928e6), ("9B", 204.640e6), ("9C", 206.352e6), ("9D", 208.064e6),
    ("10A", 209.936e6), ("10B", 211.648e6), ("10C", 213.360e6), ("10D", 215.072e6),
    ("11A", 216.928e6), ("11B", 218.640e6), ("11C", 220.352e6), ("11D", 222.064e6),
    ("12A", 223.936e6), ("12B", 225.648e6), ("12C", 227.360e6), ("12D", 229.072e6),
    ("13A", 230.784e6), ("13B", 232.496e6), ("13C", 234.208e6), ("13D", 235.776e6),
    ("13E", 237.488e6), ("13F", 239.200e6),
];

/// Half the width of a block, Hz (the VFO within this of a centre tunes it).
pub const HALF_BLOCK_HZ: f64 = 768e3;

/// A block of the table.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Block {
    pub name: &'static str,
    pub hz: f64,
}

impl Block {
    /// "227.360".
    pub fn mhz(&self) -> String {
        format!("{:.3}", self.hz / 1e6)
    }
}

/// The block whose centre is within +-768 kHz of `hz` (the nearest).
pub fn block_at(hz: f64) -> Option<Block> {
    nearest_block(hz).filter(|b| (b.hz - hz).abs() <= HALF_BLOCK_HZ + 1.0)
}

/// The block nearest to `hz`.
pub fn nearest_block(hz: f64) -> Option<Block> {
    BLOCKS.iter().min_by(|a, b| (a.1 - hz).abs().total_cmp(&(b.1 - hz).abs())).map(|&(name, hz)| Block { name, hz })
}

/// A block by name ("12C").
pub fn block_named(name: &str) -> Option<Block> {
    BLOCKS.iter().find(|b| b.0.eq_ignore_ascii_case(name)).map(|&(name, hz)| Block { name, hz })
}

/// Whether the whole block (centre +-768 kHz) lies within +-0.45 x rate of
/// the receiver centre.
pub fn block_inside(block_hz: f64, centre_hz: f64, rate: f64) -> bool {
    (block_hz - centre_hz).abs() + HALF_BLOCK_HZ <= 0.45 * rate + 1.0
}

/// Seconds without a null symbol rhythm before "no DAB signal".
pub const NO_SIGNAL_S: f64 = 3.0;
/// Seconds without a valid FIB before the signal counts as lost.
pub const LOST_S: f64 = 3.0;
/// Window of the signal figures, s.
pub const FIGURE_S: f64 = 5.0;
/// Bytes of raw IQ handled at a time by `process_iq`.
const PART_BYTES: usize = 65_536;
/// Seconds a survey visit may last.
const SURVEY_VISIT_S: f64 = 3.0;

/// What the decoder reports.
#[derive(Clone, Debug, PartialEq)]
pub enum DabEvent {
    /// Frames found (the first after a search).
    Locked { time: f64 },
    /// No valid FIB for 3 s after a lock.
    Lost { time: f64 },
    /// No null symbol rhythm for 3 s (nothing locked).
    NoSignal { time: f64 },
    /// A complete station text differing from the one before.
    Text { time: f64, text: String },
    /// The tags of the station's text, when they or the text changed.
    Tags { time: f64, running: bool, tags: Vec<(u8, String)> },
    /// A picture of the station, whole.
    Picture { time: f64, picture: Received },
    /// An access unit of the chosen station with a valid CRC (CRC excluded).
    Unit { params: AudioParams, data: Vec<u8> },
}

/// State of the multiplex as the panel says it.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum MuxState {
    #[default]
    Searching,
    Locked,
    /// Lost after a lock (what was read is kept).
    LostSearching,
}

/// One sub-channel being decoded to logical frames and super-frames.
struct SubDecoder {
    sc: SubChannel,
    profile: Profile,
    prbs: Vec<u8>,
    deint: Deinterleaver,
    sf: SuperFrames,
    frame: Vec<i8>,
    mother: Vec<i8>,
    bits: Vec<u8>,
    /// Survey: the sound of the last header read.
    seen: Option<AudioParams>,
}

impl SubDecoder {
    fn new(sc: SubChannel) -> Option<SubDecoder> {
        let profile = sc.profile()?;
        let info = profile.info_bits();
        let n = sc.size as usize * 64;
        if profile.coded_bits() > n {
            return None;
        }
        Some(SubDecoder {
            sc,
            prbs: prbs(info),
            profile,
            deint: Deinterleaver::new(n),
            sf: SuperFrames::new(sc.kbps? as usize),
            frame: Vec::with_capacity(n),
            mother: Vec::with_capacity(4 * (info + 6)),
            bits: Vec::with_capacity(info),
            seen: None,
        })
    }

    fn reset(&mut self) {
        self.deint.reset();
        self.sf.reset();
    }

    /// For the survey: the sound from the header of a super-frame starting
    /// in the logical frame out of CIF `c` (only its first bytes decoded).
    fn header(&mut self, fb: &FrameBits, c: usize, vit: &mut Viterbi) -> Option<AudioParams> {
        let (a, n) = (c * 55_296 + self.sc.start as usize * 64, self.sc.size as usize * 64);
        if !(a / SYMBOL_BITS..=(a + n - 1) / SYMBOL_BITS).all(|l| fb.msc_ok.get(l).copied().unwrap_or(false)) {
            self.reset();
            return None;
        }
        if !self.deint.push(&fb.msc[a..a + n], &mut self.frame) {
            return None;
        }
        depuncture(&self.frame[..self.profile.coded_bits() - self.profile.padding], &self.profile, &mut self.mother);
        // 11 bytes, then 96 steps for the paths to merge.
        const KEEP: usize = 88;
        let steps = (KEEP + 96).min(self.mother.len() / 4);
        self.bits.clear();
        vit.decode_prefix(&self.mother[..4 * steps], KEEP, &mut self.bits);
        for (b, p) in self.bits.iter_mut().zip(&self.prbs) {
            *b ^= p;
        }
        let bytes = pack(&self.bits);
        if !fire_ok(&bytes) {
            return None;
        }
        // Taken when two headers agree (a wrong one passes the Fire code
        // once in 65536).
        let p = AudioParams::from_byte(bytes[2]);
        if self.seen == Some(p) {
            return Some(p);
        }
        self.seen = Some(p);
        None
    }

    /// The sub-channel's soft bits of CIF `c` of the frame (nothing when
    /// its symbols were not demodulated: the decoder starts again).
    fn cif(&mut self, fb: &FrameBits, c: usize, vit: &mut Viterbi) -> Option<SuperFrame> {
        let (a, n) = (c * 55_296 + self.sc.start as usize * 64, self.sc.size as usize * 64);
        if !(a / SYMBOL_BITS..=(a + n - 1) / SYMBOL_BITS).all(|l| fb.msc_ok.get(l).copied().unwrap_or(false)) {
            self.reset();
            return None;
        }
        let soft = &fb.msc[a..a + n];
        if !self.deint.push(soft, &mut self.frame) {
            return None;
        }
        depuncture(&self.frame[..self.profile.coded_bits() - self.profile.padding], &self.profile, &mut self.mother);
        self.bits.clear();
        vit.decode(&self.mother, &mut self.bits);
        for (b, p) in self.bits.iter_mut().zip(&self.prbs) {
            *b ^= p;
        }
        let bytes = pack(&self.bits);
        self.sf.push(&bytes)
    }
}

/// The chosen station.
struct Chosen {
    subch: u8,
    /// The service it was chosen by (follows the service if its
    /// sub-channel moves).
    sid: Option<u32>,
    sub: Option<SubDecoder>,
    station: Option<aac::Station>,
    xpad: XPad,
    dl: DynamicLabel,
    tags: TagStore,
    mot: Mot,
    since: f64,
    last_unit_t: Option<f64>,
}

/// Counts of the chosen station since it was chosen.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct AudioStats {
    pub superframes: u64,
    pub units_valid: u64,
    pub units: u64,
    pub rs_bytes: u64,
    pub restarts: u64,
    pub params: Option<AudioParams>,
}

/// Running counts.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct DabStats {
    pub frames: u64,
    pub fib_valid: u64,
    pub fibs: u64,
    pub freq_hz: f64,
    /// Stream seconds given to the decoder.
    pub stream_s: f64,
    pub audio: AudioStats,
}

pub struct DabDecoder {
    rate: f64,
    block: Block,
    front: Front,
    ofdm: Ofdm,
    fb: FrameBits,
    vit: Viterbi,
    fic_profile: Profile,
    fic_prbs: Vec<u8>,
    mother: Vec<i8>,
    bits: Vec<u8>,
    iq: Vec<Complex32>,
    ens: Ensemble,
    stats: DabStats,
    /// Input samples given so far.
    samples: u64,
    /// Last frame's start (gap detection).
    last_start: Option<u64>,
    state: MuxState,
    last_fib_t: f64,
    search_since: f64,
    no_signal_sent: bool,
    /// Per frame: (time, FIBs valid, FIBs, units valid, units).
    window: VecDeque<(f64, u32, u32, u32, u32)>,
    chosen: Option<Chosen>,
    survey: Option<(u8, SubDecoder, f64)>,
    survey_tried: BTreeMap<u8, f64>,
    sounds: BTreeMap<u8, AudioParams>,
    audio: Vec<f32>,
    /// Report every valid unit as an event (the test mode).
    pub report_units: bool,
    /// The ensemble id the list belongs to (a different one: forgotten).
    eid: Option<u16>,
}

impl DabDecoder {
    /// `centre`: receiver centre (Hz); `block`: the block read.
    pub fn new(rate: f64, centre: f64, block: Block) -> DabDecoder {
        DabDecoder {
            rate,
            block,
            front: Front::new(rate, block.hz - centre),
            ofdm: Ofdm::new(),
            fb: FrameBits::default(),
            vit: Viterbi::new(),
            fic_profile: Profile::fic(),
            fic_prbs: prbs(768),
            mother: Vec::with_capacity(4 * 774),
            bits: Vec::with_capacity(768),
            iq: Vec::with_capacity(1 << 17),
            ens: Ensemble::default(),
            stats: DabStats::default(),
            samples: 0,
            last_start: None,
            state: MuxState::Searching,
            last_fib_t: 0.0,
            search_since: 0.0,
            no_signal_sent: false,
            window: VecDeque::with_capacity(64),
            chosen: None,
            survey: None,
            survey_tried: BTreeMap::new(),
            sounds: BTreeMap::new(),
            audio: Vec::with_capacity(48_000),
            report_units: false,
            eid: None,
        }
    }

    pub fn block(&self) -> Block {
        self.block
    }

    pub fn now(&self) -> f64 {
        self.samples as f64 / self.rate
    }

    pub fn stats(&self) -> DabStats {
        let mut s = self.stats;
        s.stream_s = self.now();
        if let Some(st) = self.chosen.as_ref().and_then(|c| c.station.as_ref()) {
            s.audio.restarts = st.restarts;
        }
        s
    }

    pub fn ensemble(&self) -> &Ensemble {
        &self.ens
    }

    pub fn state(&self) -> MuxState {
        self.state
    }

    /// Whether the decoder holds the null rhythm now.
    pub fn synced(&self) -> bool {
        self.ofdm.locked()
    }

    pub fn rows(&self) -> Vec<Row> {
        self.ens.rows()
    }

    /// The sound read from each DAB+ sub-channel's super-frame header.
    pub fn sounds(&self) -> &BTreeMap<u8, AudioParams> {
        &self.sounds
    }

    /// The text of the chosen station shown now.
    pub fn text(&self) -> Option<&str> {
        self.chosen.as_ref().and_then(|c| c.dl.shown())
    }

    /// Title, artist and other tags of the chosen station.
    pub fn on_air(&self) -> OnAir {
        self.chosen.as_ref().map(|c| c.tags.now().clone()).unwrap_or_default()
    }

    /// Percentage received of the picture arriving from the chosen station.
    pub fn picture_progress(&self) -> Option<u8> {
        self.chosen.as_ref().and_then(|c| c.mot.progress())
    }

    /// Counts of the data groups of the pictures.
    pub fn mot_stats(&self) -> MotStats {
        self.chosen.as_ref().map(|c| c.mot.stats).unwrap_or_default()
    }

    /// The chosen sub-channel, and the stream time of its last valid unit.
    pub fn chosen(&self) -> Option<(u8, Option<f64>, f64)> {
        self.chosen.as_ref().map(|c| (c.subch, c.last_unit_t, c.since))
    }

    /// FIBs valid and read, units valid and read over the last 5 s.
    pub fn figures(&self) -> (u32, u32, u32, u32) {
        self.window.iter().fold((0, 0, 0, 0), |a, w| (a.0 + w.1, a.1 + w.2, a.2 + w.3, a.3 + w.4))
    }

    /// Mono audio at 48 kHz released so far (taken).
    pub fn take_audio(&mut self, out: &mut Vec<f32>) {
        out.append(&mut self.audio);
    }

    /// Chooses a station by sub-channel id (None: none). Choosing it again
    /// keeps it.
    pub fn select(&mut self, subch: Option<u8>, sid: Option<u32>) {
        match subch {
            None => self.chosen = None,
            Some(id) => {
                if self.chosen.as_ref().is_some_and(|c| c.subch == id) {
                    return;
                }
                self.chosen = Some(Chosen { subch: id, sid, sub: None, station: None, xpad: XPad::default(), dl: DynamicLabel::new(), tags: TagStore::default(), mot: Mot::default(), since: self.now(), last_unit_t: None });
                self.stats.audio = AudioStats::default();
                if self.survey.as_ref().is_some_and(|s| s.0 == id) {
                    self.survey = None;
                }
            }
        }
    }

    /// Forget the list (a different ensemble).
    fn forget(&mut self) {
        self.ens = Ensemble::default();
        self.sounds.clear();
        self.survey = None;
        self.survey_tried.clear();
        self.chosen = None;
    }

    /// A hole in the stream: resynchronise, keep what was read.
    pub fn resync(&mut self) {
        let next = self.ofdm.end();
        self.ofdm.resync(next);
        self.last_start = None;
        if let Some(c) = self.chosen.as_mut() {
            if let Some(s) = c.sub.as_mut() {
                s.reset();
            }
            c.xpad.reset();
            c.dl.reset();
            c.mot.lost();
        }
        self.survey = None;
    }

    /// Stream time passes without decoding (the idle search's pauses).
    pub fn skip(&mut self, samples: u64) {
        self.samples += samples;
    }

    pub fn process_iq(&mut self, iq: &[i8], out: &mut Vec<DabEvent>) {
        // In parts, so that the samples in flight stay in the cache.
        for part in iq.chunks(PART_BYTES) {
            self.process_part(part, out);
        }
    }

    fn process_part(&mut self, iq: &[i8], out: &mut Vec<DabEvent>) {
        self.samples += (iq.len() / 2) as u64;
        self.iq.clear();
        self.front.process(iq, &mut self.iq);
        self.ofdm.push(&self.iq);
        loop {
            let want = self.wanted_symbols();
            let w = |l: usize| want[l];
            let mut fb = std::mem::take(&mut self.fb);
            let r = self.ofdm.next_frame(&w, &mut fb);
            if r == Some(true) {
                self.frame(&fb, out);
            }
            self.fb = fb;
            if r.is_none() {
                break;
            }
        }
        let now = self.now();
        if !self.ofdm.locked() {
            if self.state == MuxState::Locked && now - self.last_fib_t > LOST_S {
                self.lost(out);
            }
            if !self.no_signal_sent && now - self.search_since >= NO_SIGNAL_S && self.ens.eid.is_none() {
                self.no_signal_sent = true;
                out.push(DabEvent::NoSignal { time: now });
            }
        } else {
            self.search_since = now;
        }
        while self.window.front().is_some_and(|w| now - w.0 > FIGURE_S) {
            self.window.pop_front();
        }
    }

    fn lost(&mut self, out: &mut Vec<DabEvent>) {
        let now = self.now();
        self.state = MuxState::LostSearching;
        self.search_since = now;
        self.no_signal_sent = false;
        out.push(DabEvent::Lost { time: now });
    }

    /// The sub-channels being decoded (chosen, survey).
    fn active_subchannels(&self) -> Vec<SubChannel> {
        let mut v = Vec::with_capacity(2);
        if let Some(s) = self.chosen.as_ref().and_then(|c| c.sub.as_ref()) {
            v.push(s.sc);
        }
        if let Some(s) = &self.survey {
            v.push(s.1.sc);
        }
        v
    }

    fn wanted_symbols(&self) -> [bool; 77] {
        let mut w = [false; 77];
        for sc in self.active_subchannels() {
            let (a, b) = (sc.start as usize * 64, (sc.start as usize + sc.size as usize) * 64);
            for c in 0..4 {
                let (x, y) = (c * 55_296 + a, c * 55_296 + b - 1);
                let (lo, hi) = (5 + x / SYMBOL_BITS, (5 + y / SYMBOL_BITS).min(76));
                if lo <= hi {
                    w[lo..=hi].fill(true);
                }
            }
        }
        w
    }

    fn frame(&mut self, fb: &FrameBits, out: &mut Vec<DabEvent>) {
        let now = self.now();
        // Timing corrections move a frame by a few samples; more is a gap.
        let gap = self.last_start.is_none_or(|s| (fb.start as i64 - s as i64 - TF as i64).abs() > 200);
        self.last_start = Some(fb.start);
        self.stats.frames += 1;
        self.stats.freq_hz = self.ofdm.stats.freq_hz;
        if gap {
            if let Some(s) = self.chosen.as_mut().and_then(|c| c.sub.as_mut()) {
                s.reset();
            }
            if let Some(s) = self.survey.as_mut() {
                s.1.reset();
            }
        }
        let (mut fok, mut fn_) = (0u32, 0u32);
        // The FIC: four groups of three FIBs.
        for c in 0..4 {
            let soft = &fb.fic[c * 2304..(c + 1) * 2304];
            depuncture(soft, &self.fic_profile, &mut self.mother);
            self.bits.clear();
            self.vit.decode(&self.mother, &mut self.bits);
            for (b, p) in self.bits.iter_mut().zip(&self.fic_prbs) {
                *b ^= p;
            }
            let bytes = pack(&self.bits);
            for f in bytes.as_chunks::<32>().0 {
                fn_ += 1;
                if self.ens.fib(f, now) {
                    fok += 1;
                }
            }
        }
        self.stats.fibs += fn_ as u64;
        self.stats.fib_valid += fok as u64;
        if fok > 0 {
            self.last_fib_t = now;
            if self.state != MuxState::Locked {
                self.state = MuxState::Locked;
                out.push(DabEvent::Locked { time: now });
            }
            self.no_signal_sent = false;
        } else if self.state == MuxState::Locked && now - self.last_fib_t > LOST_S {
            self.lost(out);
            self.ofdm.lose();
        }
        if self.ens.eid.is_some() && self.eid.is_some() && self.ens.eid != self.eid {
            // Another ensemble on the block.
            let e = self.ens.eid;
            self.forget();
            self.ens.eid = e;
        }
        if self.ens.eid.is_some() {
            self.eid = self.ens.eid;
        }
        self.ens.expire(now);
        let (uok, un) = self.msc(fb, out);
        self.window.push_back((now, fok, fn_, uok, un));
        self.plan_survey(now);
    }

    /// The MSC of one frame for the chosen station and the survey.
    fn msc(&mut self, fb: &FrameBits, out: &mut Vec<DabEvent>) -> (u32, u32) {
        let now = self.now();
        self.follow_choice();
        let (mut uok, mut un) = (0u32, 0u32);
        for c in 0..4 {
            if let Some(ch) = self.chosen.as_mut() {
                if let Some(sub) = ch.sub.as_mut() {
                    if let Some(sf) = sub.cif(fb, c, &mut self.vit) {
                        match sf {
                            SuperFrame::Good { params, units, corrected } => {
                                if params.dac48 != self.sounds.get(&ch.subch).map_or(params.dac48, |p| p.dac48) || ch.station.as_ref().is_some_and(|s| s.params() != params) {
                                    ch.station = None;
                                }
                                self.sounds.insert(ch.subch, params);
                                let st = &mut self.stats.audio;
                                st.superframes += 1;
                                st.rs_bytes += corrected as u64;
                                st.params = Some(params);
                                let station = ch.station.get_or_insert_with(|| aac::Station::new(params));
                                for u in &units {
                                    un += 1;
                                    st.units += 1;
                                    if u.ok {
                                        uok += 1;
                                        st.units_valid += 1;
                                        ch.last_unit_t = Some(now);
                                        if self.report_units {
                                            out.push(DabEvent::Unit { params, data: u.data.clone() });
                                        }
                                        if let Some(p) = pad::pad_of_au(&u.data) {
                                            let mut ev = Vec::new();
                                            let (dl, mot) = (&mut ch.dl, &mut ch.mot);
                                            ch.xpad.read(p, |app, d| {
                                                dl.subfield(app, d, &mut ev);
                                                if let Some(picture) = mot.subfield(app, d) {
                                                    out.push(DabEvent::Picture { time: now, picture });
                                                }
                                            });
                                            for e in ev {
                                                match e {
                                                    DlEvent::Text(text) => out.push(DabEvent::Text { time: now, text }),
                                                    DlEvent::Tags { toggle, running, new_text, tags } => {
                                                        ch.tags.flags(toggle, running);
                                                        ch.tags.apply(new_text, &tags);
                                                        out.push(DabEvent::Tags { time: now, running, tags });
                                                    }
                                                    DlEvent::Clear => {}
                                                }
                                            }
                                        }
                                    } else {
                                        ch.mot.lost();
                                    }
                                    station.unit(&u.data, u.ok, &mut self.audio);
                                }
                            }
                            SuperFrame::Lost { units } => {
                                un += units as u32;
                                ch.mot.lost();
                                self.stats.audio.units += units as u64;
                                if let Some(st) = ch.station.as_mut() {
                                    for _ in 0..units {
                                        st.unit(&[], false, &mut self.audio);
                                    }
                                }
                            }
                        }
                    }
                }
            }
            if let Some((id, sub, _)) = self.survey.as_mut() {
                if let Some(params) = sub.header(fb, c, &mut self.vit) {
                    self.sounds.insert(*id, params);
                    self.survey = None;
                }
            }
        }
        (uok, un)
    }

    /// Keeps the chosen station's decoder on its sub-channel as the FIC
    /// describes it (a moved sub-channel is followed).
    fn follow_choice(&mut self) {
        let rows = self.ens.rows();
        let Some(ch) = self.chosen.as_mut() else {
            return;
        };
        if let Some(sid) = ch.sid {
            if let Some(r) = rows.iter().find(|r| r.sid == sid) {
                if let Some(id) = r.subch_id {
                    if id != ch.subch {
                        ch.subch = id;
                        ch.sub = None;
                        ch.station = None;
                    }
                }
            }
        }
        let dabplus = rows.iter().any(|r| r.subch_id == Some(ch.subch) && r.kind == Kind::DabPlus);
        let sc = self.ens.subchannel(ch.subch);
        match (sc, dabplus) {
            (Some(sc), true) => {
                if ch.sub.as_ref().is_none_or(|s| s.sc != sc) {
                    ch.sub = SubDecoder::new(sc);
                }
            }
            _ => ch.sub = None,
        }
    }

    /// Visits the DAB+ sub-channels whose sound is not known, one at a time.
    fn plan_survey(&mut self, now: f64) {
        if let Some((id, sub, t0)) = &self.survey {
            let still = self.ens.subchannel(*id) == Some(sub.sc);
            if still && now - t0 < SURVEY_VISIT_S {
                return;
            }
            self.survey_tried.insert(*id, now);
            self.survey = None;
        }
        let chosen = self.chosen.as_ref().map(|c| c.subch);
        let rows = self.ens.rows();
        let mut cands: Vec<(f64, u8)> = rows
            .iter()
            .filter(|r| r.kind == Kind::DabPlus)
            .filter_map(|r| r.subch_id)
            .filter(|id| Some(*id) != chosen && !self.sounds.contains_key(id))
            .map(|id| (self.survey_tried.get(&id).copied().unwrap_or(f64::NEG_INFINITY), id))
            .collect();
        cands.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
        for (tried, id) in cands {
            // A failed visit is tried again only after 20 s.
            if now - tried < 20.0 {
                continue;
            }
            if let Some(sub) = self.ens.subchannel(id).and_then(SubDecoder::new) {
                self.survey = Some((id, sub, now));
                return;
            }
        }
    }

    /// Flushes the audio held by the station decoder (end of a test).
    pub fn flush(&mut self) {
        if let Some(st) = self.chosen.as_mut().and_then(|c| c.station.as_mut()) {
            st.flush(&mut self.audio);
        }
    }

    /// Bytes held by the decoder's large buffers (an estimate for the
    /// reports: the front end's filters and the station decoder are small).
    pub fn memory_bytes(&self) -> usize {
        let c = std::mem::size_of::<Complex32>();
        let sub = |s: &SubDecoder| s.deint.memory_bytes() + s.frame.capacity() + s.mother.capacity() + s.bits.capacity() + s.prbs.capacity();
        self.ofdm.memory_bytes()
            + self.fb.fic.capacity()
            + self.fb.msc.capacity()
            + self.iq.capacity() * c
            + self.audio.capacity() * 4
            + self.chosen.as_ref().and_then(|c| c.sub.as_ref()).map_or(0, sub)
            + self.survey.as_ref().map_or(0, |s| sub(&s.1))
            + self.chosen.as_ref().map_or(0, |c| c.mot.memory_bytes())
    }

    /// Input rate.
    pub fn rate(&self) -> f64 {
        self.rate
    }

    /// Frequency error of the receiver, Hz.
    pub fn freq_hz(&self) -> f64 {
        self.ofdm.stats.freq_hz
    }

    /// Elementary rate (for tests).
    pub fn fs() -> f64 {
        FS
    }
}
