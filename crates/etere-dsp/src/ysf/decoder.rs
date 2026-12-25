//! The YSF receiver: channel filter and discriminator ([`NxFrontEnd`], with
//! a wider channel), the root-raised-cosine matched filter at 4800
//! symbols/s ([`SymbolStream`]), frame sync search, then frame by frame:
//! FICH, DCH units, voice.
//!
//! # Method
//!
//! * Search: the 20-symbol frame sync is fitted (`a * pattern + b`,
//!   [`crate::nx::fit`]) at every sample; a candidate needs a correlation
//!   of at least [`ACQUIRE_R`] in the normal polarity (the inverted one is
//!   not searched), an outer deviation `3a` between [`MIN_OUTER_HZ`] and
//!   [`MAX_OUTER_HZ`] (wide +-2700 Hz and narrow +-1350 Hz both inside: the
//!   fit measures the deviation of each frame, so nothing depends on the
//!   FICH bit Dev) and a carrier offset within [`MAX_OFFSET_HZ`]. It opens
//!   the frame grid only if its FICH decodes with a valid CRC.
//! * Each frame: the levels are fitted again over its 480 symbols
//!   ([`crate::nx::refit_levels`]), soft dibits go to the FICH decoder; with
//!   a valid FICH the DCH units and the voice of its layout are read.
//! * Tracking: the sync is looked for within +-1.5 symbols of the predicted
//!   position (correlation >= [`TRACK_R`]); without it the prediction is
//!   used. The grid is dropped after [`MAX_MISSES`] frames in a row with
//!   neither a sync nor a valid FICH (the specification's recommended
//!   out-of-sync count, 4), or [`MAX_BAD`] frames in a row without a valid
//!   FICH, or after a terminator.
//! * A transmission starts with the first frame whose FICH is valid (a
//!   header frame, or a communication frame: late entry) and ends with a
//!   terminator, the loss of the grid, or a new header after communication
//!   frames.
//! * V/D type 2 voice: the vote of [`super::vd2_decode`]; a frame whose
//!   triples disagreed more than [`VD2_LOST_DISAGREE`] times, or whose
//!   frame's FICH failed (voice assumed because the last valid FICH of the
//!   transmission was a V/D type 2 communication frame), is marked lost.

use super::*;
use crate::nx::{fit, pattern, refit_levels, soft_dibit, Fit, NxFrontEnd, SymbolStream};
use num_complex::Complex32;

/// Rate the discriminator works at (the channel decimated to the nearest
/// integer fraction of the channel rate: 24 kHz from 72 kHz, 27.8 kHz from
/// 83.3 kHz, 5-6 samples per symbol).
pub const WORK_HZ: f64 = 26_000.0;
/// Channel filter: the wide emission (+-~5.6 kHz) with +-3 kHz of offset,
/// flat to 6.5 kHz, stop band from 11.5 kHz (under the Nyquist frequency
/// of the decimated rate's alias of the signal band).
const CHAN_CUT_HZ: f64 = 9_000.0;
const CHAN_TRANS_HZ: f64 = 5_000.0;
pub const ACQUIRE_R: f32 = 0.75;
pub const TRACK_R: f32 = 0.6;
pub const MIN_OUTER_HZ: f64 = 900.0;
pub const MAX_OUTER_HZ: f64 = 3_600.0;
pub const MAX_OFFSET_HZ: f32 = 4_000.0;
pub const MAX_MISSES: u32 = 4;
pub const MAX_BAD: u32 = 10;
/// More triples in disagreement than this: the voice frame is lost.
pub const VD2_LOST_DISAGREE: u32 = 9;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EndReason {
    Terminator,
    SyncLost,
    NewHeader,
    EndOfInput,
}

#[derive(Clone, Debug, PartialEq)]
pub enum YsfEvent {
    /// Every frame on the grid (time of its sync).
    Frame { time: f64, fich: Option<Fich>, found: bool },
    /// A transmission begins: its first valid FICH; `header` = with the
    /// header frame (otherwise taken in the middle); the call sign data
    /// read from that frame.
    Start { time: f64, fich: Fich, header: bool, csd: Csd },
    /// The call sign data known grew or changed.
    Identity { time: f64, csd: Csd },
    /// A V/D type 2 voice frame (20 ms): 49 bits after the vote (first in
    /// bit 48), the triples in disagreement, lost (do not play its bits);
    /// `fich`: its frame's FICH was valid (otherwise V/D type 2 is assumed
    /// from the transmission and the frame is lost).
    Voice { time: f64, bits: u64, disagreements: u32, lost: bool, fich: bool },
    /// A voice frame of another mode as received (72 or 144 bits).
    VoiceRaw { time: f64, dt: u8, bits: Vec<u8> },
    /// A data unit (DT`index`) with a valid CRC.
    Data { time: f64, index: u8, bytes: Vec<u8> },
    End { time: f64, reason: EndReason, duration: f64, frames: u32, bad: u32, voice: u32, csd: Csd, fich: Fich, header: bool },
}

impl YsfEvent {
    pub fn time(&self) -> f64 {
        match self {
            YsfEvent::Frame { time, .. }
            | YsfEvent::Start { time, .. }
            | YsfEvent::Identity { time, .. }
            | YsfEvent::Voice { time, .. }
            | YsfEvent::VoiceRaw { time, .. }
            | YsfEvent::Data { time, .. }
            | YsfEvent::End { time, .. } => *time,
        }
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct YsfStats {
    pub candidates: u32,
    pub fich_ok: u32,
    pub fich_bad: u32,
    pub dch_ok: u32,
    pub dch_bad: u32,
    pub transmissions: u32,
    pub late: u32,
    pub voice: u32,
    pub voice_lost: u32,
    pub data: u32,
}

#[derive(Clone, Copy, Debug)]
struct Grid {
    pos: f64,
    sps: f64,
    a: f32,
    b: f32,
    misses: u32,
    bad: u32,
    last_found: Option<f64>,
}

struct Tx {
    start: f64,
    last: f64,
    fich: Fich,
    csd: Csd,
    header: bool,
    /// A communication frame was seen.
    comm: bool,
    frames: u32,
    bad: u32,
    voice: u32,
}

pub struct YsfDecoder {
    fe: NxFrontEnd,
    fm: Vec<f32>,
    s: SymbolStream,
    sync: Vec<f32>,
    /// Sync symbol offsets at the nominal rate, rounded to samples, and the
    /// pattern's sum and variance (the free search).
    offs: Vec<usize>,
    pat_sum: f32,
    pat_var: f32,
    search_at: usize,
    grid: Option<Grid>,
    tx: Option<Tx>,
    stats: YsfStats,
    last_alive: Option<f64>,
    out: Vec<YsfEvent>,
    scratch: Scratch,
    v: Vec<f32>,
    soft: Vec<f32>,
    unit: Vec<f32>,
}

/// Plausible sync fit.
fn plausible(f: &Fit) -> bool {
    let d = 3.0 * f.a as f64;
    f.a > 0.0 && (MIN_OUTER_HZ..=MAX_OUTER_HZ).contains(&d) && f.b.abs() <= MAX_OFFSET_HZ
}

impl YsfDecoder {
    /// `sample_rate`: rate of the complex channel given to [`Self::process`]
    /// (the emission centred, at least ~36 kHz).
    pub fn new(sample_rate: f64) -> YsfDecoder {
        let decim = ((sample_rate / WORK_HZ).round() as usize).max(1);
        let fe = NxFrontEnd::with_channel(sample_rate, decim, CHAN_CUT_HZ, CHAN_TRANS_HZ);
        let s = SymbolStream::with_symbol_rate(fe.rate(), SYMBOL_RATE);
        let sync = pattern(SYNC, SYNC_SYMBOLS);
        let offs = (0..SYNC_SYMBOLS).map(|k| (k as f64 * s.sps()).round() as usize).collect();
        let pat_sum: f32 = sync.iter().sum();
        let pat_var = sync.iter().map(|v| v * v).sum::<f32>() - pat_sum * pat_sum / SYNC_SYMBOLS as f32;
        YsfDecoder {
            fe,
            fm: Vec::new(),
            s,
            sync,
            offs,
            pat_sum,
            pat_var,
            search_at: 0,
            grid: None,
            tx: None,
            stats: YsfStats::default(),
            last_alive: None,
            out: Vec::new(),
            scratch: Scratch::default(),
            v: Vec::with_capacity(FRAME_SYMBOLS),
            soft: Vec::with_capacity(FRAME_BITS),
            unit: Vec::with_capacity(360),
        }
    }

    pub fn process(&mut self, x: &[Complex32], out: &mut Vec<YsfEvent>) {
        self.fm.clear();
        self.fe.process(x, &mut self.fm, None);
        self.s.push(&self.fm);
        self.run();
        out.append(&mut self.out);
        let keep = match self.grid {
            Some(g) => (g.pos - 4.0 * g.sps).max(0.0) as usize,
            None => self.search_at,
        };
        self.s.discard_before(keep.saturating_sub(4 * self.s.sps().ceil() as usize));
    }

    /// End of input: the open transmission is closed.
    pub fn finish(&mut self, out: &mut Vec<YsfEvent>) {
        self.grid = None;
        self.close(EndReason::EndOfInput);
        out.append(&mut self.out);
    }

    /// A frame grid is held: the signal must keep being fed without gaps.
    pub fn locked(&self) -> bool {
        self.grid.is_some()
    }

    /// Time (decoder seconds) of the end of the last frame with a valid FICH.
    pub fn last_alive(&self) -> Option<f64> {
        self.last_alive
    }

    pub fn stats(&self) -> YsfStats {
        self.stats
    }

    /// Decoder time fed so far, s.
    pub fn time(&self) -> f64 {
        self.s.end() as f64 / self.s.rate()
    }

    pub fn heap_bytes(&self) -> usize {
        self.s.heap_bytes() + 4 * (self.fm.capacity() + self.v.capacity() + self.soft.capacity() + self.unit.capacity()) + 3000
    }

    fn time_of(&self, pos: f64) -> f64 {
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

    fn search(&mut self) -> bool {
        let sps = self.s.sps();
        let win = sps.ceil() as usize;
        let span = self.frame_span(sps) as usize + 2 * win;
        let start = self.search_at.max(self.s.start() + 1);
        if self.s.end() < start + span {
            return false;
        }
        let last = self.s.end() - span;
        let mut i = start;
        while i <= last {
            // Quick correlation at whole samples first (offsets rounded),
            // the exact fit only where it is close.
            if self.quick_r(i) < ACQUIRE_R - 0.1 {
                i += 1;
                continue;
            }
            let Some(f) = fit(&self.s, i as f64, sps, &self.sync) else { break };
            if f.r < ACQUIRE_R {
                i += 1;
                continue;
            }
            let mut best = (i, f.r);
            for j in i + 1..i + win {
                if let Some(g) = fit(&self.s, j as f64, sps, &self.sync) {
                    if g.r > best.1 {
                        best = (j, g.r);
                    }
                }
            }
            let pos = self.refine(best.0, sps);
            let f = fit(&self.s, pos, sps, &self.sync).unwrap_or(f);
            if !plausible(&f) {
                i = best.0 + 1;
                continue;
            }
            self.stats.candidates += 1;
            let fich = self.read_frame(pos, sps, f);
            if fich.is_some() {
                self.grid = Some(Grid { pos, sps, a: f.a, b: f.b, misses: 0, bad: 0, last_found: None });
                self.frame(pos, sps, true, fich);
                return true;
            }
            i = best.0 + 1;
        }
        self.search_at = last + 1;
        false
    }

    /// Normalised correlation of the sync at absolute sample `i`, symbol
    /// instants rounded to samples (0 if the samples are not there).
    fn quick_r(&self, i: usize) -> f32 {
        let (y, base) = self.s.values();
        let Some(j) = i.checked_sub(base) else { return 0.0 };
        if j + self.offs[SYNC_SYMBOLS - 1] >= y.len() {
            return 0.0;
        }
        let (mut sv, mut svv, mut spv) = (0f32, 0f32, 0f32);
        for (o, p) in self.offs.iter().zip(&self.sync) {
            let v = y[j + o];
            sv += v;
            svv += v * v;
            spv += p * v;
        }
        let n = SYNC_SYMBOLS as f32;
        let cov = spv - self.pat_sum * sv / n;
        let varv = svv - sv * sv / n;
        if varv <= 0.0 || cov <= 0.0 {
            return 0.0;
        }
        cov / (self.pat_var * varv).sqrt()
    }

    /// Fractional position of the sync around integer `i`.
    fn refine(&self, i: usize, sps: f64) -> f64 {
        let r = |k: usize| fit(&self.s, k as f64, sps, &self.sync).map(|f| f.r as f64).unwrap_or(0.0);
        let (rm, r0, rp) = (r(i.saturating_sub(1)), r(i), r(i + 1));
        let den = rm - 2.0 * r0 + rp;
        let mut pos = i as f64;
        if i > 0 && den < 0.0 {
            pos += (0.5 * (rm - rp) / den).clamp(-0.5, 0.5);
        }
        pos
    }

    /// Best sync within +-1.5 symbols of `pred`.
    fn find_near(&self, pred: f64, sps: f64) -> Option<(f64, Fit)> {
        let lo = (pred - 1.5 * sps).floor().max(self.s.start() as f64 + 1.0) as usize;
        let hi = (pred + 1.5 * sps).ceil() as usize;
        let mut best: Option<(usize, f32)> = None;
        for j in lo..=hi {
            let Some(g) = fit(&self.s, j as f64, sps, &self.sync) else { continue };
            if best.is_none_or(|b| g.r > b.1) {
                best = Some((j, g.r));
            }
        }
        let (j, r) = best?;
        if r < TRACK_R {
            return None;
        }
        let pos = self.refine(j, sps);
        let f = fit(&self.s, pos, sps, &self.sync)?;
        plausible(&f).then_some((pos, f))
    }

    /// One frame on the grid; true if consumed.
    fn track(&mut self) -> bool {
        let g = self.grid.expect("tracking");
        if (self.s.end() as f64) < g.pos + self.frame_span(g.sps) + 2.0 * g.sps {
            return false;
        }
        let (pos, f, found) = match self.find_near(g.pos, g.sps) {
            Some((p, f)) => (p, f, true),
            None => (g.pos, Fit { r: 0.0, a: g.a, b: g.b }, false),
        };
        let mut sps = g.sps;
        if found {
            if let Some(prev) = g.last_found {
                let n = ((pos - prev) / (FRAME_SYMBOLS as f64 * sps)).round().max(1.0);
                let meas = (pos - prev) / (n * FRAME_SYMBOLS as f64);
                let nominal = self.s.sps();
                sps = (0.8 * sps + 0.2 * meas).clamp(nominal * 0.995, nominal * 1.005);
            }
        }
        let fich = self.read_frame(pos, sps, f);
        self.frame(pos, sps, found, fich);
        true
    }

    /// Reads the frame at `pos`: levels, soft bits (`self.soft`, 960) and
    /// the FICH. Returns the FICH and the fitted levels.
    fn read_frame(&mut self, pos: f64, sps: f64, f: Fit) -> Option<(Fich, f32, f32)> {
        self.v.clear();
        for k in 0..FRAME_SYMBOLS {
            self.v.push(self.s.at(pos + k as f64 * sps).unwrap_or(f.b));
        }
        let (a, b) = refit_levels(&self.v, f.a, f.b);
        self.soft.clear();
        for &x in &self.v {
            let u = if a != 0.0 { (x - b) / a } else { 0.0 };
            let (s1, s2) = soft_dibit(u);
            self.soft.push(s1);
            self.soft.push(s2);
        }
        fich_decode(&self.soft[SYNC_BITS..SYNC_BITS + FICH_BITS], &mut self.scratch).map(|(fi, _)| (fi, a, b))
    }

    fn payload_part(&mut self, parts: &[(usize, usize)]) {
        self.unit.clear();
        for &(st, len) in parts {
            self.unit.extend_from_slice(&self.soft[PAYLOAD_START + st..PAYLOAD_START + st + len]);
        }
    }

    /// The frame just read (`self.soft`) at `pos`.
    fn frame(&mut self, pos: f64, sps: f64, found: bool, fich: Option<(Fich, f32, f32)>) {
        let t = self.time_of(pos);
        let mut g = self.grid.expect("on the grid");
        g.sps = sps;
        g.last_found = found.then_some(pos);
        if found || fich.is_some() {
            g.misses = 0;
        } else {
            g.misses += 1;
        }
        self.out.push(YsfEvent::Frame { time: t, fich: fich.map(|x| x.0), found });
        let mut ended = false;
        match fich {
            Some((fi, a, b)) => {
                g.a = a;
                g.b = b;
                g.bad = 0;
                self.stats.fich_ok += 1;
                self.last_alive = Some(t + FRAME_BITS as f64 / BIT_RATE);
                ended = self.content(t, fi);
            }
            None => {
                g.bad += 1;
                self.stats.fich_bad += 1;
                let vd2 = self.tx.as_ref().is_some_and(|x| x.comm && x.fich.fi == FI_COMM && x.fich.dt == DT_VD2);
                if let Some(x) = self.tx.as_mut() {
                    x.bad += 1;
                }
                if vd2 && found {
                    // Voice frames kept in step for the vocoder, not played.
                    for (st, len) in Layout::Vd2.voice_parts() {
                        let (bits, dis) = vd2_decode(&self.soft[PAYLOAD_START + st..PAYLOAD_START + st + len]);
                        let tv = t + (PAYLOAD_START + st) as f64 / BIT_RATE;
                        self.stats.voice += 1;
                        self.stats.voice_lost += 1;
                        self.out.push(YsfEvent::Voice { time: tv, bits, disagreements: dis, lost: true, fich: false });
                        if let Some(x) = self.tx.as_mut() {
                            x.voice += 1;
                        }
                    }
                }
            }
        }
        let next = FRAME_SYMBOLS as f64 * sps;
        if ended {
            self.grid = None;
            self.search_at = (pos + next - 2.0 * sps).max(0.0) as usize;
        } else if g.misses >= MAX_MISSES || g.bad >= MAX_BAD {
            self.grid = None;
            self.search_at = (pos + next - 2.0 * sps).max(0.0) as usize;
            self.close(EndReason::SyncLost);
        } else {
            g.pos = pos + next;
            self.grid = Some(g);
        }
    }

    /// Content of a frame with a valid FICH; true if it ended the
    /// transmission (terminator).
    fn content(&mut self, t: f64, fi: Fich) -> bool {
        if fi.fi == FI_TEST {
            return false;
        }
        if fi.fi == FI_HEADER && self.tx.as_ref().is_some_and(|x| x.comm) {
            self.close(EndReason::NewHeader);
        }
        let new = self.tx.is_none();
        if new {
            self.tx = Some(Tx { start: t, last: t, fich: fi, csd: Csd::default(), header: fi.fi == FI_HEADER, comm: false, frames: 0, bad: 0, voice: 0 });
            if fi.fi != FI_HEADER {
                self.stats.late += 1;
            }
        }
        let Some(layout) = fi.layout() else { return false };
        let mut changed = false;
        for (k, parts) in layout.dch_parts().iter().enumerate() {
            self.payload_part(parts);
            let unit = unit_of(&fi, k);
            match dch_decode(&self.unit, &mut self.scratch) {
                Some((bytes, _)) => {
                    self.stats.dch_ok += 1;
                    match unit {
                        Some(Unit::Data(n)) => {
                            self.stats.data += 1;
                            self.out.push(YsfEvent::Data { time: t, index: n, bytes });
                        }
                        Some(u) => changed |= self.tx.as_mut().expect("open").csd.apply(u, &bytes),
                        None => {}
                    }
                }
                None => self.stats.dch_bad += 1,
            }
        }
        let x = self.tx.as_mut().expect("open");
        x.fich = fi;
        x.frames += 1;
        x.comm |= fi.fi == FI_COMM;
        x.last = t + FRAME_BITS as f64 / BIT_RATE;
        let csd = x.csd;
        if new {
            self.out.push(YsfEvent::Start { time: t, fich: fi, header: fi.fi == FI_HEADER, csd });
        } else if changed {
            self.out.push(YsfEvent::Identity { time: t, csd });
        }
        for (st, len) in layout.voice_parts() {
            let tv = t + (PAYLOAD_START + st) as f64 / BIT_RATE;
            let soft = &self.soft[PAYLOAD_START + st..PAYLOAD_START + st + len];
            if layout == Layout::Vd2 {
                let (bits, dis) = vd2_decode(soft);
                let lost = dis > VD2_LOST_DISAGREE;
                self.stats.voice += 1;
                self.stats.voice_lost += lost as u32;
                self.tx.as_mut().expect("open").voice += 1;
                self.out.push(YsfEvent::Voice { time: tv, bits, disagreements: dis, lost, fich: true });
            } else {
                let bits = soft.iter().map(|&v| (v > 0.0) as u8).collect();
                self.out.push(YsfEvent::VoiceRaw { time: tv, dt: fi.dt, bits });
            }
        }
        if fi.fi == FI_TERM {
            self.close(EndReason::Terminator);
            return true;
        }
        false
    }

    fn close(&mut self, reason: EndReason) {
        let Some(x) = self.tx.take() else { return };
        self.stats.transmissions += 1;
        self.out.push(YsfEvent::End {
            time: x.last,
            reason,
            duration: x.last - x.start,
            frames: x.frames,
            bad: x.bad,
            voice: x.voice,
            csd: x.csd,
            fich: x.fich,
            header: x.header,
        });
    }
}
