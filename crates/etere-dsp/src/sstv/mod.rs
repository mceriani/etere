//! SSTV (slow-scan television) reception as a library: real audio in (any
//! rate from 8 to 48 kHz) or the receiver's complex channel, events out
//! (picture started, lines drawn, picture ended).
//!
//! - **Input** ([`front`]): the 1100-2300 Hz band brought to 0 Hz, about
//!   6 kS/s, instantaneous frequency per sample. The frequencies are kept on
//!   a "tape" (one byte per sample, 6 Hz steps; 0 = no signal): the last
//!   [`HISTORY_S`] while waiting, the whole picture while receiving one, so
//!   that the lines can be drawn again with the final timing (a straight
//!   picture).
//! - **Start by header**: the VIS header (two leaders with their break,
//!   start bit, 7 bits, even parity, stop bit) checked on 1 ms means, the
//!   code known in [`modes::MODES`]; the tuning error from the leaders.
//! - **Start by rhythm** (tuned in after the start): sync pulses at one
//!   mode's line period several times in a row (the shortest period that
//!   fits: Robot 72's is twice Robot 36's), the sync length class, then the
//!   line content checked (pixels in the 1500-2300 Hz band).
//! - **Line clock**: every sync measured on the tape (box correlation,
//!   centre of the half-height points), a straight line fitted through all
//!   of them (sync time against line number, outliers dropped): its slope
//!   is the sender's clock. When the fit moves the lines already drawn by
//!   more than a fraction of a pixel, they are drawn again. The clock runs
//!   on without syncs for [`LOST_S`]; a unit without sync and without
//!   picture content has no signal (drawn black).
//! - **End**: a header-started picture after its last line, any picture
//!   when the signal has been lost for [`LOST_S`] (it ends at the last line
//!   with signal). A rhythm-started picture is placed at the end so that
//!   its last line received is the picture's last.
//!
//! The result does not depend on how the input is split into blocks: every
//! decision is taken at a fixed sample of the stream.
//!
//! Written for Etere from the published mode specifications; no code was
//! taken from other projects.

pub mod front;
pub mod modes;
pub mod synth;

use std::collections::VecDeque;

use num_complex::Complex32;

use front::Front;
pub use modes::{Family, Mode, Part, MODES};

/// Tape kept while waiting for a picture, s.
pub const HISTORY_S: f64 = 14.0;
/// The line clock runs on without signal this long, s.
pub const LOST_S: f64 = 5.0;
/// Sync search, either side of the predicted position, ms.
const SEARCH_MS: f64 = 10.0;
/// Tape: frequency of code 1 and the step, Hz (code 0: no signal).
const Q_BASE: f32 = 1000.0;
const Q_STEP: f32 = 6.0;
/// A sample is "no signal" below this fraction of the slow mean power.
const FLOOR: f32 = 1e-3;
/// Slow mean power time constant, s.
const POWER_TAU_S: f64 = 4.0;
/// Click suppression (see `SstvDecoder::p_fast`).
const CLICK_TAU_S: f64 = 0.02;
const CLICK_DIP: f32 = 0.15;
/// Header tolerances, Hz: leader against 1900, bits and syncs against
/// their tones (after the tuning error).
const LEADER_TOL_HZ: f64 = 125.0;
const LEADER_SPREAD_HZ: f64 = 50.0;
/// Share of the leaders' bins within `LEADER_SPREAD_HZ` of their median (at
/// 12 dB S/N in 3 kHz about 0.8 of them are).
const LEADER_SHARE: f64 = 0.65;
const BIT_TOL_HZ: f64 = 70.0;
/// Idle sync pulses: 1 ms means in this band, Hz.
const PULSE_LO_HZ: f32 = 1000.0;
const PULSE_HI_HZ: f32 = 1390.0;
/// Rhythm: pulses found at the period before the newest (of the last
/// [`RHYTHM_LOOK`] periods), at most [`RHYTHM_MISS`] missing.
const RHYTHM_HITS: usize = 4;
const RHYTHM_LOOK: usize = 6;
const RHYTHM_MISS: usize = 1;
/// Largest clock error accepted, ppm (the fit is held within it).
const MAX_PPM: f64 = 4000.0;
/// Picture content: share of the scan samples inside the pixel band.
const CONTENT_MIN: f64 = 0.6;
/// Sync frequency spread (Hz, standard deviation) above which the signal
/// is "weak".
const WEAK_PIXEL_MS: f64 = 0.67;
const WEAK_SD_HZ: f64 = 90.0;

/// How a picture started.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Start {
    Header,
    Rhythm,
}

impl Start {
    pub fn word(self) -> &'static str {
        match self {
            Start::Header => "header",
            Start::Rhythm => "rhythm",
        }
    }
}

/// A finished picture's facts.
#[derive(Clone, Debug)]
pub struct PictureInfo {
    pub mode: &'static Mode,
    pub start: Start,
    /// The header's code (header start only).
    pub vis: Option<u8>,
    /// Lines received, counted from 1: `first_line..=last_line` of the
    /// mode's height.
    pub first_line: usize,
    pub last_line: usize,
    pub complete: bool,
    /// Tones higher than nominal by this much, Hz (taken off).
    pub tuning_hz: f64,
    /// The sender's clock is fast by this much (lines shorter), ppm.
    pub clock_ppm: f64,
    pub weak: bool,
    /// Stream time of the start (header or first line received) and of the
    /// last line's end, s from the decoder's first sample.
    pub start_s: f64,
    pub end_s: f64,
}

/// A finished picture: RGB, `width * height * 3` bytes, lines not
/// received black.
#[derive(Clone, Debug)]
pub struct Picture {
    pub info: PictureInfo,
    pub rgb: Vec<u8>,
}

#[derive(Debug)]
pub enum Event {
    Started { mode: &'static Mode, start: Start },
    /// Rows `first..=last` of the picture in progress were drawn (again).
    Lines { first: usize, last: usize },
    Ended(Box<Picture>),
}

/// The picture being received (rows fill from the top; a rhythm-started
/// one is placed at its end).
pub struct Live<'a> {
    pub mode: &'static Mode,
    pub start: Start,
    pub rgb: &'a [u8],
    /// Rows drawn so far.
    pub rows: usize,
    /// Lines received so far.
    pub lines: usize,
    pub tuning_hz: f64,
    pub clock_ppm: f64,
    pub weak: bool,
    pub start_s: f64,
}

#[derive(Clone, Copy, Debug)]
struct Pulse {
    /// Centre, tape sample.
    t: f64,
    class: u8,
    hz: f32,
}

/// The tape: decoded frequency of a sample, None without signal.
struct Tape {
    data: VecDeque<u8>,
    t0: u64,
}

impl Tape {
    #[inline]
    fn get(&self, i: i64) -> Option<f32> {
        if i < self.t0 as i64 {
            return None;
        }
        match self.data.get((i - self.t0 as i64) as usize) {
            Some(&c) if c > 0 => Some(Q_BASE + (c - 1) as f32 * Q_STEP),
            _ => None,
        }
    }

    fn end(&self) -> u64 {
        self.t0 + self.data.len() as u64
    }

    /// Mean frequency over the stretch `[a, b)` (samples, fractional) and
    /// the weight of the samples with signal.
    fn mean(&self, a: f64, b: f64) -> (f64, f64) {
        let (mut s, mut w) = (0.0, 0.0);
        let mut i = a.floor() as i64;
        while (i as f64) < b {
            let ov = b.min(i as f64 + 1.0) - a.max(i as f64);
            if ov > 0.0 {
                if let Some(f) = self.get(i) {
                    s += ov * f as f64;
                    w += ov;
                }
            }
            i += 1;
        }
        (if w > 0.0 { s / w } else { 0.0 }, w)
    }
}

fn quant(f: f32) -> u8 {
    (((f - Q_BASE) / Q_STEP).round() + 1.0).clamp(1.0, 255.0) as u8
}

/// A measured sync.
struct SyncMeas {
    /// Start, tape sample.
    t: f64,
    hz: f64,
    sd: f64,
}

/// Sync of length `len` (samples) near `pred` (its start), within `w`.
fn measure_sync(tape: &Tape, pred: f64, len: f64, w: f64, off: f64) -> Option<SyncMeas> {
    let l = (len.round() as i64).max(3);
    // The box's start is searched within `w` of `pred`; its half-maximum
    // crossings may lie up to `l` further out on either side.
    let wi = w.ceil() as i64;
    let lo = pred.floor() as i64 - wi - l;
    let hi = pred.ceil() as i64 + wi + l;
    let n = (hi - lo + 1) as usize;
    let mut pre = Vec::with_capacity(n + l as usize + 1);
    pre.push(0.0f64);
    for i in lo..hi + l {
        let u = tape.get(i).map_or(0.0, |f| ((1450.0 - (f as f64 - off)) / 200.0).clamp(0.0, 1.0));
        pre.push(pre.last().unwrap() + u);
    }
    let s: Vec<f64> = (0..n).map(|j| pre[j + l as usize] - pre[j]).collect();
    let (c0, c1) = (l as usize, n - l as usize);
    let (jm, &smax) = s[c0..c1].iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1))?;
    let jm = jm + c0;
    if smax < 0.6 * l as f64 {
        return None;
    }
    let half = smax / 2.0;
    let mut j = jm;
    while j > 0 && s[j - 1] > half {
        j -= 1;
    }
    if j == 0 {
        return None;
    }
    let left = (j - 1) as f64 + (half - s[j - 1]) / (s[j] - s[j - 1]);
    let mut k = jm;
    while k + 1 < n && s[k + 1] > half {
        k += 1;
    }
    if k + 1 >= n {
        return None;
    }
    let right = k as f64 + (s[k] - half) / (s[k] - s[k + 1]);
    if right - left > 1.6 * l as f64 {
        return None;
    }
    let t = lo as f64 + (left + right) / 2.0;
    let (mut sum, mut sq, mut cnt) = (0.0, 0.0, 0.0);
    for i in (t + 0.2 * len).ceil() as i64..(t + 0.8 * len).floor() as i64 {
        if let Some(f) = tape.get(i) {
            sum += f as f64;
            sq += (f as f64) * (f as f64);
            cnt += 1.0;
        }
    }
    if cnt < 2.0 {
        return None;
    }
    let hz = sum / cnt;
    Some(SyncMeas { t, hz, sd: (sq / cnt - hz * hz).max(0.0).sqrt() })
}

/// Robot 36 rows kept for the chroma of the neighbouring line.
struct R36Rows {
    y: Vec<u8>,
    c: Vec<u8>,
    have: Vec<bool>,
    /// Separators agreeing (+) or not (-) with the index parity.
    vote: i64,
}

/// One unit's values: per part the pixel values (None = no signal).
struct UnitValues {
    parts: Vec<(Part, Vec<Option<f64>>)>,
    sep_hz: Option<f64>,
    content: f64,
}

/// The picture being received.
struct Pic {
    mode: &'static Mode,
    start: Start,
    vis: Option<u8>,
    /// Samples per ms (tape rate).
    spm: f64,
    b_nom: f64,
    sync_off: f64,
    sync_len: f64,
    /// Sync start of unit k = a + b * k (tape samples).
    a: f64,
    b: f64,
    pts: Vec<(f64, f64)>,
    /// Header pictures: the sync of unit 0 as the header puts it.
    anchor: Option<f64>,
    /// The header's falling edge (same header seen again: ignored).
    edge: Option<f64>,
    off: f64,
    off_fixed: bool,
    /// Header pictures whose lead-in (`Mode::pre`) not every transmitter
    /// sends (Scottie's first sync): its length in samples, until the
    /// first sync found says whether it was there.
    pre_unsure: Option<f64>,
    off_acc: (f64, f64),
    sd_acc: (f64, f64),
    drawn: (f64, f64, f64),
    next: usize,
    cap: usize,
    found: Vec<bool>,
    sig: Vec<bool>,
    last_sig: Option<usize>,
    rgb: Vec<u8>,
    r36: Option<R36Rows>,
    rows: usize,
    start_s: f64,
    /// Tape sample before which nothing is needed.
    keep_from: u64,
}

impl Pic {
    fn new(mode: &'static Mode, start: Start, rate: f64) -> Pic {
        let spm = rate / 1000.0;
        let (so, sl) = mode.sync();
        let units = mode.units();
        Pic {
            mode,
            start,
            vis: None,
            spm,
            b_nom: mode.unit_ms() * spm,
            sync_off: so * spm,
            sync_len: sl * spm,
            a: 0.0,
            b: mode.unit_ms() * spm,
            pts: Vec::with_capacity(units + 1),
            anchor: None,
            edge: None,
            off: 0.0,
            off_fixed: false,
            pre_unsure: None,
            off_acc: (0.0, 0.0),
            sd_acc: (0.0, 0.0),
            drawn: (0.0, 0.0, 0.0),
            next: 0,
            cap: units,
            found: vec![false; units],
            sig: vec![false; units],
            last_sig: None,
            rgb: vec![0; mode.width * mode.height * 3],
            r36: (mode.family == Family::Robot36).then(|| R36Rows { y: vec![0; mode.width * mode.height], c: vec![128; mode.width * mode.height], have: vec![false; mode.height], vote: 0 }),
            rows: 0,
            start_s: 0.0,
            keep_from: 0,
        }
    }

    fn heap_bytes(&self) -> usize {
        self.rgb.capacity() + self.found.capacity() * 2 + self.pts.capacity() * 16 + self.r36.as_ref().map_or(0, |r| r.y.capacity() + r.c.capacity() + r.have.capacity())
    }

    fn sigma(&self) -> f64 {
        self.b / self.b_nom
    }

    fn unit_start(&self, k: f64) -> f64 {
        self.a + self.b * k - self.sync_off * self.sigma()
    }

    /// Tape sample after which unit `k` can be processed.
    fn due(&self, k: usize) -> f64 {
        let end = self.unit_start(k as f64) + self.b;
        let sync_end = self.a + self.b * k as f64 + self.sync_len * self.sigma() + SEARCH_MS * self.spm;
        end.max(sync_end) + 2.0
    }

    fn ppm(&self) -> f64 {
        (self.b_nom / self.b - 1.0) * 1e6
    }

    /// Mean spread of the frequency in the syncs found, Hz.
    fn sync_sd(&self) -> f64 {
        if self.sd_acc.1 > 0.0 {
            self.sd_acc.0 / self.sd_acc.1
        } else {
            0.0
        }
    }

    fn weak(&self) -> bool {
        let sd = if self.sd_acc.1 > 0.0 { self.sd_acc.0 / self.sd_acc.1 } else { f64::INFINITY };
        let found = self.found[..self.next.min(self.cap)].iter().filter(|&&f| f).count();
        sd > WEAK_SD_HZ || (found as f64) < 0.7 * self.sig[..self.next.min(self.cap)].iter().filter(|&&f| f).count() as f64
    }

    /// Least squares through the measured syncs (and the header's anchor),
    /// outliers dropped once; the slope held within [`MAX_PPM`].
    fn fit(&mut self) {
        let mut pts: Vec<(f64, f64)> = self.pts.clone();
        if let Some(t) = self.anchor {
            pts.push((0.0, t));
        }
        if pts.is_empty() {
            return;
        }
        let span = pts.iter().map(|p| p.0).fold(f64::NEG_INFINITY, f64::max) - pts.iter().map(|p| p.0).fold(f64::INFINITY, f64::min);
        let line = |p: &[(f64, f64)], b_fixed: Option<f64>| -> (f64, f64) {
            let n = p.len() as f64;
            let mk = p.iter().map(|q| q.0).sum::<f64>() / n;
            let mt = p.iter().map(|q| q.1).sum::<f64>() / n;
            let b = b_fixed.unwrap_or_else(|| {
                let sxy: f64 = p.iter().map(|q| (q.0 - mk) * (q.1 - mt)).sum();
                let sxx: f64 = p.iter().map(|q| (q.0 - mk) * (q.0 - mk)).sum();
                sxy / sxx
            });
            (mt - b * mk, b)
        };
        let fixed = if pts.len() >= 3 && span >= 2.0 { None } else { Some(self.b) };
        let (mut a, mut b) = line(&pts, fixed);
        if pts.len() >= 4 {
            let mut res: Vec<f64> = pts.iter().map(|p| (p.1 - a - b * p.0).abs()).collect();
            res.sort_by(f64::total_cmp);
            let lim = (4.0 * 1.4826 * res[res.len() / 2]).max(0.3 * self.spm);
            let kept: Vec<(f64, f64)> = pts.iter().copied().filter(|p| (p.1 - a - b * p.0).abs() <= lim).collect();
            if kept.len() >= 3 && kept.len() < pts.len() {
                (a, b) = line(&kept, fixed);
            }
        }
        let lim = MAX_PPM * 1e-6;
        if (b / self.b_nom - 1.0).abs() > lim {
            b = self.b_nom * (1.0 + lim * (b / self.b_nom - 1.0).signum());
            let n = pts.len() as f64;
            a = pts.iter().map(|q| q.1 - b * q.0).sum::<f64>() / n;
        }
        self.a = a;
        self.b = b;
    }

    /// The values of unit `k` with the current timing.
    fn values(&self, tape: &Tape, k: usize) -> UnitValues {
        let sigma = self.sigma();
        let mut t = self.unit_start(k as f64);
        let w = self.mode.width;
        let mut parts = Vec::with_capacity(4);
        let mut sep_hz = None;
        let (mut inside, mut total) = (0.0, 0.0);
        // Weak signal: each pixel averaged over at least `WEAK_PIXEL_MS`
        // (less noise for some sharpness: at 12 dB S/N +3 dB PSNR on Robot 36,
        // +4.5 dB on PD120, measured).
        let min_w = if self.sync_sd() > WEAK_SD_HZ { WEAK_PIXEL_MS * self.spm } else { 0.0 };
        for &(p, ms) in self.mode.unit {
            let len = ms * self.spm * sigma;
            match p {
                Part::Sync | Part::Gap(_) => {}
                Part::Sep => {
                    let (f, wt) = tape.mean(t + 0.2 * len, t + 0.8 * len);
                    if wt > 0.3 * len {
                        sep_hz = Some(f - self.off);
                    }
                }
                _ => {
                    let n = if p == Part::Chroma { w / 2 } else { w };
                    let px = len / n as f64;
                    let mut v = Vec::with_capacity(n);
                    for i in 0..n {
                        let c = t + (i as f64 + 0.5) * px;
                        let h = px.max(min_w) / 2.0;
                        let (a, b) = (c - h, c + h);
                        let (f, wt) = tape.mean(a, b);
                        v.push((wt >= 0.3 * (b - a)).then(|| modes::value_of(f - self.off)));
                    }
                    for i in t.ceil() as i64..(t + len).floor() as i64 {
                        total += 1.0;
                        if let Some(f) = tape.get(i) {
                            let f = f as f64 - self.off;
                            if (1400.0..=2450.0).contains(&f) {
                                inside += 1.0;
                            }
                        }
                    }
                    parts.push((p, v));
                }
            }
            t += len;
        }
        UnitValues { parts, sep_hz, content: if total > 0.0 { inside / total } else { 0.0 } }
    }

    /// Robot 36: the chroma of unit k is R-Y (true) or B-Y.
    fn r36_is_ry(&self, k: usize) -> bool {
        let p0 = match self.start {
            Start::Header => 0,
            Start::Rhythm => i64::from(self.r36.as_ref().is_some_and(|r| r.vote < 0)),
        };
        (k as i64 + p0) % 2 == 0
    }

    fn put_rgb(&mut self, row: usize, x: usize, rgb: (f64, f64, f64)) {
        let i = (row * self.mode.width + x) * 3;
        self.rgb[i] = rgb.0.round().clamp(0.0, 255.0) as u8;
        self.rgb[i + 1] = rgb.1.round().clamp(0.0, 255.0) as u8;
        self.rgb[i + 2] = rgb.2.round().clamp(0.0, 255.0) as u8;
    }

    /// Draws unit k (rows of the current buffer); returns the rows drawn.
    fn draw(&mut self, tape: &Tape, k: usize) -> (usize, usize) {
        let v = self.values(tape, k);
        let w = self.mode.width;
        let lpu = self.mode.lines_per_unit();
        let blank = !self.sig[k];
        let get = |p: Part| v.parts.iter().find(|q| q.0 == p).map(|q| &q.1);
        let at = |a: Option<&Vec<Option<f64>>>, x: usize| a.and_then(|a| a[x * a.len() / w]);
        match self.mode.family {
            Family::Martin | Family::Scottie => {
                let (r, g, b) = (get(Part::R), get(Part::G), get(Part::B));
                for x in 0..w {
                    let px = match (at(r, x), at(g, x), at(b, x)) {
                        (Some(r), Some(g), Some(b)) if !blank => (r, g, b),
                        _ => (0.0, 0.0, 0.0),
                    };
                    self.put_rgb(k, x, px);
                }
                (k, k)
            }
            Family::Robot72 | Family::Pd => {
                let (ry, by) = (get(Part::Ry), get(Part::By));
                let ys = if lpu == 2 { vec![get(Part::Y), get(Part::Y2)] } else { vec![get(Part::Y)] };
                for (j, y) in ys.into_iter().enumerate() {
                    for x in 0..w {
                        let px = match (at(y, x), at(ry, x), at(by, x)) {
                            (Some(y), Some(r), Some(b)) if !blank => modes::from_ycc(y, r, b),
                            _ => (0.0, 0.0, 0.0),
                        };
                        self.put_rgb(k * lpu + j, x, px);
                    }
                }
                (k * lpu, k * lpu + lpu - 1)
            }
            Family::Robot36 => {
                let (y, c) = (get(Part::Y), get(Part::Chroma));
                if let Some(r) = self.r36.as_mut() {
                    for x in 0..w {
                        let (yy, cc) = match (at(y, x), at(c, x)) {
                            (Some(yy), Some(cc)) if !blank => (yy, cc),
                            _ => (f64::NAN, 128.0),
                        };
                        r.y[k * w + x] = if yy.is_nan() { 0 } else { yy.round().clamp(0.0, 255.0) as u8 };
                        r.c[k * w + x] = cc.round().clamp(0.0, 255.0) as u8;
                    }
                    r.have[k] = !blank && y.is_some();
                }
                let lo = k.saturating_sub(1);
                for row in lo..=k {
                    self.r36_row(row);
                }
                (lo, k)
            }
        }
    }

    /// Robot 36: row `k` from its luminance, its chroma and the
    /// neighbouring line's.
    fn r36_row(&mut self, k: usize) {
        let w = self.mode.width;
        let ry_own = self.r36_is_ry(k);
        let partner = if ry_own { k + 1 } else { k.wrapping_sub(1) };
        let Some(r) = self.r36.as_ref() else { return };
        if !r.have[k] {
            for x in 0..w {
                self.put_rgb(k, x, (0.0, 0.0, 0.0));
            }
            return;
        }
        let other_have = partner < self.mode.height && r.have[partner];
        let mut row = Vec::with_capacity(w);
        for x in 0..w {
            let y = r.y[k * w + x] as f64;
            let own = r.c[k * w + x] as f64;
            let other = if other_have { r.c[partner * w + x] as f64 } else { 128.0 };
            let (ry, by) = if ry_own { (own, other) } else { (other, own) };
            row.push(modes::from_ycc(y, ry, by));
        }
        for (x, px) in row.into_iter().enumerate() {
            self.put_rgb(k, x, px);
        }
    }

    /// All units processed so far drawn again with the current timing.
    fn redraw(&mut self, tape: &Tape) {
        for k in 0..self.next {
            self.draw(tape, k);
        }
        self.drawn = (self.a, self.b, self.off);
    }

    /// Lines received so far.
    fn lines(&self) -> usize {
        self.last_sig.map_or(0, |l| (l + 1) * self.mode.lines_per_unit())
    }
}

/// The SSTV receiver.
pub struct SstvDecoder {
    front: Front,
    rate: f64,
    buf: Vec<(f32, f32)>,
    tape: Tape,
    p_slow: f32,
    /// Power over about [`CLICK_TAU_S`], and the last code kept: a sample
    /// whose power dips under [`CLICK_DIP`] of it (an FM click in noise)
    /// repeats the code before it.
    p_fast: f32,
    pf_alpha: f32,
    last_code: u8,
    p_alpha: f32,
    /// Bins of about 1 ms: their length (samples), what is being summed,
    /// the means (NaN without signal) and the index of the first kept.
    bl: usize,
    bin_sum: f64,
    bin_cnt: usize,
    bin_fill: usize,
    bins: VecDeque<f32>,
    bins0: u64,
    run: Option<(u64, usize, f64)>,
    pulses: VecDeque<Pulse>,
    pic: Option<Pic>,
    events: Vec<Event>,
    peak_heap: usize,
}

impl SstvDecoder {
    /// Real audio at `rate` (8 to 48 kHz).
    pub fn new(rate: f64) -> SstvDecoder {
        Self::with_front(Front::new(rate, true, 0.0))
    }

    /// Complex samples at `rate` in which the audio frequency
    /// [`front::CENTRE_HZ`] lies at `shift_hz` (the receiver's channel;
    /// higher audio frequencies higher in it).
    pub fn new_iq(rate: f64, shift_hz: f64) -> SstvDecoder {
        Self::with_front(Front::new(rate, false, shift_hz))
    }

    /// Complex input: the audio's centre moved (a small retune).
    pub fn set_shift(&mut self, shift_hz: f64) {
        self.front.set_shift(shift_hz);
    }

    fn with_front(front: Front) -> SstvDecoder {
        let rate = front.output_rate();
        let bl = ((rate / 1000.0).round() as usize).max(1);
        SstvDecoder {
            front,
            rate,
            buf: Vec::with_capacity(4096),
            tape: Tape { data: VecDeque::with_capacity((HISTORY_S * 1.2 * rate) as usize), t0: 0 },
            p_slow: 0.0,
            p_fast: 0.0,
            pf_alpha: (1.0 / (CLICK_TAU_S * rate)) as f32,
            last_code: 0,
            p_alpha: (1.0 / (POWER_TAU_S * rate)) as f32,
            bl,
            bin_sum: 0.0,
            bin_cnt: 0,
            bin_fill: 0,
            bins: VecDeque::with_capacity(1300),
            bins0: 0,
            run: None,
            pulses: VecDeque::with_capacity(64),
            pic: None,
            events: Vec::new(),
            peak_heap: 0,
        }
    }

    /// The tape rate (about 6 kS/s).
    pub fn rate(&self) -> f64 {
        self.rate
    }

    /// Real audio; events appended to `out`.
    pub fn process(&mut self, x: &[f32], out: &mut Vec<Event>) {
        let mut buf = std::mem::take(&mut self.buf);
        for c in x.chunks(4096) {
            buf.clear();
            self.front.process_real(c, &mut buf);
            for &(f, p) in &buf {
                self.push(f, p);
            }
        }
        self.buf = buf;
        out.append(&mut self.events);
    }

    /// Complex input (see [`SstvDecoder::new_iq`]).
    pub fn process_iq(&mut self, x: &[Complex32], out: &mut Vec<Event>) {
        let mut buf = std::mem::take(&mut self.buf);
        for c in x.chunks(4096) {
            buf.clear();
            self.front.process_iq(c, &mut buf);
            for &(f, p) in &buf {
                self.push(f, p);
            }
        }
        self.buf = buf;
        out.append(&mut self.events);
    }

    /// The input has ended: a picture in progress ends with what it has.
    pub fn flush(&mut self, out: &mut Vec<Event>) {
        if let Some(p) = self.pic.take() {
            self.finish(p);
        }
        out.append(&mut self.events);
    }

    /// The caller's gate saw nothing worth decoding in the next `n` input
    /// samples (no picture is being received): time moves on, the waiting
    /// state starts again empty. With a picture in progress the samples
    /// are not skipped: the caller feeds them.
    pub fn skip(&mut self, n: usize) {
        if self.pic.is_some() {
            return;
        }
        let k = self.front.skip(n) as u64;
        let now = self.now() + k;
        self.tape.data.clear();
        self.tape.t0 = now;
        let bl = self.bl as u64;
        self.bins.clear();
        self.bins0 = now / bl;
        self.bin_fill = (now % bl) as usize;
        (self.bin_sum, self.bin_cnt) = (0.0, 0);
        self.pulses.clear();
        self.run = None;
        self.last_code = 0;
    }

    /// A picture is being received.
    pub fn receiving(&self) -> bool {
        self.pic.is_some()
    }

    pub fn live(&self) -> Option<Live<'_>> {
        let p = self.pic.as_ref()?;
        Some(Live {
            mode: p.mode,
            start: p.start,
            rgb: &p.rgb,
            rows: p.rows,
            lines: p.lines(),
            tuning_hz: p.off,
            clock_ppm: p.ppm(),
            weak: p.weak(),
            start_s: p.start_s,
        })
    }

    /// Heap now, bytes.
    pub fn heap_bytes(&self) -> usize {
        self.front.heap_bytes() + self.buf.capacity() * 8 + self.tape.data.capacity() + self.bins.capacity() * 4 + self.pulses.capacity() * 24 + self.pic.as_ref().map_or(0, |p| p.heap_bytes())
    }

    /// Largest heap seen, bytes.
    pub fn peak_heap_bytes(&self) -> usize {
        self.peak_heap.max(self.heap_bytes())
    }

    fn now(&self) -> u64 {
        self.tape.end()
    }

    fn push(&mut self, f: f32, p: f32) {
        let valid = p > 0.0 && p >= FLOOR * self.p_slow && f.is_finite();
        self.p_slow += (p - self.p_slow) * self.p_alpha;
        let click = valid && p < CLICK_DIP * self.p_fast && self.last_code > 0;
        self.p_fast += (p - self.p_fast) * self.pf_alpha;
        let code = if !valid {
            0
        } else if click {
            self.last_code
        } else {
            quant(f)
        };
        self.last_code = code;
        self.tape.data.push_back(code);
        // About 1 ms means.
        self.bin_fill += 1;
        if valid {
            self.bin_sum += f.clamp(500.0, 3000.0) as f64;
            self.bin_cnt += 1;
        }
        if self.bin_fill == self.bl {
            let v = if 2 * self.bin_cnt >= self.bl { (self.bin_sum / self.bin_cnt as f64) as f32 } else { f32::NAN };
            self.bins.push_back(v);
            if self.bins.len() > 1200 {
                self.bins.pop_front();
                self.bins0 += 1;
            }
            (self.bin_fill, self.bin_sum, self.bin_cnt) = (0, 0.0, 0);
            self.on_bin();
        }
        // Units due.
        while let Some(p) = self.pic.as_ref() {
            if p.next >= p.cap || (self.now() as f64) < p.due(p.next) {
                break;
            }
            self.step();
        }
        // The tape while waiting: the last HISTORY_S.
        let keep = match &self.pic {
            Some(p) => p.keep_from,
            None => self.now().saturating_sub((HISTORY_S * self.rate) as u64),
        };
        if keep > self.tape.t0 + (self.rate as u64) {
            let n = (keep - self.tape.t0) as usize;
            self.tape.data.drain(..n.min(self.tape.data.len()));
            self.tape.t0 = keep;
        }
    }

    // ---------------------------------------------------------------
    // Bins: header and idle sync pulses.

    fn bin(&self, i: i64) -> f32 {
        if i < self.bins0 as i64 {
            return f32::NAN;
        }
        self.bins.get((i - self.bins0 as i64) as usize).copied().unwrap_or(f32::NAN)
    }

    /// Bins per ms.
    fn bpm(&self) -> f64 {
        self.rate / 1000.0 / self.bl as f64
    }

    /// Valid bins between `a_ms` and `b_ms` from bin position `e`.
    fn window(&self, e: f64, a_ms: f64, b_ms: f64) -> impl Iterator<Item = f32> + '_ {
        let bpm = self.bpm();
        let (i0, i1) = ((e + a_ms * bpm).ceil() as i64, (e + b_ms * bpm).floor() as i64);
        (i0..i1).map(move |i| self.bin(i)).filter(|v| !v.is_nan())
    }

    fn win_mean(&self, e: f64, a_ms: f64, b_ms: f64) -> Option<f64> {
        let total = ((b_ms - a_ms) * self.bpm()).floor().max(1.0);
        let (mut s, mut n) = (0.0, 0.0);
        for v in self.window(e, a_ms, b_ms) {
            s += v as f64;
            n += 1.0;
        }
        (n >= 0.6 * total).then(|| s / n)
    }

    fn win_share(&self, e: f64, a_ms: f64, b_ms: f64, centre: f64, tol: f64) -> f64 {
        let total = ((b_ms - a_ms) * self.bpm()).floor().max(1.0);
        self.window(e, a_ms, b_ms).filter(|&v| (v as f64 - centre).abs() <= tol).count() as f64 / total
    }

    fn on_bin(&mut self) {
        let b = self.bins0 + self.bins.len() as u64 - 1;
        if let Some((vis, mode, off, edge)) = self.check_header(b) {
            if let Some(p) = self.pic.take() {
                self.finish(p);
            }
            self.start_header(vis, mode, off, edge);
            return;
        }
        if self.pic.is_none() {
            self.track_pulse(b);
        }
    }

    /// Whether the stop bit of a valid header ended with bin `b`: (code,
    /// mode, tuning error, the falling edge at the start bit in tape
    /// samples).
    fn check_header(&self, b: u64) -> Option<(u8, &'static Mode, f64, f64)> {
        use modes::*;
        let bpm = self.bpm();
        let bit = VIS_BIT_MS;
        // Bin position of the start bit's edge.
        let e = (b + 1) as f64 - 10.0 * bit * bpm;
        let stop = self.win_mean(e, 9.0 * bit + 3.0, 10.0 * bit - 3.0)?;
        if !(1000.0..=1400.0).contains(&stop) {
            return None;
        }
        let start = self.win_mean(e, 3.0, bit - 3.0)?;
        if (start - stop).abs() > 2.0 * BIT_TOL_HZ {
            return None;
        }
        // Second leader: its median, and the bins near it.
        let mut lead: Vec<f32> = self.window(e, -LEADER_MS + 10.0, -5.0).collect();
        if (lead.len() as f64) < 0.8 * (LEADER_MS - 15.0) * bpm {
            return None;
        }
        lead.sort_by(f32::total_cmp);
        let l = lead[lead.len() / 2] as f64;
        if (l - LEADER_HZ).abs() > LEADER_TOL_HZ {
            return None;
        }
        let off = l - LEADER_HZ;
        if (start - off - SYNC_HZ).abs() > BIT_TOL_HZ || (stop - off - SYNC_HZ).abs() > BIT_TOL_HZ {
            return None;
        }
        if self.win_share(e, -LEADER_MS + 10.0, -5.0, l, LEADER_SPREAD_HZ) < LEADER_SHARE {
            return None;
        }
        // The break and (most of) the first leader.
        let brk = -LEADER_MS - BREAK_MS;
        if self.win_share(e, brk - 3.0, brk + BREAK_MS + 3.0, SYNC_HZ + off, 100.0) * (BREAK_MS + 6.0) < 0.5 * BREAK_MS {
            return None;
        }
        if self.win_share(e, brk - 180.0, brk - 10.0, l, LEADER_SPREAD_HZ) < LEADER_SHARE {
            return None;
        }
        // Seven bits and the parity.
        let mut code = 0u8;
        let mut ones = 0;
        for i in 0..8 {
            let m = self.win_mean(e, (i + 1) as f64 * bit + 4.0, (i + 2) as f64 * bit - 4.0)? - off;
            let one = if (m - VIS_ONE_HZ).abs() <= BIT_TOL_HZ {
                true
            } else if (m - VIS_ZERO_HZ).abs() <= BIT_TOL_HZ {
                false
            } else {
                return None;
            };
            if one {
                ones += 1;
                if i < 7 {
                    code |= 1 << i;
                }
            }
        }
        if ones % 2 != 0 {
            return None;
        }
        let mode = Mode::by_vis(code)?;
        // The same header seen again by the next bins.
        let e_s = e * self.bl as f64;
        if self.pic.as_ref().and_then(|p| p.edge).is_some_and(|x| (x - e_s).abs() < 100.0 * self.rate / 1000.0) {
            return None;
        }
        Some((code, mode, off, self.refine_edge(e_s, off)))
    }

    /// The start bit's falling edge near `e` (tape samples): where the
    /// frequency (3-sample mean) crosses midway between leader and sync.
    fn refine_edge(&self, e: f64, off: f64) -> f64 {
        let thr = (modes::LEADER_HZ + modes::SYNC_HZ) / 2.0 + off;
        let w = (12.0 * self.rate / 1000.0) as i64;
        let sm = |i: i64| -> Option<f64> {
            let (mut s, mut n) = (0.0, 0.0);
            for j in i - 1..=i + 1 {
                if let Some(f) = self.tape.get(j) {
                    s += f as f64;
                    n += 1.0;
                }
            }
            (n > 0.0).then(|| s / n)
        };
        let c = e.round() as i64;
        let mut best: Option<f64> = None;
        for i in c - w..c + w {
            if let (Some(a), Some(b)) = (sm(i), sm(i + 1)) {
                if a >= thr && b < thr {
                    let t = i as f64 + (a - thr) / (a - b);
                    if best.is_none_or(|x| (t - e).abs() < (x - e).abs()) {
                        best = Some(t);
                    }
                }
            }
        }
        best.unwrap_or(e)
    }

    fn start_header(&mut self, vis: u8, mode: &'static Mode, off: f64, edge: f64) {
        let mut p = Pic::new(mode, Start::Header, self.rate);
        p.vis = Some(vis);
        p.edge = Some(edge);
        p.off = off;
        p.off_fixed = true;
        let start = edge + 10.0 * modes::VIS_BIT_MS * p.spm + mode.pre_ms() * p.spm;
        p.a = start + p.sync_off;
        p.anchor = Some(p.a);
        if mode.family == modes::Family::Scottie {
            p.pre_unsure = Some(mode.pre_ms() * p.spm);
        }
        p.drawn = (p.a, p.b, p.off);
        p.start_s = (edge - (2.0 * modes::LEADER_MS + modes::BREAK_MS) * p.spm) / self.rate;
        p.keep_from = (edge - 50.0 * p.spm).max(0.0) as u64;
        self.events.push(Event::Started { mode, start: Start::Header });
        self.pic = Some(p);
        self.pulses.clear();
        self.run = None;
    }

    fn track_pulse(&mut self, b: u64) {
        let v = self.bin(b as i64);
        let sync = !v.is_nan() && (PULSE_LO_HZ..=PULSE_HI_HZ).contains(&v);
        if sync {
            let r = self.run.get_or_insert((b, 0, 0.0));
            r.1 += 1;
            r.2 += v as f64;
            return;
        }
        let Some((b0, n, sum)) = self.run.take() else { return };
        let ms = n as f64 / self.bpm();
        let class = if (2.8..6.8).contains(&ms) {
            0
        } else if (6.8..=13.5).contains(&ms) {
            1
        } else if (14.0..=27.0).contains(&ms) {
            2
        } else {
            return;
        };
        let t = (b0 as f64 + n as f64 / 2.0) * self.bl as f64;
        self.pulses.push_back(Pulse { t, class, hz: (sum / n as f64) as f32 });
        let old = t - HISTORY_S * self.rate;
        while self.pulses.front().is_some_and(|p| p.t < old) {
            self.pulses.pop_front();
        }
        self.try_rhythm();
    }

    /// Sync length class of a mode (see `track_pulse`).
    fn class_of(m: &Mode) -> u8 {
        let l = m.sync().1;
        if l < 6.8 {
            0
        } else if l <= 13.5 {
            1
        } else {
            2
        }
    }

    /// The newest pulse ends a run of pulses at one mode's period.
    fn try_rhythm(&mut self) {
        let Some(&q) = self.pulses.back() else { return };
        let mut modes: Vec<&'static Mode> = MODES.iter().filter(|m| Self::class_of(m) == q.class).collect();
        modes.sort_by(|a, b| a.unit_ms().total_cmp(&b.unit_ms()));
        let spm = self.rate / 1000.0;
        for m in modes {
            let p = m.unit_ms() * spm;
            let near = |t: f64, tol: f64| -> Option<Pulse> {
                self.pulses.iter().filter(|x| x.class == q.class && (x.t - t).abs() <= tol).min_by(|a, b| (a.t - t).abs().total_cmp(&(b.t - t).abs())).copied()
            };
            let mut hits = vec![(0.0f64, q)];
            let mut miss = 0;
            for j in 1..=RHYTHM_LOOK {
                let tol = 2.0 * spm + 0.003 * j as f64 * p;
                match near(q.t - j as f64 * p, tol) {
                    Some(x) => hits.push((-(j as f64), x)),
                    None => miss += 1,
                }
            }
            if hits.len() - 1 < RHYTHM_HITS || miss > RHYTHM_MISS {
                continue;
            }
            // Straight line through the pulse centres.
            let line = |hits: &[(f64, Pulse)]| {
                let n = hits.len() as f64;
                let mk = hits.iter().map(|h| h.0).sum::<f64>() / n;
                let mt = hits.iter().map(|h| h.1.t).sum::<f64>() / n;
                let sxy: f64 = hits.iter().map(|h| (h.0 - mk) * (h.1.t - mt)).sum();
                let sxx: f64 = hits.iter().map(|h| (h.0 - mk) * (h.0 - mk)).sum();
                let b = sxy / sxx;
                (mt - b * mk, b)
            };
            let (a, b) = line(&hits);
            if (b / p - 1.0).abs() > MAX_PPM * 1e-6 || hits.iter().any(|h| (h.1.t - a - b * h.0).abs() > 2.0 * spm) {
                continue;
            }
            // Earlier pulses of the same run, still on the tape.
            let mut j = RHYTHM_LOOK + 1;
            loop {
                let t = a - b * j as f64;
                if t < self.tape.t0 as f64 + p {
                    break;
                }
                match near(t, 2.0 * spm) {
                    Some(x) => hits.push((-(j as f64), x)),
                    None => break,
                }
                j += 1;
            }
            let (a, b) = line(&hits);
            let n = hits.len() as f64;
            let k0 = hits.iter().map(|h| h.0).fold(0.0, f64::min);
            let off = hits.iter().map(|h| h.1.hz as f64).sum::<f64>() / n - modes::SYNC_HZ;
            if off.abs() > 150.0 {
                continue;
            }
            let mut pic = Pic::new(m, Start::Rhythm, self.rate);
            pic.b = b;
            // Unit 0 = the earliest pulse; centre -> start.
            pic.a = a + b * k0 - pic.sync_len * b / pic.b_nom / 2.0;
            pic.off = off;
            pic.drawn = (pic.a, pic.b, pic.off);
            let units = (-k0) as usize + 1;
            // The line content must look like a picture.
            let content: f64 = (0..units).map(|k| pic.values(&self.tape, k).content).sum::<f64>() / units as f64;
            if content < 0.7 {
                continue;
            }
            pic.start_s = pic.unit_start(0.0) / self.rate;
            pic.keep_from = (pic.unit_start(0.0) - 50.0 * spm).max(0.0) as u64;
            self.events.push(Event::Started { mode: m, start: Start::Rhythm });
            self.pic = Some(pic);
            self.pulses.clear();
            self.run = None;
            return;
        }
    }

    // ---------------------------------------------------------------
    // The picture.

    /// Processes the next unit of the picture.
    fn step(&mut self) {
        let Some(mut p) = self.pic.take() else { return };
        let k = p.next;
        let pred = p.a + p.b * k as f64;
        let w = SEARCH_MS * p.spm;
        // Scottie after a header: the first sync is looked for both where the
        // lead-in puts it and where it is without the lead-in; the anchor
        // follows the one found.
        if let Some(pre) = p.pre_unsure {
            let mid = pred - pre / 2.0;
            if let Some(m) = measure_sync(&self.tape, mid, p.sync_len * p.sigma(), pre / 2.0 + w, p.off) {
                p.pre_unsure = None;
                if (m.t - (pred - pre)).abs() < (m.t - pred).abs() {
                    p.a -= pre;
                    p.anchor = p.anchor.map(|x| x - pre);
                }
            } else if k >= 3 {
                p.pre_unsure = None;
            }
        }
        let pred = p.a + p.b * k as f64;
        if let Some(m) = measure_sync(&self.tape, pred, p.sync_len * p.sigma(), w, p.off) {
            p.found[k] = true;
            p.pts.push((k as f64, m.t));
            p.sd_acc.0 += m.sd;
            p.sd_acc.1 += 1.0;
            if !p.off_fixed {
                p.off_acc.0 += m.hz - modes::SYNC_HZ;
                p.off_acc.1 += 1.0;
            }
            p.fit();
            if !p.off_fixed && p.off_acc.1 >= 1.0 {
                p.off = p.off_acc.0 / p.off_acc.1;
            }
        }
        // Signal: a sync, or picture content.
        let v = p.values(&self.tape, k);
        p.sig[k] = p.found[k] || v.content >= CONTENT_MIN;
        // Robot 36: the separator's vote on the line parity.
        if let (Some(s), Some(r)) = (v.sep_hz, p.r36.as_mut()) {
            let even = s < (modes::R36_SEP_EVEN_HZ + modes::R36_SEP_ODD_HZ) / 2.0;
            r.vote += if even == (k % 2 == 0) { 1 } else { -1 };
        }
        if p.sig[k] {
            p.last_sig = Some(k);
        }
        // Lines already drawn moved by the new timing: drawn again.
        let shortest = p.mode.unit.iter().filter(|q| !matches!(q.0, Part::Sync | Part::Gap(_) | Part::Sep)).map(|q| q.1).fold(f64::INFINITY, f64::min);
        let pixel = shortest * p.spm / p.mode.width as f64 * if p.mode.family == Family::Robot36 { 2.0 } else { 1.0 };
        let (da, db, doff) = p.drawn;
        let moved = |kk: f64| ((p.a + p.b * kk) - (da + db * kk)).abs();
        let parity_before = p.r36.as_ref().map(|r| r.vote < 0);
        if k > 0 && (moved(0.0).max(moved(k as f64 - 1.0)) > 0.3 * pixel || (p.off - doff).abs() > 3.0) {
            p.redraw(&self.tape);
            self.events.push(Event::Lines { first: 0, last: (p.next * p.mode.lines_per_unit()).max(1) - 1 });
        }
        p.next = k + 1;
        let (r0, r1) = p.draw(&self.tape, k);
        if p.start == Start::Rhythm && parity_before.is_some() && parity_before != p.r36.as_ref().map(|r| r.vote < 0) {
            p.redraw(&self.tape);
            self.events.push(Event::Lines { first: 0, last: r1 });
        } else {
            self.events.push(Event::Lines { first: r0, last: r1 });
        }
        p.rows = p.rows.max(r1 + 1);
        // The end.
        let lost = (LOST_S * self.rate) as usize;
        let ended = match p.last_sig {
            _ if p.next >= p.cap => true,
            Some(l) => (k - l) as f64 * p.b >= lost as f64,
            None => k as f64 * p.b >= lost as f64,
        };
        if ended {
            self.finish(p);
        } else {
            self.pic = Some(p);
        }
        self.peak_heap = self.peak_heap.max(self.heap_bytes());
    }

    /// The picture ends: drawn again with the final timing, placed, given out.
    fn finish(&mut self, mut p: Pic) {
        self.peak_heap = self.peak_heap.max(self.heap_bytes() + p.heap_bytes());
        self.pulses.clear();
        self.run = None;
        let Some(last) = p.last_sig else { return };
        let first = p.sig.iter().position(|&s| s).unwrap_or(0);
        // Units after the last with signal: not part of the picture.
        for k in last + 1..p.next {
            p.sig[k] = false;
        }
        p.next = p.next.min(last + 1);
        p.fit();
        p.redraw(&self.tape);
        let lpu = p.mode.lines_per_unit();
        let (w, h) = (p.mode.width, p.mode.height);
        let row = w * 3;
        let (first_line, last_line) = match p.start {
            Start::Header => {
                p.rgb[(last + 1) * lpu * row..].fill(0);
                (1, (last + 1) * lpu)
            }
            Start::Rhythm => {
                let mut from = first;
                let mut count = last + 1 - from;
                if count > p.cap {
                    from = last + 1 - p.cap;
                    count = p.cap;
                }
                // Robot 36: the first line's parity as the separators say.
                if p.mode.family == Family::Robot36 && count > 1 {
                    let want = usize::from(p.r36.as_ref().is_some_and(|r| r.vote < 0));
                    if (p.cap - count) % 2 != (want + from) % 2 {
                        from += 1;
                        count -= 1;
                    }
                }
                let dest = (p.cap - count) * lpu;
                p.rgb.copy_within(from * lpu * row..(from + count) * lpu * row, dest * row);
                p.rgb[..dest * row].fill(0);
                (dest + 1, h)
            }
        };
        let end_s = (p.unit_start(last as f64) + p.b) / self.rate;
        let info = PictureInfo {
            mode: p.mode,
            start: p.start,
            vis: p.vis,
            first_line,
            last_line,
            complete: first_line == 1 && last_line == h,
            tuning_hz: p.off,
            clock_ppm: p.ppm(),
            weak: p.weak(),
            start_s: if p.start == Start::Rhythm { p.unit_start(first as f64) / self.rate } else { p.start_s },
            end_s,
        };
        self.events.push(Event::Ended(Box::new(Picture { info, rgb: std::mem::take(&mut p.rgb) })));
    }
}

#[cfg(test)]
mod tests;
