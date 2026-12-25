//! In-band tone detectors on the voice branch (12.5 kHz): sequential
//! selective calling (5-tone: EEA, CCIR-1, ZVEI-1/2), DTMF and the 1750 Hz
//! tone burst.
//!
//! The branch is cut into frames of 256 samples (20.5 ms, Hann) every
//! [`HOP`] samples (5.1 ms); each frame gives the two strongest peaks of
//! 250-3500 Hz with their share of the band energy (`analysis::ToneFrames`).
//!
//! Single tones: a frame is tonal when one peak holds >= [`SINGLE_SHARE`] of
//! the band energy and has >= [`SINGLE_MIN_AMP`] Hz of deviation. Tonal
//! frames whose frequency stays within [`RUN_JOIN_HZ`] form a run; a run
//! interrupted for at most [`RUN_GAP_FRAMES`] frames and resuming at the
//! same frequency is the same tone (dropouts of 15-20 ms were measured
//! inside real CCIR tones). The frequency of a run is the mean of its frames.
//!
//! Selcall: runs within [`SELCALL_TOL`] of a table tone, starting at most
//! [`CHAIN_GAP_S`] after the previous one ends, form a chain. The tone
//! period is the median spacing of the tone starts; it names the timing
//! family (EEA 32-52 ms, ZVEI 55-86 ms, CCIR-1 88-115 ms), and the standard
//! of the family whose table fits all tones best is chosen (ZVEI-1 and
//! ZVEI-2 share the digits: the one that reads the call with fewer letters
//! after resolving the repeat tone wins). A trailing tone longer than 1.8
//! periods (the long tone sent after some calls) is not part of the call.
//! A call has 4 to 8 tones, every start spacing within 0.6-1.5 periods and
//! at least [`MIN_DISTINCT_TONES`] different tones (two-tone AFSK data was
//! read as "3331", "8898" and "AA33A3" on real data channels; the real
//! calls of the recordings use 4 or 5 different tones). The chain admits
//! gaps up to [`CHAIN_GAP_S`] (47 ms measured after a shortened first CCIR
//! tone).
//!
//! DTMF (proven on synthetic signals only): a frame holds one row and one
//! column tone within [`DTMF_TOL`] (CCITT: accept 1.5 %, reject 3.5 %),
//! together >= [`DTMF_SHARE`] of the band energy; twist measured after a
//! 750 us de-emphasis (the transmitter's pre-emphasis is undone): normal
//! twist (row stronger) <= 8 dB, reverse <= 4 dB. A digit needs
//! [`DTMF_MIN_FRAMES`] frames whose window lies (almost) all inside the
//! tone (CCITT: a 23 ms tone is never accepted, a 40 ms one always); gaps
//! up to 2 frames do not split a digit (a 10 ms break must not). Digits less than
//! [`DTMF_STRING_GAP_S`] apart form one string.
//!
//! 1750 Hz (proven on synthetic signals only): a run within 1750 +-15 Hz of
//! at least 250 ms, with no other run of a table tone ending or starting
//! within 100 ms of it.

use super::analysis::{ToneFrame, ToneFrames};
use super::tables::{SelcallStandard, DTMF_COLS, DTMF_KEYS, DTMF_ROWS, SELCALL_REPEAT, SELCALL_SYMBOLS, SELCALL_TOL, TONE_BURST_HZ};

pub const HOP: usize = 64;
pub const FRAME: usize = 256;
pub const SINGLE_SHARE: f32 = 0.6;
pub const SINGLE_MIN_AMP: f32 = 300.0;
pub const RUN_JOIN_HZ: f32 = 15.0;
pub const RUN_GAP_FRAMES: usize = 4;
pub const CHAIN_GAP_S: f64 = 0.06;
pub const DTMF_TOL: f32 = 0.025;
pub const MIN_DISTINCT_TONES: usize = 3;
pub const DTMF_SHARE: f32 = 0.7;
pub const DTMF_MIN_AMP: f32 = 100.0;
pub const DTMF_MIN_FRAMES: usize = 4;
pub const DTMF_STRING_GAP_S: f64 = 1.5;
pub const BURST_TOL_HZ: f32 = 15.0;
pub const BURST_MIN_S: f64 = 0.25;
pub const BURST_ISOLATION_S: f64 = 0.1;
const DEEMPH_CORNER_HZ: f32 = 212.2;

/// A detected selective call.
#[derive(Clone, Debug, PartialEq)]
pub struct SelcallEvent {
    pub standard: SelcallStandard,
    /// Digits after resolving the repeat tone.
    pub digits: String,
    /// Raw symbols as received (E = repeat tone).
    pub raw: String,
    pub tones_hz: Vec<f32>,
    pub period_ms: f32,
    pub start_s: f64,
    pub end_s: f64,
    /// Mean tone deviation, Hz.
    pub amp_hz: f32,
}

#[derive(Clone, Debug, PartialEq)]
pub struct DtmfEvent {
    pub digits: String,
    pub start_s: f64,
    pub end_s: f64,
}

#[derive(Clone, Debug, PartialEq)]
pub struct BurstEvent {
    pub measured_hz: f32,
    pub start_s: f64,
    pub end_s: f64,
    pub amp_hz: f32,
}

#[derive(Clone, Debug, PartialEq)]
pub enum VoiceEvent {
    Selcall(SelcallEvent),
    Dtmf(DtmfEvent),
    Burst(BurstEvent),
}

/// A finished single-tone run.
#[derive(Clone, Copy, Debug)]
struct Run {
    hz: f32,
    amp: f32,
    start_s: f64,
    end_s: f64,
}

struct OpenRun {
    sum_hz: f64,
    sum_amp: f64,
    n: usize,
    first: u64,
    last: u64,
}

struct OpenDigit {
    key: char,
    /// Weaker-tone amplitude of each frame.
    amps: Vec<f32>,
    first: u64,
    last: u64,
}

pub struct VoiceDetector {
    rate: f64,
    frames: ToneFrames,
    fbuf: Vec<ToneFrame>,
    nframe: u64,
    run: Option<OpenRun>,
    /// Finished runs not yet consumed (chain under construction).
    chain: Vec<Run>,
    /// Recent runs, for the 1750 Hz isolation test.
    recent: Vec<Run>,
    /// Burst candidates waiting for the isolation window after them.
    burst_wait: Vec<Run>,
    digit: Option<OpenDigit>,
    dtmf: Option<DtmfEvent>,
}

impl VoiceDetector {
    pub fn new(rate: f64) -> Self {
        VoiceDetector {
            rate,
            frames: ToneFrames::new(rate, HOP as f64 / rate),
            fbuf: Vec::new(),
            nframe: 0,
            run: None,
            chain: Vec::new(),
            recent: Vec::new(),
            burst_wait: Vec::new(),
            digit: None,
            dtmf: None,
        }
    }

    /// Centre time of frame `k`, s.
    fn t(&self, k: u64) -> f64 {
        (k as f64 * HOP as f64 + FRAME as f64 / 2.0) / self.rate
    }

    fn now(&self) -> f64 {
        self.t(self.nframe)
    }

    pub fn process(&mut self, x: &[f32], out: &mut Vec<VoiceEvent>) {
        self.fbuf.clear();
        self.frames.push(x, &mut self.fbuf);
        let frames = std::mem::take(&mut self.fbuf);
        for f in &frames {
            self.frame(f, out);
            self.nframe += 1;
        }
        self.fbuf = frames;
    }

    pub fn finish(&mut self, out: &mut Vec<VoiceEvent>) {
        self.close_run(out);
        self.close_digit();
        self.flush_chain(out);
        if let Some(d) = self.dtmf.take() {
            out.push(VoiceEvent::Dtmf(d));
        }
        self.check_bursts(out, true);
    }

    fn frame(&mut self, f: &ToneFrame, out: &mut Vec<VoiceEvent>) {
        let k = self.nframe;
        // Single tone.
        let single = f.s1 >= SINGLE_SHARE && f.a1 >= SINGLE_MIN_AMP;
        let mut extended = false;
        if let Some(r) = self.run.as_mut() {
            let hz = (r.sum_hz / r.n as f64) as f32;
            if single && (f.f1 - hz).abs() <= RUN_JOIN_HZ {
                r.sum_hz += f.f1 as f64;
                r.sum_amp += f.a1 as f64;
                r.n += 1;
                r.last = k;
                extended = true;
            } else if single || k - r.last > RUN_GAP_FRAMES as u64 {
                self.close_run(out);
            }
        }
        if single && !extended && self.run.is_none() {
            self.run = Some(OpenRun { sum_hz: f.f1 as f64, sum_amp: f.a1 as f64, n: 1, first: k, last: k });
        }
        // DTMF.
        let key = dtmf_key(f);
        match (&mut self.digit, key) {
            (Some(d), Some(c)) if d.key == c => {
                d.amps.push(f.a1.min(f.a2));
                d.last = k;
            }
            (Some(d), _) if key.is_some() || k - d.last > 2 => {
                self.close_digit();
                if let Some(c) = key {
                    self.digit = Some(OpenDigit { key: c, amps: vec![f.a1.min(f.a2)], first: k, last: k });
                }
            }
            (None, Some(c)) => self.digit = Some(OpenDigit { key: c, amps: vec![f.a1.min(f.a2)], first: k, last: k }),
            _ => {}
        }
        let now = self.now();
        if let Some(d) = &self.dtmf {
            if now - d.end_s > DTMF_STRING_GAP_S && self.digit.is_none() {
                out.push(VoiceEvent::Dtmf(self.dtmf.take().expect("checked")));
            }
        }
        // Chains end when nothing can be appended any more.
        if let Some(last) = self.chain.last() {
            if self.run.is_none() && now - last.end_s > CHAIN_GAP_S + 0.05 {
                self.flush_chain(out);
            }
        }
        self.check_bursts(out, false);
    }

    fn close_run(&mut self, out: &mut Vec<VoiceEvent>) {
        let Some(r) = self.run.take() else {
            return;
        };
        let hop_s = HOP as f64 / self.rate;
        let run = Run {
            hz: (r.sum_hz / r.n as f64) as f32,
            amp: (r.sum_amp / r.n as f64) as f32,
            // A frame is tonal while most of its window is inside the tone:
            // the tone spans about the frame centres plus one hop.
            start_s: self.t(r.first) - hop_s / 2.0,
            end_s: self.t(r.last) + hop_s / 2.0,
        };
        if r.n < 2 {
            return;
        }
        self.recent.push(run);
        let now = self.now();
        self.recent.retain(|q| now - q.end_s < 2.0);
        if (run.hz - TONE_BURST_HZ).abs() <= BURST_TOL_HZ && run.end_s - run.start_s >= BURST_MIN_S {
            self.burst_wait.push(run);
        }
        if !super::tables::is_selcall_tone(run.hz) {
            self.flush_chain(out);
            return;
        }
        if let Some(last) = self.chain.last() {
            if run.start_s - last.end_s > CHAIN_GAP_S {
                self.flush_chain(out);
            }
        }
        self.chain.push(run);
    }

    fn close_digit(&mut self) {
        let Some(d) = self.digit.take() else {
            return;
        };
        // Frames whose window is nearly all inside the tone (amplitude
        // within 85 % of the strongest): a 23 ms tone gives at most 3, a
        // 40 ms tone at least 6.
        let top = d.amps.iter().fold(0.0f32, |m, &a| m.max(a));
        if d.amps.iter().filter(|&&a| a >= 0.85 * top).count() < DTMF_MIN_FRAMES {
            return;
        }
        let hop_s = HOP as f64 / self.rate;
        let (s, e) = (self.t(d.first) - hop_s / 2.0, self.t(d.last) + hop_s / 2.0);
        match self.dtmf.as_mut() {
            Some(ev) if s - ev.end_s <= DTMF_STRING_GAP_S => {
                ev.digits.push(d.key);
                ev.end_s = e;
            }
            _ => {
                self.dtmf = Some(DtmfEvent { digits: d.key.to_string(), start_s: s, end_s: e });
            }
        }
    }

    fn check_bursts(&mut self, out: &mut Vec<VoiceEvent>, end: bool) {
        let now = self.now();
        let mut i = 0;
        while i < self.burst_wait.len() {
            let b = self.burst_wait[i];
            if !end && now - b.end_s < BURST_ISOLATION_S + 0.06 {
                i += 1;
                continue;
            }
            self.burst_wait.remove(i);
            let open_near = self.run.as_ref().is_some_and(|r| {
                let hz = (r.sum_hz / r.n as f64) as f32;
                super::tables::is_selcall_tone(hz) && self.t(r.first) < b.end_s + BURST_ISOLATION_S
            });
            let near = open_near
                || self.recent.iter().any(|q| {
                    q.start_s != b.start_s && super::tables::is_selcall_tone(q.hz) && q.end_s > b.start_s - BURST_ISOLATION_S && q.start_s < b.end_s + BURST_ISOLATION_S
                });
            if !near {
                out.push(VoiceEvent::Burst(BurstEvent { measured_hz: b.hz, start_s: b.start_s, end_s: b.end_s, amp_hz: b.amp }));
            }
        }
    }

    fn flush_chain(&mut self, out: &mut Vec<VoiceEvent>) {
        let chain = std::mem::take(&mut self.chain);
        if let Some(ev) = judge_chain(&chain) {
            out.push(VoiceEvent::Selcall(ev));
        }
    }
}

fn median(v: &mut [f64]) -> f64 {
    v.sort_by(|a, b| a.total_cmp(b));
    let n = v.len();
    if n % 2 == 1 {
        v[n / 2]
    } else {
        0.5 * (v[n / 2 - 1] + v[n / 2])
    }
}

fn judge_chain(chain: &[Run]) -> Option<SelcallEvent> {
    if chain.len() < 4 {
        return None;
    }
    let mut tones: Vec<Run> = chain.to_vec();
    let mut diffs: Vec<f64> = tones.windows(2).map(|w| w[1].start_s - w[0].start_s).collect();
    let mut period = median(&mut diffs.clone());
    // Drop a trailing long tone.
    while let Some(l) = tones.last() {
        if l.end_s - l.start_s > 1.8 * period {
            tones.pop();
            diffs.pop();
            if tones.len() < 2 {
                return None;
            }
            period = median(&mut diffs.clone());
        } else {
            break;
        }
    }
    if !(4..=8).contains(&tones.len()) {
        return None;
    }
    if diffs.iter().any(|&d| d < 0.6 * period || d > 1.5 * period) {
        return None;
    }
    // At least 3 different tones: two-tone AFSK data (Bell 103 marks and
    // spaces, 1070/1270 and 2025/2225 Hz) reads as ZVEI/EEA symbols.
    let mut distinct: Vec<f32> = Vec::new();
    for t in &tones {
        if !distinct.iter().any(|&f| (f - t.hz).abs() <= SELCALL_TOL * f) {
            distinct.push(t.hz);
        }
    }
    if distinct.len() < MIN_DISTINCT_TONES {
        return None;
    }
    let pms = (period * 1000.0) as f32;
    let mut best: Option<(f32, usize, SelcallStandard, Vec<usize>)> = None;
    for s in SelcallStandard::ALL {
        let (lo, hi) = s.period_range_ms();
        if pms < lo || pms > hi {
            continue;
        }
        let mut err = 0.0;
        let mut syms = Vec::new();
        let mut ok = true;
        for t in &tones {
            let (i, e) = s.tones().iter().enumerate().map(|(i, &f)| (i, (t.hz - f).abs() / f)).fold((0, f32::MAX), |a, b| if b.1 < a.1 { b } else { a });
            if e > SELCALL_TOL {
                ok = false;
                break;
            }
            err += e;
            syms.push(i);
        }
        if !ok || syms[0] == SELCALL_REPEAT {
            continue;
        }
        // Repeat tone never follows itself.
        if syms.windows(2).any(|w| w[0] == SELCALL_REPEAT && w[1] == SELCALL_REPEAT) {
            continue;
        }
        let letters = syms.iter().filter(|&&i| i >= 10 && i != SELCALL_REPEAT).count();
        let score = err / tones.len() as f32;
        let better = match &best {
            None => true,
            Some((be, bl, _, _)) => letters < *bl || (letters == *bl && score < *be),
        };
        if better {
            best = Some((score, letters, s, syms));
        }
    }
    let (_, _, standard, syms) = best?;
    let raw: String = syms.iter().map(|&i| SELCALL_SYMBOLS[i]).collect();
    let mut digits = String::new();
    let mut prev = ' ';
    for &i in &syms {
        let c = if i == SELCALL_REPEAT { prev } else { SELCALL_SYMBOLS[i] };
        digits.push(c);
        prev = c;
    }
    Some(SelcallEvent {
        standard,
        digits,
        raw,
        tones_hz: tones.iter().map(|t| t.hz).collect(),
        period_ms: pms,
        start_s: tones[0].start_s,
        end_s: tones[tones.len() - 1].end_s,
        amp_hz: tones.iter().map(|t| t.amp).sum::<f32>() / tones.len() as f32,
    })
}

fn deemph(f: f32) -> f32 {
    1.0 / (1.0 + (f / DEEMPH_CORNER_HZ).powi(2)).sqrt()
}

fn dtmf_key(f: &ToneFrame) -> Option<char> {
    if f.s1 + f.s2 < DTMF_SHARE || f.a1.min(f.a2) < DTMF_MIN_AMP {
        return None;
    }
    let near = |hz: f32, set: &[f32; 4]| set.iter().position(|&t| (hz - t).abs() <= DTMF_TOL * t);
    let (lo, hi, alo, ahi) = if f.f1 < f.f2 { (f.f1, f.f2, f.a1, f.a2) } else { (f.f2, f.f1, f.a2, f.a1) };
    let r = near(lo, &DTMF_ROWS)?;
    let c = near(hi, &DTMF_COLS)?;
    let twist = 20.0 * ((alo * deemph(lo)) / (ahi * deemph(hi))).log10();
    if !(-4.0..=8.0).contains(&twist) {
        return None;
    }
    Some(DTMF_KEYS[r][c])
}
