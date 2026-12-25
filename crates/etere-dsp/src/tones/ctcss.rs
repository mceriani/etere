//! CTCSS detector on the sub-audible branch (~1 kHz).
//!
//! A bank of complex demodulators, one per table tone, integrates 50 ms
//! blocks. Every block the last 6 blocks (300 ms) are evaluated: the tone
//! bank with the most power gives the frequency by the phase advance from
//! block to block (any tone within +-10 Hz of a bank tone is measured
//! exactly, not just binned), its coherent amplitude (Hz of deviation) and
//! its power over the median of the bank (in the 3.3 Hz bandwidth of the
//! 300 ms window). A tone is accepted when (thresholds measured in the
//! survey of real channels):
//! - amplitude >= [`MIN_AMP_HZ`] (the line of a continuous digital carrier
//!   reaches 166 Hz at 100 ms resolution, the weakest real tone event 184
//!   Hz; CTCSS is sent at 250 Hz or more on 12.5 kHz channels). Real tones
//!   under 170 Hz of deviation are not reported;
//! - line >= [`MIN_SNR_DB`] over the median of the bank;
//! - the two halves of the window agree within [`MAX_HALF_DIFF_HZ`]
//!   (stable within +-0.1 Hz over 300 ms);
//! - the measured frequency is within [`ctcss_tolerance`] of a table tone;
//! - it is not a line of a digital TDMA comb: a line within 0.05 Hz of a
//!   multiple of 16.667 Hz (DMR) or 12.5 Hz (NXDN) is rejected when another
//!   line of the same comb is within 10 dB of it.
//!
//! An accepted tone opens an event unless the nearest comb frequency
//! (within 2 Hz) carries a comb line within 10 dB, with a second line of
//! the same comb, or another line within 10 dB sits at f/3, f/2, 2f/3,
//! 3f/2, 2f or 3f (harmonic family); it ends after 600 ms without the tone
//! in the window, unless the same tone returns within [`MERGE_S`] (fades).
//! A phase reversal of more than 90 degrees followed by the end of the tone
//! within 300 ms is a reverse burst: the event ends at the reversal and the
//! burst is reported. While the event lasts the comb test is repeated on
//! its mean frequency (more precise than one 300 ms window: a DMR comb line
//! measures 199.85-200.16 Hz in single windows) against every window with
//! the line in the event's bank, also those below 20 dB; an event whose
//! windows sit on a comb at least a third of the time is not reported.

use super::tables::{ctcss_tolerance, CTCSS};
use std::f64::consts::PI;

pub const BLOCK_S: f64 = 0.05;
pub const WINDOW_BLOCKS: usize = 6;
pub const MIN_AMP_HZ: f64 = 170.0;
/// A strong line for DCS suppression and the comb vote (any sub-audible
/// line, tone or not).
pub const LINE_AMP_HZ: f64 = 60.0;
/// Ratios of the harmonic family test at opening.
const FAMILY: [f64; 6] = [1.0 / 3.0, 0.5, 2.0 / 3.0, 1.5, 2.0, 3.0];
/// An event that did not end with a reverse burst continues if the same
/// tone returns within this time (fades of mobile signals), s.
pub const MERGE_S: f64 = 1.0;
pub const MIN_SNR_DB: f64 = 20.0;
pub const MAX_HALF_DIFF_HZ: f64 = 0.2;
/// Digital comb bases (DMR 60 ms frame, NXDN 80 ms frame), Hz.
pub const COMB_BASES: [f64; 2] = [50.0 / 3.0, 12.5];
pub const COMB_NEAR_HZ: f64 = 0.05;
pub const COMB_SECOND_DB: f64 = 10.0;
/// Band searched for the second comb line, Hz (flat part of the branch).
pub const COMB_LO_HZ: f64 = 30.0;
pub const COMB_HI_HZ: f64 = 290.0;
/// Blocks without the tone that end an event.
const LOSS_BLOCKS: usize = 12;
/// Presence of an active tone in the 300 ms window.
const PRESENT_SNR_DB: f64 = 10.0;
const PRESENT_HZ: f64 = 0.8;
/// A tone ended by a reverse burst is not reopened for this long, blocks.
const REVERSE_HOLDOFF_BLOCKS: usize = 10;
/// A phase reversal followed by more than this much tone is not a reverse
/// burst (the burst lasts about 200 ms before the carrier drops; a change of
/// transmitter on the same tone reads as a reversal too), blocks.
const REV_TAIL_BLOCKS: usize = 6;
/// Consecutive valid windows that open an event. One: three cost three
/// weak real transmissions (tones of 60-200 Hz at 20-23 dB); the false
/// openings of a synthetic DMR-like comb at 12 dB RF S/N (lines measured up
/// to 1.6 Hz off the comb, 4-5 in 400 transmissions) are stopped by the
/// wide comb test at opening instead.
const CONFIRM_WINDOWS: usize = 1;
/// Reach of the comb test at opening, Hz.
const COMB_WIDE_HZ: f64 = 2.0;
/// Consecutive windows with a strong line that suppress DCS.
pub const LINE_RUN: usize = 4;
/// Level of the reversed block against the event's level.
const REV_MIN_LEVEL: f64 = 0.8;
/// DC blocker corner, Hz (the sub branch carries the carrier offset).
const DC_HZ: f64 = 4.0;

/// A finished CTCSS event (times in seconds of the sub branch).
#[derive(Clone, Debug, PartialEq)]
pub struct CtcssEvent {
    /// Index in [`CTCSS`].
    pub tone: usize,
    pub measured_hz: f32,
    pub amp_hz: f32,
    pub snr_db: f32,
    pub start_s: f64,
    pub detected_s: f64,
    pub end_s: f64,
    pub reverse_burst: bool,
}

#[derive(Clone, Copy, Default)]
struct Eval {
    valid: bool,
    tone: usize,
    bank: usize,
    hz: f64,
    amp: f64,
    snr_db: f64,
    /// A strong line is present (any frequency): suppresses DCS.
    line: bool,
}

struct Active {
    tone: usize,
    bank: usize,
    hz: f64,
    amp: f64,
    snr_db: f64,
    start_s: f64,
    detected_s: f64,
    missing: usize,
    last_good: Option<(usize, f64)>,
    first_missing_s: f64,
    /// Windows that passed every test, and the sum of their frequencies.
    n_valid: usize,
    sum_hz: f64,
    /// Windows in which the event's mean frequency sat on a digital comb
    /// with a second comb line within 10 dB.
    n_comb: usize,
    /// Windows with the line in the event's bank at any level.
    n_any: usize,
    /// Phase reversal seen (block, time): a reverse burst if the tone stops
    /// within [`REV_TAIL_BLOCKS`].
    pending_rev: Option<(usize, f64)>,
}

impl Active {
    fn mean_hz(&self) -> f64 {
        if self.n_valid > 0 {
            self.sum_hz / self.n_valid as f64
        } else {
            self.hz
        }
    }

    /// The event is kept unless its mean frequency is a digital comb line.
    fn event(&self, end_s: f64, reverse_burst: bool) -> Option<CtcssEvent> {
        if 3 * self.n_comb >= self.n_any.max(1) {
            return None;
        }
        Some(CtcssEvent {
            tone: self.tone,
            measured_hz: self.mean_hz() as f32,
            amp_hz: self.amp as f32,
            snr_db: self.snr_db as f32,
            start_s: self.start_s,
            detected_s: self.detected_s,
            end_s,
            reverse_burst,
        })
    }
}

pub struct CtcssDetector {
    rate: f64,
    block: usize,
    w: Vec<f64>,
    /// Phase at the start of the current block, and the running phasor
    /// (cos, sin) with its per-sample step.
    phase: Vec<f64>,
    rot: Vec<(f64, f64)>,
    step: Vec<(f64, f64)>,
    acc: Vec<(f64, f64)>,
    n_in_block: usize,
    blocks: Vec<Vec<(f64, f64)>>,
    nblocks: usize,
    ring: Vec<f32>,
    dc: f64,
    dc_a: f64,
    samples: u64,
    active: Option<Active>,
    holdoff: Option<(usize, usize)>,
    last: Eval,
    /// Finished event kept for [`MERGE_S`] in case the tone returns.
    held: Option<CtcssEvent>,
    /// Tone, consecutive valid windows and sum of their frequencies before
    /// opening.
    confirm: Option<(usize, usize, f64)>,
    line_run: usize,
}

impl CtcssDetector {
    pub fn new(rate: f64) -> Self {
        let block = (BLOCK_S * rate).round() as usize;
        let n = CTCSS.len();
        CtcssDetector {
            rate,
            block,
            w: CTCSS.iter().map(|t| 2.0 * PI * t.hz as f64 / rate).collect(),
            phase: vec![0.0; n],
            rot: vec![(1.0, 0.0); n],
            step: CTCSS.iter().map(|t| { let w = 2.0 * PI * t.hz as f64 / rate; (w.cos(), w.sin()) }).collect(),
            acc: vec![(0.0, 0.0); n],
            n_in_block: 0,
            blocks: Vec::with_capacity(WINDOW_BLOCKS + 1),
            nblocks: 0,
            ring: Vec::with_capacity(2 * WINDOW_BLOCKS * block),
            dc: 0.0,
            dc_a: 1.0 - (-2.0 * PI * DC_HZ / rate).exp(),
            samples: 0,
            active: None,
            holdoff: None,
            last: Eval::default(),
            held: None,
            confirm: None,
            line_run: 0,
        }
    }

    pub fn block_s(&self) -> f64 {
        self.block as f64 / self.rate
    }

    /// A strong sub-audible line has been present for [`LINE_RUN`]
    /// windows, or an event is open. Single windows do not count: a DCS
    /// word gives lines at multiples of 5.84 Hz that pass in a window now
    /// and then (code 365 at 12 dB lost 90 % of its detections).
    pub fn line_present(&self) -> bool {
        self.line_run >= LINE_RUN || self.active.is_some()
    }

    /// The tone (index in `CTCSS`) of the event open now, if any (the
    /// live receiver shows it while the transmission lasts).
    pub fn open_tone(&self) -> Option<usize> {
        self.active.as_ref().map(|a| a.tone)
    }

    pub fn process(&mut self, x: &[f32], out: &mut Vec<CtcssEvent>) {
        for &v in x {
            self.dc += self.dc_a * (v as f64 - self.dc);
            let y = v as f64 - self.dc;
            for ((a, r), st) in self.acc.iter_mut().zip(self.rot.iter_mut()).zip(&self.step) {
                a.0 += y * r.0;
                a.1 -= y * r.1;
                *r = (r.0 * st.0 - r.1 * st.1, r.0 * st.1 + r.1 * st.0);
            }
            let wlen = WINDOW_BLOCKS * self.block;
            if self.ring.len() == 2 * wlen {
                self.ring.drain(..wlen);
            }
            self.ring.push(y as f32);
            self.samples += 1;
            self.n_in_block += 1;
            if self.n_in_block == self.block {
                self.end_block(out);
            }
        }
    }

    fn end_block(&mut self, out: &mut Vec<CtcssEvent>) {
        // Exact phasors at the next block start (no drift).
        for k in 0..self.phase.len() {
            self.phase[k] = (self.phase[k] + self.w[k] * self.block as f64) % (2.0 * PI);
            self.rot[k] = (self.phase[k].cos(), self.phase[k].sin());
        }
        let z = std::mem::replace(&mut self.acc, vec![(0.0, 0.0); CTCSS.len()]);
        if self.blocks.len() == WINDOW_BLOCKS {
            self.blocks.remove(0);
        }
        self.blocks.push(z);
        self.n_in_block = 0;
        self.nblocks += 1;
        let now = self.samples as f64 / self.rate;
        if self.blocks.len() < WINDOW_BLOCKS {
            return;
        }
        let e = self.evaluate();
        self.last = e;
        self.line_run = if e.line { self.line_run + 1 } else { 0 };
        let m = self.nblocks;
        if let Some(h) = &self.held {
            if now - h.end_s > MERGE_S + (WINDOW_BLOCKS + 1) as f64 * self.block_s() {
                out.push(self.held.take().expect("checked"));
            }
        }
        let bs = self.block_s();
        let comb_now = match &self.active {
            Some(a) if e.bank == a.bank && e.amp >= LINE_AMP_HZ => {
                let f = a.mean_hz();
                COMB_BASES.iter().any(|&b| (f - (f / b).round() * b).abs() <= COMB_NEAR_HZ) && self.is_comb(f, e.amp)
            }
            _ => false,
        };
        if let Some(a) = self.active.as_mut() {
            if e.valid && e.bank == a.bank && e.tone == a.tone {
                a.n_valid += 1;
                a.sum_hz += e.hz;
            }
            // Every window with the line in the event's bank, also below
            // 20 dB (a DMR comb line sits at 18-20 dB), judges the comb.
            if e.bank == a.bank && e.amp >= LINE_AMP_HZ {
                a.n_any += 1;
                if comb_now {
                    a.n_comb += 1;
                }
            }
            // Presence of the active tone: the 300 ms window still holds it
            // (same bank, 30 % of the level, 10 dB, within 0.8 Hz: a fading mobile
            // signal swings the measured level 3:1). A test on
            // one 50 ms block alone is passed by the discriminator noise
            // between transmissions.
            let present = e.bank == a.bank && e.amp >= 0.3 * a.amp && e.snr_db >= PRESENT_SNR_DB && (e.hz - a.hz).abs() <= PRESENT_HZ;
            // Phase reversal: newest block against the phase predicted from
            // the last strong block.
            let zb = self.blocks[WINDOW_BLOCKS - 1][a.bank];
            let amp = 2.0 * (zb.0 * zb.0 + zb.1 * zb.1).sqrt() / self.block as f64;
            let mut reversed = false;
            if amp >= 0.6 * a.amp {
                let ph = zb.1.atan2(zb.0);
                if let Some((lm, lph)) = a.last_good {
                    let df = a.hz - CTCSS[a.bank].hz as f64;
                    // Bank phase advance per block for a tone df off the bank.
                    let pred = lph + 2.0 * PI * df * bs * (m - lm) as f64;
                    let mut d = ph - pred;
                    d = (d + PI).rem_euclid(2.0 * PI) - PI;
                    // At full level only: in a fade (level 0.6-0.8) the phase
                    // of a weak tone wanders and gave false reversals.
                    if d.abs() > PI / 2.0 && m - lm <= 3 && amp >= REV_MIN_LEVEL * a.amp {
                        reversed = true;
                    }
                }
                a.last_good = Some((m, ph));
            }
            if reversed && a.pending_rev.is_none() {
                a.pending_rev = Some((m, now - bs));
            }
            // The tone went on after the reversal: not a reverse burst (a
            // change of transmitter on the same tone, or a glitch).
            if let Some((pm, _)) = a.pending_rev {
                if present && m - pm > REV_TAIL_BLOCKS {
                    a.pending_rev = None;
                }
            }
            if present {
                a.missing = 0;
                a.amp = 0.9 * a.amp + 0.1 * e.amp;
                if e.valid && e.tone == a.tone {
                    a.hz = 0.8 * a.hz + 0.2 * e.hz;
                }
            } else {
                if a.missing == 0 {
                    // The window fails when about half of it is past the end.
                    a.first_missing_s = now - 0.5 * WINDOW_BLOCKS as f64 * bs;
                }
                a.missing += 1;
                if a.missing >= LOSS_BLOCKS {
                    if let Some((_, t)) = a.pending_rev {
                        out.extend(a.event(t, true));
                        self.holdoff = Some((a.tone, m + REVERSE_HOLDOFF_BLOCKS));
                    } else if let Some(ev) = a.event(a.first_missing_s, false) {
                        if let Some(h) = self.held.replace(ev) {
                            out.push(h);
                        }
                    }
                    self.active = None;
                }
            }
            return;
        }
        if !e.valid {
            self.confirm = None;
            return;
        }
        // Consecutive valid windows on the same tone.
        let (n, sum) = match self.confirm {
            Some((t, n, sum)) if t == e.tone => (n + 1, sum + e.hz),
            _ => (1, e.hz),
        };
        self.confirm = Some((e.tone, n, sum));
        if n < CONFIRM_WINDOWS {
            return;
        }
        self.confirm = None;
        // The comb test again on the mean of the confirming windows, and
        // with a wider reach: a comb line measured off by a neighbouring
        // comb line (synthetic comb at 12 dB: 131.70 Hz for the 133.33 Hz
        // line) still has the comb at the nearest comb frequency.
        let mean_hz = sum / n as f64;
        if self.is_comb(mean_hz, e.amp) || self.comb_near(mean_hz, e.amp) || self.family(mean_hz, e.amp) {
            return;
        }
        if let Some((t, until)) = self.holdoff {
            if m < until && t == e.tone {
                return;
            }
            self.holdoff = None;
        }
        let ph = {
            let zb = self.blocks[WINDOW_BLOCKS - 1][e.bank];
            zb.1.atan2(zb.0)
        };
        let mut start_s = now - (WINDOW_BLOCKS + CONFIRM_WINDOWS - 1) as f64 * bs;
        let mut detected_s = now;
        if let Some(h) = &self.held {
            if h.tone == e.tone && start_s - h.end_s <= MERGE_S {
                start_s = h.start_s;
                detected_s = h.detected_s;
                self.held = None;
            }
        }
        self.active = Some(Active {
            tone: e.tone,
            bank: e.bank,
            hz: e.hz,
            amp: e.amp,
            snr_db: e.snr_db,
            start_s,
            detected_s,
            missing: 0,
            last_good: Some((m, ph)),
            first_missing_s: now,
            n_valid: n,
            sum_hz: sum,
            n_comb: 0,
            n_any: 1,
            pending_rev: None,
        });
    }

    /// Ends an open event at the end of the stream.
    pub fn finish(&mut self, out: &mut Vec<CtcssEvent>) {
        if let Some(h) = self.held.take() {
            out.push(h);
        }
        if let Some(a) = self.active.take() {
            let now = self.samples as f64 / self.rate;
            if let Some((_, t)) = a.pending_rev {
                out.extend(a.event(t, true));
            } else {
                let end = if a.missing > 0 { a.first_missing_s } else { now };
                out.extend(a.event(end, false));
            }
        }
    }

    fn evaluate(&self) -> Eval {
        let nb = CTCSS.len();
        let mut p = vec![0.0f64; nb];
        for (k, pk) in p.iter_mut().enumerate() {
            *pk = self.blocks.iter().map(|b| b[k].0 * b[k].0 + b[k].1 * b[k].1).sum();
        }
        let (kb, _) = p.iter().enumerate().fold((0, -1.0), |(bi, bv), (i, &v)| if v > bv { (i, v) } else { (bi, bv) });
        let mut sorted = p.clone();
        sorted.sort_by(|a, b| a.total_cmp(b));
        let median = sorted[nb / 2].max(1e-30);
        // Phase advance per block (weighted), whole window and halves.
        let inc = |a: usize, b: usize| -> f64 {
            let (mut re, mut im) = (0.0, 0.0);
            for i in a + 1..=b {
                let (x, y) = (self.blocks[i][kb], self.blocks[i - 1][kb]);
                re += x.0 * y.0 + x.1 * y.1;
                im += x.1 * y.0 - x.0 * y.1;
            }
            im.atan2(re)
        };
        let bs = self.block_s();
        let to_hz = |d: f64| CTCSS[kb].hz as f64 + d / (2.0 * PI * bs);
        let hz = to_hz(inc(0, WINDOW_BLOCKS - 1));
        let ha = to_hz(inc(0, WINDOW_BLOCKS / 2));
        let hb = to_hz(inc(WINDOW_BLOCKS / 2 - 1, WINDOW_BLOCKS - 1));
        // Coherent amplitude: blocks de-rotated by the measured offset.
        let df = hz - CTCSS[kb].hz as f64;
        let (mut sr, mut si) = (0.0, 0.0);
        for (i, b) in self.blocks.iter().enumerate() {
            let a = -2.0 * PI * df * bs * i as f64;
            let (s, c) = a.sin_cos();
            sr += b[kb].0 * c - b[kb].1 * s;
            si += b[kb].0 * s + b[kb].1 * c;
        }
        let n = (WINDOW_BLOCKS * self.block) as f64;
        let amp = 2.0 * (sr * sr + si * si).sqrt() / n;
        let snr_db = 10.0 * ((sr * sr + si * si) / median).log10();
        let line = amp >= LINE_AMP_HZ && snr_db >= MIN_SNR_DB;
        let mut e = Eval { valid: false, tone: 0, bank: kb, hz, amp, snr_db, line };
        if !line || amp < MIN_AMP_HZ || (ha - hb).abs() > MAX_HALF_DIFF_HZ {
            return e;
        }
        let (ti, _) = CTCSS.iter().enumerate().fold((0, f64::MAX), |(bi, bd), (i, t)| {
            let d = (t.hz as f64 - hz).abs();
            if d < bd {
                (i, d)
            } else {
                (bi, bd)
            }
        });
        if (CTCSS[ti].hz as f64 - hz).abs() > ctcss_tolerance(ti) as f64 {
            return e;
        }
        if self.is_comb(hz, amp) {
            return e;
        }
        e.valid = true;
        e.tone = ti;
        e
    }

    /// The nearest comb frequency (within [`COMB_WIDE_HZ`]) carries a line
    /// within 10 dB of the tone, and so does another line of the same comb.
    fn comb_near(&self, hz: f64, amp: f64) -> bool {
        let lim = amp * 10f64.powf(-COMB_SECOND_DB / 20.0);
        let w = &self.ring[self.ring.len().saturating_sub(WINDOW_BLOCKS * self.block)..];
        COMB_BASES.iter().any(|&base| {
            let k = (hz / base).round();
            let f = k * base;
            (hz - f).abs() <= COMB_WIDE_HZ && super::analysis::goertzel_amp(w, self.rate, f) >= lim && self.is_comb(f, amp)
        })
    }

    /// Another sub-audible line (30-290 Hz) within 10 dB of the tone at
    /// f/3, f/2, 2f/3, 3f/2, 2f or 3f: one fundamental and its harmonics,
    /// a continuous digital carrier (lines at 70.59, 141.18 and 211.76 Hz
    /// measured on one), not a CTCSS tone.
    fn family(&self, hz: f64, amp: f64) -> bool {
        let lim = amp * 10f64.powf(-COMB_SECOND_DB / 20.0);
        let w = &self.ring[self.ring.len().saturating_sub(WINDOW_BLOCKS * self.block)..];
        FAMILY.iter().map(|r| r * hz).filter(|f| (COMB_LO_HZ..=COMB_HI_HZ).contains(f)).any(|f| super::analysis::goertzel_amp(w, self.rate, f) >= lim)
    }

    fn is_comb(&self, hz: f64, amp: f64) -> bool {
        for base in COMB_BASES {
            let k = (hz / base).round();
            if (hz - k * base).abs() > COMB_NEAR_HZ {
                continue;
            }
            let lim = amp * 10f64.powf(-COMB_SECOND_DB / 20.0);
            // Every other line of the comb in the flat part of the branch
            // (DMR shows k * 33.33 Hz with the neighbours of a line 11 dB
            // down and the next ones within 3-9 dB).
            let w = &self.ring[self.ring.len().saturating_sub(WINDOW_BLOCKS * self.block)..];
            let (k0, k1) = ((COMB_LO_HZ / base).ceil() as i64, (COMB_HI_HZ / base).floor() as i64);
            for kk in k0..=k1 {
                let f = kk as f64 * base;
                if kk as f64 == k {
                    continue;
                }
                if super::analysis::goertzel_amp(w, self.rate, f) >= lim {
                    return true;
                }
            }
        }
        false
    }
}
