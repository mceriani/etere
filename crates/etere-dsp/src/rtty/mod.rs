//! Radioteletype (RTTY) as a library: finds the two tones, the shift and
//! the speed by measurement ([`acquire`]), reads ITA2 with asynchronous
//! framing ([`demod`]) and shows text only while the start/stop framing is
//! good. Below that it reports only what the signal is.
//!
//! Polarity convention: mark (the idle state, the stop bit, a 1 bit) is the
//! upper radio frequency, space the lower, as in amateur RTTY and in the
//! weather broadcasts; `reverse` swaps them.
//!
//! Written for Etere from the published facts (ITA2 table, speeds, shifts);
//! no code was taken from other projects.

pub mod acquire;
pub mod demod;
pub mod ita2;
pub mod synth;

pub use acquire::{Acquired, Acquirer};
pub use demod::{Demod, Framer, RxChar};

use num_complex::Complex32;

/// Tones must be keyed in opposition at least this much (correlation of
/// their envelopes).
pub const MAX_RHO: f32 = -0.25;
/// Line score that declares a speed.
pub const MIN_SCORE: f32 = 1.8;
/// The best speed's line score must be this many times that of the best
/// other speed (a teleprinter has one cadence; wideband data such as a
/// 4800 Bd radiosonde scores all speeds alike; 75 and 100 Bd teleprinters
/// score 1.17-1.3 times their neighbours).
const SPEED_MARGIN: f32 = 1.1;
/// A teleprinter's two tones stand out of the floor (dB); wideband data
/// cut by the slice makes "tones" at the floor (radiosonde: 0.3-0.5 dB).
const MIN_LEVEL_DB: f32 = 1.5;
/// Speed measurement that keeps a confirmed reader recognised.
const HOLD_SCORE: f32 = 1.5;
const HOLD_MARGIN: f32 = 1.05;
/// How long a teleprinter must stay recognised before its text shows (s).
const CONFIRM_S: f64 = 4.0;
/// How long the reader's characters wait for the recognition (s); must be
/// under HISTORY_S so a held character is never older than the history.
const HOLD_S: f64 = 8.0;
/// History replayed into a new reader (s).
const HISTORY_S: f64 = 16.0;

/// What the decoder can say about the signal now.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Status {
    /// No pair of tones keyed in opposition.
    Nothing,
    /// A teleprinter (two tones in opposition, shift measured) whose text
    /// cannot be shown: framing not good enough, or speed not measurable
    /// (baud 0).
    TooWeak(Acquired),
    /// Text is being shown.
    Reading(Acquired),
}

pub struct RttyDecoder {
    fs: f64,
    acq: Acquirer,
    reverse: bool,
    usos: bool,
    hist: Vec<Complex32>,
    hist_pos: usize,
    hist_full: bool,
    demod: Option<Demod>,
    framer: Framer,
    reader_of: Option<Acquired>,
    samples: u64,
    fed: usize,
    /// Codes shown, kept only when asked (tests).
    code_log: Option<Vec<u8>>,
    /// Sample count since which the teleprinter has been recognised.
    recognised_since: Option<u64>,
    /// Sample count since which it has not been.
    unrecognised_since: Option<u64>,
    /// The current reader has been confirmed once.
    reader_confirmed: bool,
}

impl RttyDecoder {
    /// Slice at `fs`; the centre of the tone pair is searched within
    /// `centre_hz +- tune_hz`. The slice must hold `tune_hz + 500` Hz either
    /// side.
    pub fn new(fs: f64, centre_hz: f64, tune_hz: f64, reverse: bool) -> Self {
        RttyDecoder {
            fs,
            acq: Acquirer::new(fs, centre_hz, tune_hz),
            reverse,
            usos: false,
            hist: vec![Complex32::new(0.0, 0.0); (HISTORY_S * fs) as usize],
            hist_pos: 0,
            hist_full: false,
            demod: None,
            framer: Framer::new(false),
            reader_of: None,
            samples: 0,
            fed: 0,
            code_log: None,
            recognised_since: None,
            unrecognised_since: None,
            reader_confirmed: false,
        }
    }

    /// Keeps the 5-bit codes behind the text shown (for tests that compare
    /// codes rather than text).
    pub fn log_codes(&mut self) {
        self.code_log.get_or_insert_with(Vec::new);
    }

    /// Codes shown so far (empty unless `log_codes` was called).
    pub fn shown_codes(&self) -> &[u8] {
        self.code_log.as_deref().unwrap_or(&[])
    }

    /// Unshift on space (amateur option), off by default.
    pub fn set_usos(&mut self, on: bool) {
        self.usos = on;
        self.framer.shift.usos = on;
    }

    /// Bytes held on the heap.
    pub fn heap_bytes(&self) -> usize {
        self.acq.heap_bytes()
            + self.hist.capacity() * std::mem::size_of::<Complex32>()
            + self.demod.as_ref().map_or(0, |d| d.heap_bytes())
            + self.framer.heap_bytes()
    }

    pub fn acquirer(&self) -> &Acquirer {
        &self.acq
    }

    pub fn acquired(&self) -> Option<Acquired> {
        self.state()
    }

    fn fsk(a: &Acquired) -> bool {
        a.rho <= MAX_RHO && a.rho_s >= 3.0 && a.level_db >= MIN_LEVEL_DB
    }

    fn speed_known(a: &Acquired) -> bool {
        a.baud > 0.0 && a.score >= MIN_SCORE
    }

    /// The measured state; a speed hypothesis below the line threshold, or
    /// not clearly ahead of every other speed, is not a measurement and is
    /// cleared (baud 0 = not measurable).
    fn state(&self) -> Option<Acquired> {
        let mut a = self.acq.state()?;
        if a.score < MIN_SCORE || a.score < SPEED_MARGIN * a.score_other {
            a.baud = 0.0;
            a.stop = 0.0;
        }
        Some(a)
    }

    pub fn status(&self) -> Status {
        match self.state() {
            None => Status::Nothing,
            Some(a) if !Self::fsk(&a) => Status::Nothing,
            // Two tones in opposition with a measured shift: a teleprinter,
            // too weak when its speed cannot be measured.
            Some(a) if !Self::speed_known(&a) => Status::TooWeak(a),
            Some(a) if self.framer.showing() => Status::Reading(self.reader_of.unwrap_or(a)),
            Some(a) => Status::TooWeak(a),
        }
    }

    pub fn framer(&self) -> &Framer {
        &self.framer
    }

    pub fn process(&mut self, x: &[Complex32], out: &mut String) {
        // Cut at the acquisition's measurement moments: the result does not
        // depend on how the input is split.
        let mut x = x;
        while !x.is_empty() {
            let n = self.acq.until_eval().min(x.len());
            self.step(&x[..n], out);
            x = &x[n..];
        }
    }

    fn step(&mut self, x: &[Complex32], out: &mut String) {
        self.acq.process(x);
        for &s in x {
            self.hist[self.hist_pos] = s;
            self.hist_pos += 1;
            if self.hist_pos == self.hist.len() {
                self.hist_pos = 0;
                self.hist_full = true;
            }
        }
        self.samples += x.len() as u64;
        if let Some(d) = self.demod.as_mut() {
            d.process(x);
        }
        // (Re)start the reader when the measured signal changes.
        if let Some(a) = self.state() {
            if Self::fsk(&a) && Self::speed_known(&a) {
                let same = self.reader_of.is_some_and(|r| (r.f_lo - a.f_lo).abs() < 15.0 && (r.f_hi - a.f_hi).abs() < 15.0 && r.baud == a.baud);
                // A reader left over from an earlier passing measurement is
                // started again when the recognition begins, so the history
                // is read with the speed now measured.
                let fresh = self.recognised_since.is_none() && !self.reader_confirmed;
                if !same || fresh {
                    let mut d = Demod::new(self.fs, a.f_lo, a.f_hi, a.baud, self.reverse);
                    let (p, q) = if self.hist_full { (&self.hist[self.hist_pos..], &self.hist[..self.hist_pos]) } else { (&self.hist[..0], &self.hist[..self.hist_pos]) };
                    d.process(p);
                    d.process(q);
                    self.demod = Some(d);
                    self.reader_of = Some(a);
                    self.reader_confirmed = false;
                    self.fed = 0;
                    self.framer = Framer::new(self.usos);
                }
            }
        }
        // Text only while a teleprinter is recognised (tones keyed in
        // opposition, speed measured, the reader on those tones) and has
        // been for CONFIRM_S. Otherwise the reader's characters wait: they
        // are shown if the recognition comes (back) within HOLD_S, and
        // dropped if it does not, so a measurement that does not last
        // (another mode passing the tests for a moment) shows nothing.
        // A reader already confirmed keeps its recognition with some
        // hysteresis on the speed measurement (HOLD_SCORE, HOLD_MARGIN), so
        // a dip of the line score on a fading signal does not cut it off.
        let on_reader = |a: &Acquired| self.reader_of.is_some_and(|r| (r.f_lo - a.f_lo).abs() < 15.0 && (r.f_hi - a.f_hi).abs() < 15.0 && r.baud == a.baud);
        let recognised = self.state().is_some_and(|a| Self::fsk(&a) && Self::speed_known(&a) && on_reader(&a))
            || (self.reader_confirmed
                && self.acq.state().is_some_and(|a| Self::fsk(&a) && on_reader(&a) && a.score >= HOLD_SCORE && a.score >= HOLD_MARGIN * a.score_other));
        if !recognised {
            self.recognised_since = None;
            self.unrecognised_since.get_or_insert(self.samples);
        } else {
            self.recognised_since.get_or_insert(self.samples);
            self.unrecognised_since = None;
        }
        let confirmed = self.recognised_since.is_some_and(|t| (self.samples - t) as f64 >= CONFIRM_S * self.fs);
        self.reader_confirmed |= confirmed;
        if let Some(d) = self.demod.as_mut() {
            if !confirmed {
                let gone = self.unrecognised_since.is_some_and(|t| (self.samples - t) as f64 >= HOLD_S * self.fs);
                if gone && self.fed < d.chars.len() {
                    if self.framer.showing() {
                        out.push('\n');
                    }
                    self.framer = Framer::new(self.usos);
                    self.fed = d.chars.len();
                }
            } else {
                while self.fed < d.chars.len() {
                    self.framer.feed(d.chars[self.fed], out, self.code_log.as_mut());
                    self.fed += 1;
                }
            }
            // Characters already handed on (or dropped) are not kept.
            if self.fed > 4096 {
                d.chars.drain(..self.fed);
                self.fed = 0;
            }
        }
    }

    /// Measured stop length (bits) from consecutive framed characters.
    pub fn stop_bits(&self) -> Option<f64> {
        let d = self.demod.as_ref()?;
        let bit = 1.0 / self.reader_of?.baud;
        let mut v: Vec<f64> = d
            .chars
            .windows(2)
            .filter(|w| w[0].framed && w[1].framed)
            .map(|w| (w[1].t - w[0].t) / bit - 6.0)
            .filter(|s| (0.8..2.6).contains(s))
            .collect();
        if v.len() < 5 {
            return None;
        }
        let mid = v.len() / 2;
        v.select_nth_unstable_by(mid, |a, b| a.total_cmp(b));
        Some(v[mid])
    }
}
