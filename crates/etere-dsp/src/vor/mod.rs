//! VOR, the radio beacons of the airways (108-117.95 MHz, AM): in which
//! direction from the beacon the receiver is. The carrier has a 30 Hz
//! amplitude modulation whose phase turns with the direction and a
//! sub-carrier at 9960 Hz whose 30 Hz frequency modulation has the same
//! phase everywhere: the difference is the magnetic bearing from the
//! station. A 1020 Hz tone sends its identifier in Morse.
//!
//! [`VorDecoder`] takes the samples of one channel and says once a second
//! what it knows. [`stations`] is the table of the beacons and who is who.

pub mod bearing;
mod front;
mod morse;
pub mod stations;
#[cfg(test)]
mod synth;
#[cfg(test)]
mod tests;

use bearing::{turn, Bearing};
use front::Front;
use morse::Ident;
use num_complex::Complex32;
use std::collections::VecDeque;

/// Rate of the channel's samples, at least: the sub-carrier with its
/// modulation, on either side, and the carrier's error.
pub const CHANNEL_RATE: f64 = 32_000.0;

/// A beacon's channel within [`Channel::near`] of this frequency, Hz:
/// 108.00 to 117.95 MHz every 50 kHz; up to 111.95 the odd tenths and their
/// +50 kHz belong to the landing systems.
pub fn channel(hz: f64, near: f64) -> Option<f64> {
    let k = (hz / 50e3).round() as i64;
    let vor = (2160..2360).contains(&k) && (k >= 2240 || (k / 2) % 2 == 0);
    (vor && (hz - k as f64 * 50e3).abs() <= near).then_some(k as f64 * 50e3)
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord)]
pub enum State {
    #[default]
    None,
    /// A carrier, nothing of a beacon on it (yet).
    Carrier,
    /// Recognised, no bearing.
    Weak,
    Bearing,
}

impl State {
    pub fn word(self) -> &'static str {
        match self {
            State::None => "none",
            State::Carrier => "carrier",
            State::Weak => "weak",
            State::Bearing => "bearing",
        }
    }
}

/// What is known at the end of a second.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Status {
    /// Seconds of signal so far.
    pub time_s: f64,
    pub state: State,
    /// Magnetic, from the station, degrees (0 to 360), and its accuracy: the
    /// error is within twice that 95 % of the time.
    pub bearing: Option<f64>,
    pub accuracy: Option<f64>,
    pub ident: Option<String>,
    /// Depth of the 30 Hz modulation, %, and the sub-carrier, Hz.
    pub depth: Option<f64>,
    pub sub_hz: Option<f64>,
    /// Carrier over the noise density, dBHz, and from the channel, Hz.
    pub cn0: Option<f64>,
    pub offset_hz: Option<f64>,
    /// Seconds the bearing is made of.
    pub seconds: usize,
    /// A weak beacon that was stronger for a while: what an aircraft passing
    /// by reflects has another bearing, and one shown since the channel was
    /// tuned is not to be trusted.
    pub flash: bool,
}

/// The largest standard error a bearing is shown with, degrees.
const SHOW_DEG: f64 = 3.0;
/// Standard error that is not ours, degrees: a station's own radials may be
/// 2 degrees off (ICAO Annex 10), and the ground around reflects.
const STATION_DEG: f64 = 1.0;
/// Power of the 30 Hz line over the noise from which a bearing is made.
const AM_SHOW: f64 = 40.0;
/// Seconds without the carrier after which everything starts again.
const GONE_S: usize = 3;
/// After a change of bearing without a pause of the carrier the new one is
/// believed only after this many seconds of agreement.
const SETTLE_S: usize = 60;

/// A flash: a beacon below 30 dBHz whose seconds added up have so many times
/// the level it has in its weaker moments, themselves below 20 dBHz.
const FLASH: (f64, f64, f64) = (1e3, 3.0, 1e2);
/// Its levels are remembered for this long, s.
const LEVELS_S: usize = 90;
/// The identifier is looked for from this C/N0 (a ratio: 40 dBHz).
const NAME_MIN: f64 = 1e4;

pub struct VorDecoder {
    front: Front,
    bearing: Bearing,
    ident: Ident,
    pending: Vec<Complex32>,
    second: u64,
    /// Level of the last seconds, whatever the carrier did.
    levels: VecDeque<f64>,
    /// Level of the seconds behind the last bearing shown.
    shown_level: Option<f64>,
    gone: usize,
    /// Seconds still to agree after a change of bearing.
    settle: usize,
    /// The sub-carrier was there the second before.
    sure: bool,
    /// The last bearing shown before that.
    shown: Option<f64>,
    name: Option<String>,
}

impl VorDecoder {
    /// `rate`: of the samples given, at least [`CHANNEL_RATE`].
    pub fn new(rate: f64) -> VorDecoder {
        let front = Front::new(rate);
        VorDecoder { bearing: Bearing::new(front.narrow_rate()), pending: Vec::with_capacity(front.block() + 4096), front, ident: Ident::new(), second: 0, levels: VecDeque::with_capacity(LEVELS_S + 1), shown_level: None, gone: 0, settle: 0, sure: false, shown: None, name: None }
    }

    pub fn memory_bytes(&self) -> usize {
        self.front.memory_bytes() + self.bearing.memory_bytes() + self.ident.memory_bytes() + 8 * self.pending.capacity()
    }

    /// Samples of the channel at 0 Hz, any number; one [`Status`] for each
    /// second completed.
    pub fn process(&mut self, x: &[Complex32], out: &mut Vec<Status>) {
        self.pending.extend_from_slice(x);
        let n = self.front.block();
        while self.pending.len() >= n {
            let p = std::mem::take(&mut self.pending);
            out.push(self.one(&p[..n]));
            self.pending = p;
            self.pending.drain(..n);
        }
    }

    fn restart(&mut self) {
        self.bearing.clear();
        self.ident.clear();
        self.name = None;
        self.gone = 0;
        self.settle = 0;
        self.sure = false;
        self.shown = None;
    }

    fn one(&mut self, x: &[Complex32]) -> Status {
        let s = self.front.second(x);
        self.second += 1;
        self.levels.push_back(s.level);
        if self.levels.len() > LEVELS_S {
            self.levels.pop_front();
        }
        let mut st = Status { time_s: self.second as f64, ..Default::default() };
        // The one shown was a flash's: said once.
        if self.shown_level.is_some_and(|l| self.flash(l)) {
            self.shown_level = None;
            st.flash = true;
        }
        let Some(offset) = s.carrier else {
            self.restart();
            return st;
        };
        if s.new_carrier {
            self.restart();
        }
        st.state = State::Carrier;
        st.offset_hz = Some(offset);
        // Gone for a few seconds, as far as its level lets one say.
        let (mean, _) = self.bearing.level(1);
        if mean > 30.0 && s.level < 0.1 * mean {
            self.gone += 1;
            if self.gone >= GONE_S {
                self.restart();
                st.state = State::None;
                st.offset_hz = None;
                return st;
            }
        } else {
            self.gone = 0;
        }
        self.ident.push(&s.tone);
        self.bearing.push(s);
        self.conflicts();
        let (_, level) = self.bearing.level(10);
        st.cn0 = Some(10.0 * level.max(1.0).log10());
        st.seconds = self.bearing.seconds();
        if level > NAME_MIN && self.second.is_multiple_of(3) {
            if let Some(i) = self.ident.read() {
                self.name = Some(i);
            }
        }
        st.flash |= self.flash(self.bearing.level(1).0);
        let fix = self.bearing.fix();
        self.sure = fix.is_some_and(|f| f.has_sub());
        match fix {
            Some(f) if f.has_sub() => {
                st.state = State::Weak;
                st.sub_hz = Some(f.sub_hz);
                if f.has_am() {
                    st.depth = Some(100.0 * f.depth);
                    let good = f.am >= AM_SHOW && f.sigma <= SHOW_DEG && f.seconds >= 4 && !f.apart && f.scatter < 5.0;
                    // The bearing of before is believed at once: something
                    // passed by, or some samples were lost.
                    let as_before = self.shown.is_some_and(|b| turn(f.bearing, b).abs() < 4.0_f64.max(3.0 * f.sigma));
                    if good && !st.flash && (self.settle == 0 || as_before) {
                        self.shown = Some(f.bearing);
                        self.shown_level = Some(self.bearing.level(1).0);
                        st.state = State::Bearing;
                        st.bearing = Some(f.bearing);
                        st.accuracy = Some(f.sigma.hypot(STATION_DEG));
                    }
                }
                st.ident = self.name.clone();
            }
            _ => {
                if let Some(d) = self.bearing.am_only() {
                    st.state = State::Weak;
                    st.depth = Some(100.0 * d);
                }
            }
        }
        st
    }

    /// A level that is only a flash's (see [`FLASH`]).
    fn flash(&self, level: f64) -> bool {
        if self.levels.len() < 15 || level > FLASH.0 {
            return false;
        }
        let v: Vec<f64> = self.levels.iter().copied().collect();
        let mut v: Vec<f64> = v.windows(3).map(|w| w.iter().sum::<f64>() / 3.0).collect();
        v.sort_by(f64::total_cmp);
        let low = v[v.len() / 5];
        low < FLASH.2 && level > FLASH.1 * low
    }

    /// The newest seconds against the rest: when they disagree only they
    /// stay, and it takes a while before a bearing is shown again.
    fn conflicts(&mut self) {
        self.settle = self.settle.saturating_sub(1);
        if !self.sure {
            return;
        }
        for n in [3, 6, 12, 24, 40] {
            if self.bearing.broken(n) {
                self.bearing.keep_last(n);
                return;
            }
            if let Some((d, e)) = self.bearing.newest(n) {
                if e < 8.0 && d.abs() > 4.0_f64.max(4.5 * e) {
                    self.bearing.keep_last(n);
                    self.settle = SETTLE_S;
                    return;
                }
            }
        }
    }
}
