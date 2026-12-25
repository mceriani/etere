//! HF weather fax (radiofax), receive only: 120 lines per minute, IOC 576.
//!
//! The format (Bureau of Meteorology, "Technical characteristics of Voice
//! and Fax HF transmissions"): an audio tone at 1900 Hz moved by its
//! picture, 1500 Hz black, 2300 Hz white; two lines a second of 1810 points
//! (576 pi). Start: 5 s of black and white alternating at 300 Hz; phasing:
//! 60 lines of 25 ms white and 475 ms black; picture lines starting with
//! 25 ms of white; stop: 5 s alternating at 450 Hz, then black.
//!
//! [`FaxDecoder`] takes audio or the receiver's channel and gives
//! [`Event`]s. The tone's frequency goes on a tape ([`detect::Tape`]),
//! 1 byte per sample at about 6 kS/s, and the picture is drawn from it, so
//! that every line can be drawn again when the line clock is known better:
//!
//! - start tone, then phasing: the pulses of the phasing lines give where a
//!   line starts, the line clock and the tuning error; the picture begins
//!   after the 60th (sooner when the station sends fewer);
//! - anywhere in a chart: 10 s of signal with the 2 lines per second
//!   structure start a picture from what the tape holds; its lines are
//!   aligned when they carry the white pulse;
//! - while it arrives the picture's upright lines give the clock error
//!   ([`grid`]);
//! - the end: the stop tone, another start tone, [`LOST_S`] without a fax
//!   signal, or [`MAX_LINES`].

pub mod detect;
pub mod grid;
mod phasing;
#[cfg(test)]
mod tests;

use std::collections::VecDeque;

use num_complex::Complex32;

use crate::sstv::front::{Band, Front};
use detect::{alike, bins, highpass, hz, structure, tuning_from, Tape, ToneMeter, ToneRun, ToneStep, BINS, BLACK_HZ, MAX_TUNING_HZ, SPAN_HZ, WHITE_HZ};
use grid::{Blocks, BLOCK_LINES, COLS, WIDE_PPM};
use phasing::Phasing;

/// Points per line (576 pi).
pub const WIDTH: usize = 1810;
/// A line lasts this long, s.
pub const LINE_S: f64 = 0.5;
/// The white pulse at the start of a line, s.
pub const PULSE_S: f64 = 0.025;
/// Name in the window.
pub const NAME: &str = "Weather fax 120";
/// Phasing lines sent.
pub const PHASING_LINES: usize = 60;
/// A picture ends after this long without a fax signal, s.
pub const LOST_S: f64 = 20.0;
/// ... and after this many lines (the next lines make a new one).
pub const MAX_LINES: usize = 4000;
/// Pictures of fewer lines are not kept (a start tone and nothing else).
pub const MIN_LINES: usize = 10;

/// The tone, its shifts and the tuning error.
const FAX_BAND: Band = Band { centre_hz: CENTRE_HZ, target_rate: 6000.0, pass_hz: 550.0, stop_hz: 900.0, atten_db: 45.0 };
/// The audio frequency half way between black and white, Hz.
pub const CENTRE_HZ: f64 = 1900.0;
/// Blocks of the tone and carrier measures, s.
const BLOCK_S: f64 = 0.1;
/// Waiting, the tape holds this much, s.
const WAIT_TAPE_S: f64 = 30.0;
/// Signal looked at for the 2 lines per second structure, s, and how alike
/// the lines must be to start a picture, and to go on with it.
const LOOK_S: f64 = 10.0;
const LIKE_START: f32 = 0.35;
const LIKE_GOING: f32 = 0.15;
/// Mean |z|^2 / (mean |z|)^2 of a block: a steady tone 1, noise 1.27. A
/// picture starts with this many blocks of the last [`LOOK_S`] below it.
const CARRIER_SPREAD: f64 = 1.17;
const CARRIER_BLOCKS: usize = 70;
/// The picture's own clock is looked for this close to the phasing lines',
/// ppm.
const PHASING_PPM: f64 = 25.0;
/// Blocks (of 8 lines) before the clock error is taken as settled.
const SURE_BLOCKS: usize = 40;
/// The signal is weak when the picture's mean spread is above this.
const WEAK_SPREAD: f64 = 1.055;
/// A weak picture's points are means of at least this long, s.
const WEAK_POINT_S: f64 = 0.00045;
/// A sample whose power falls below this share of the average repeats the
/// frequency before it (the jumps of FM in a fade).
const CLICK_SHARE: f32 = 0.12;

/// How a picture started.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Start {
    /// Its start tone or phasing lines: whole from its first line.
    Start,
    /// Tuned in while it was being sent.
    Late,
}

impl Start {
    pub fn word(self) -> &'static str {
        match self {
            Start::Start => "start",
            Start::Late => "late",
        }
    }
}

/// What is known of a picture.
#[derive(Clone, Debug, PartialEq)]
pub struct FaxInfo {
    pub start: Start,
    pub lines: usize,
    /// The first point of each line is where the station's line starts.
    pub aligned: bool,
    /// The stop tone was heard.
    pub complete: bool,
    /// The signal is this much above its nominal frequency, Hz.
    pub tuning_hz: f64,
    /// The lines are this much longer than 0.5 s.
    pub clock_ppm: f64,
    pub weak: bool,
}

/// A finished picture: 8-bit grey, [`WIDTH`] points per line.
#[derive(Clone, Debug)]
pub struct FaxPicture {
    pub info: FaxInfo,
    pub grey: Vec<u8>,
}

#[derive(Clone, Debug)]
pub enum Event {
    /// A picture's first lines are there.
    Started(Start),
    /// Lines `first..last` are new, or to be drawn again.
    Lines { first: usize, last: usize },
    Ended(FaxPicture),
    /// The picture in progress was nothing (fewer than [`MIN_LINES`]).
    Dropped,
}

/// A picture in progress.
struct Rx {
    start: Start,
    /// Start of line 0 of the nominal grid of `blocks`, samples.
    origin: f64,
    blocks: Blocks,
    /// The line clock: grid line `pivot.0` starts at `pivot.1` samples
    /// whatever the clock error.
    pivot: (f64, f64),
    ppm: f64,
    /// Clock error expected before the picture's own measures, and how far
    /// from it they look.
    expected: (f64, f64),
    /// The last two measures agreed over [`SURE_BLOCKS`]: from then on they
    /// look only beside the last.
    settled: bool,
    next_measure: usize,
    /// Grid line of the picture's first line.
    skip: f64,
    aligned: bool,
    tuning_hz: f64,
    /// Late pictures: how often each frequency came.
    hist: Option<Box<[u32; 256]>>,
    /// Lines handed out.
    lines: usize,
    /// Last time it looked like a fax, samples.
    liked: f64,
    /// Carrier spread, summed over blocks.
    spread: (f64, u32),
}

impl Rx {
    fn new(start: Start, origin: f64, now: f64) -> Rx {
        Rx {
            start,
            origin,
            blocks: Blocks::default(),
            pivot: (0.0, origin),
            ppm: 0.0,
            expected: (0.0, WIDE_PPM),
            settled: false,
            next_measure: 0,
            skip: 0.0,
            aligned: false,
            tuning_hz: 0.0,
            hist: None,
            lines: 0,
            liked: now,
            spread: (0.0, 0),
        }
    }

    fn period(&self, p0: f64) -> f64 {
        p0 * (1.0 + self.ppm * 1e-6)
    }

    /// Start of the picture's line `i`, samples.
    fn line_at(&self, i: f64, p0: f64) -> f64 {
        self.pivot.1 + (self.skip + i - self.pivot.0) * self.period(p0)
    }

    fn add_spread(&mut self, s: f64) {
        self.spread.0 += s.min(1.27);
        self.spread.1 += 1;
    }

    fn weak(&self) -> bool {
        self.spread.1 > 0 && self.spread.0 / self.spread.1 as f64 > WEAK_SPREAD
    }

    /// The clock, the tuning error and the alignment measured again; true
    /// when the picture must be redrawn.
    fn measure(&mut self, p0: f64) -> bool {
        let state = |s: &Rx| (s.line_at(0.0, p0), s.line_at(s.lines as f64, p0), s.tuning_hz);
        let before = state(self);
        let step = self.blocks.step_ppm();
        let (centre, half) = if self.settled { (self.ppm, 4.0 * step) } else { self.expected };
        if let Some(c) = self.blocks.measure(centre, half, self.expected.0).filter(|c| c.sure) {
            self.settled |= self.blocks.len() >= SURE_BLOCKS && (c.ppm - self.ppm).abs() <= 2.0 * step;
            self.ppm = c.ppm;
        }
        if let Some(h) = &self.hist {
            if let Some(t) = tuning_from(h) {
                self.tuning_hz = t;
            }
            let code = |f: f64| (f + self.tuning_hz - detect::TAPE_LO) / detect::TAPE_STEP;
            if let Some(c) = self.blocks.pulse(self.ppm, code(BLACK_HZ), code(WHITE_HZ)) {
                self.aligned = true;
                self.skip = c / COLS as f64;
            }
        }
        let after = state(self);
        let point = p0 / WIDTH as f64;
        (before.0 - after.0).abs() > 0.4 * point || (before.1 - after.1).abs() > 0.4 * point || (before.2 - after.2).abs() > 3.0
    }
}

enum State {
    Waiting,
    /// The start tone, or phasing lines, were heard.
    Phasing(Phasing),
    Picture(Box<Rx>),
}

pub struct FaxDecoder {
    front: Front,
    rate: f64,
    /// Samples per line at exactly 0.5 s.
    p0: f64,
    buf: Vec<(f32, f32)>,
    tape: Tape,
    /// Average power (click filter) and the last frequency code.
    avg: f32,
    code: u8,
    /// Blocks of [`BLOCK_S`].
    block_len: usize,
    blocks: u64,
    /// Of the block being filled: samples, power, magnitude.
    fill: (usize, f64, f64),
    meter: ToneMeter,
    start_tone: ToneRun,
    stop_tone: ToneRun,
    /// Carrier spread of the blocks of the last [`WAIT_TAPE_S`].
    carrier: VecDeque<f32>,
    state: State,
    /// Nothing before this sample may start a picture.
    from: f64,
    peak: usize,
}

impl FaxDecoder {
    /// Real audio at `rate` (8 to 48 kS/s).
    pub fn new(rate: f64) -> FaxDecoder {
        Self::with_front(Front::with_band(rate, true, 0.0, &FAX_BAND))
    }

    /// Complex input in which the audio's [`CENTRE_HZ`] lies at `shift_hz`.
    pub fn new_iq(rate: f64, shift_hz: f64) -> FaxDecoder {
        Self::with_front(Front::with_band(rate, false, shift_hz, &FAX_BAND))
    }

    fn with_front(front: Front) -> FaxDecoder {
        let rate = front.output_rate();
        let block_len = (rate * BLOCK_S).round() as usize;
        FaxDecoder {
            front,
            rate,
            p0: rate * LINE_S,
            buf: Vec::new(),
            tape: Tape::default(),
            avg: 0.0,
            code: detect::code(CENTRE_HZ),
            block_len,
            blocks: 0,
            fill: (0, 0.0, 0.0),
            meter: ToneMeter::new(rate, block_len),
            start_tone: ToneRun::default(),
            stop_tone: ToneRun::default(),
            carrier: VecDeque::new(),
            state: State::Waiting,
            from: 0.0,
            peak: 0,
        }
    }

    /// Where the audio's [`CENTRE_HZ`] lies in the complex input from now on.
    pub fn set_shift(&mut self, shift_hz: f64) {
        self.front.set_shift(shift_hz);
    }

    pub fn process(&mut self, x: &[f32], ev: &mut Vec<Event>) {
        let mut buf = std::mem::take(&mut self.buf);
        buf.clear();
        self.front.process_real(x, &mut buf);
        self.take(&buf, ev);
        self.buf = buf;
    }

    pub fn process_iq(&mut self, x: &[Complex32], ev: &mut Vec<Event>) {
        let mut buf = std::mem::take(&mut self.buf);
        buf.clear();
        self.front.process_iq(x, &mut buf);
        self.take(&buf, ev);
        self.buf = buf;
    }

    /// End of the input: a picture in progress ends here.
    pub fn flush(&mut self, ev: &mut Vec<Event>) {
        let end = self.tape.end() as f64;
        self.finish(end, false, ev);
    }

    /// A picture or its phasing lines are arriving.
    pub fn receiving(&self) -> bool {
        !matches!(self.state, State::Waiting)
    }

    /// The picture in progress (its lines so far).
    pub fn live(&self) -> Option<FaxInfo> {
        match &self.state {
            State::Picture(rx) => Some(info(rx, rx.lines, false)),
            _ => None,
        }
    }

    /// Draws lines `first..last` of the picture in progress; `out` holds
    /// [`WIDTH`] bytes for each.
    pub fn draw(&self, first: usize, last: usize, out: &mut [u8]) {
        if let State::Picture(rx) = &self.state {
            self.draw_rx(rx, first, last, out);
        }
    }

    pub fn peak_heap_bytes(&self) -> usize {
        self.peak
    }

    fn heap_bytes(&self) -> usize {
        let s = match &self.state {
            State::Picture(rx) => rx.blocks.heap_bytes() + std::mem::size_of::<Rx>() + 1024,
            _ => 0,
        };
        self.front.heap_bytes() + self.buf.capacity() * 8 + self.tape.heap_bytes() + self.meter.heap_bytes() + self.carrier.capacity() * 4 + s
    }

    fn take(&mut self, buf: &[(f32, f32)], ev: &mut Vec<Event>) {
        for &(f, p) in buf {
            self.avg += (p - self.avg) * 0.01;
            if p >= CLICK_SHARE * self.avg {
                self.code = detect::code(f as f64);
            }
            self.tape.push(self.code);
            self.fill.0 += 1;
            self.fill.1 += p as f64;
            self.fill.2 += p.sqrt() as f64;
            if self.fill.0 == self.block_len {
                self.block(ev);
                self.fill = (0, 0.0, 0.0);
            }
        }
    }

    /// Time of block `b`'s first sample.
    fn block_at(&self, b: u64) -> f64 {
        (b * self.block_len as u64) as f64
    }

    /// 0.1 s more on the tape.
    fn block(&mut self, ev: &mut Vec<Event>) {
        let n = self.block_len as f64;
        let mag = self.fill.2 / n;
        let spread = if mag > 0.0 { self.fill.1 / n / (mag * mag) } else { 9.0 };
        let end = self.tape.end();
        let (t300, t450) = self.meter.look(self.tape.slice(end - self.block_len as u64, end));
        let b = self.blocks;
        self.blocks += 1;
        if self.carrier.len() == (WAIT_TAPE_S / BLOCK_S) as usize {
            self.carrier.pop_front();
        }
        self.carrier.push_back(spread as f32);
        match self.stop_tone.step(b, t450) {
            ToneStep::On(s) | ToneStep::Over(s, _) => {
                self.finish(self.block_at(s), true, ev);
                self.state = State::Waiting;
                self.from = end as f64;
            }
            ToneStep::Nothing => {}
        }
        match self.start_tone.step(b, t300) {
            ToneStep::On(s) => {
                self.finish(self.block_at(s), false, ev);
                self.state = State::Waiting;
                self.from = end as f64;
            }
            ToneStep::Over(_, e) => {
                self.from = self.block_at(e);
                self.state = State::Phasing(Phasing::new(self.from, true));
            }
            ToneStep::Nothing => {}
        }
        match &mut self.state {
            State::Waiting => {
                if self.blocks.is_multiple_of(10) {
                    self.look(ev);
                }
                if matches!(self.state, State::Waiting) {
                    let keep = (WAIT_TAPE_S * self.rate) as u64;
                    if end - self.tape.base() > keep + keep / 4 {
                        self.tape.drop_before(end - keep);
                    }
                }
            }
            State::Phasing(_) => {
                if self.blocks.is_multiple_of(5) {
                    self.phasing(ev);
                }
            }
            State::Picture(rx) => {
                rx.add_spread(spread);
                self.picture(ev);
            }
        }
        if self.blocks.is_multiple_of(10) {
            self.peak = self.peak.max(self.heap_bytes());
        }
    }

    /// The high-passed 2 ms means of `n` nominal lines from `t`.
    fn shape(&self, t: f64, n: usize) -> Vec<f32> {
        highpass(&bins(&self.tape, t, self.rate, n * BINS))
    }

    /// Waiting: do the last [`LOOK_S`] look like fax lines?
    fn look(&mut self, ev: &mut Vec<Event>) {
        let end = self.tape.end() as f64;
        let a = end - LOOK_S * self.rate;
        let bottom = self.from.max(self.tape.base() as f64);
        if a < bottom {
            return;
        }
        // A tone and not noise, most of the time.
        let last = self.carrier.iter().rev().take((LOOK_S / BLOCK_S) as usize);
        if last.filter(|&&s| (s as f64) < CARRIER_SPREAD).count() < CARRIER_BLOCKS {
            return;
        }
        if !structure(&self.shape(a, (LOOK_S / LINE_S) as usize), LIKE_START).is_fax(LIKE_START) {
            return;
        }
        // Phasing lines (their start tone was missed)?
        if let Some(ph) = Phasing::under_way(&self.tape, self.p0, self.rate) {
            self.state = State::Phasing(ph);
            self.phasing(ev);
            return;
        }
        // Back over what the tape holds while the lines stay alike; the
        // first lines of the stretch may still be from before the signal.
        let mut origin = a;
        let same = |t: f64| t >= bottom && alike(&self.shape(t, 1), &self.shape(t + self.p0, 1)) >= 0.2;
        if same(origin) {
            loop {
                // One line spoilt does not stop it.
                if same(origin - self.p0) {
                    origin -= self.p0;
                } else if same(origin - 2.0 * self.p0) {
                    origin -= 2.0 * self.p0;
                } else {
                    break;
                }
            }
        } else {
            for _ in 0..8 {
                origin += self.p0;
                if same(origin) {
                    break;
                }
            }
        }
        let mut rx = Rx::new(Start::Late, origin, end);
        rx.hist = Some(Box::new([0; 256]));
        self.begin(rx, ev);
    }

    fn begin(&mut self, mut rx: Rx, ev: &mut Vec<Event>) {
        self.tape.drop_before((rx.origin - 0.1 * self.rate).max(0.0) as u64);
        let since = ((self.tape.end() as f64 - rx.origin) / self.block_len as f64) as usize;
        for s in self.carrier.iter().rev().take(since) {
            rx.add_spread(*s as f64);
        }
        ev.push(Event::Started(rx.start));
        self.state = State::Picture(Box::new(rx));
        self.picture(ev);
    }

    /// Phasing lines: followed until they end, then the picture begins.
    fn phasing(&mut self, ev: &mut Vec<Event>) {
        let end = self.tape.end() as f64;
        let State::Phasing(ph) = &mut self.state else { return };
        if !ph.found() && !ph.search(&self.tape, end, self.p0, self.rate) {
            // Nothing after the start tone: anything else may follow.
            if (end - ph.from) / self.p0 > 30.0 {
                self.state = State::Waiting;
            }
            return;
        }
        let Some(over) = ph.follow(&self.tape, self.p0, self.rate) else {
            if ph.lost() {
                self.state = State::Waiting;
            }
            return;
        };
        if let Some((line, centre, ppm)) = ph.fit(self.p0) {
            // The pulse's centre to the line's start.
            let start = centre - PULSE_S / 2.0 * self.rate;
            let mut rx = Rx::new(Start::Start, start - line * self.p0 * (1.0 + ppm * 1e-6), end);
            rx.pivot = (line, start);
            rx.ppm = ppm;
            rx.expected = (ppm, PHASING_PPM);
            rx.skip = over as f64;
            rx.aligned = true;
            rx.tuning_hz = ph.tuning_hz().clamp(-MAX_TUNING_HZ, MAX_TUNING_HZ);
            self.begin(rx, ev);
        } else {
            self.state = State::Waiting;
        }
    }

    /// A picture in progress: new lines, the clock, whether it goes on.
    fn picture(&mut self, ev: &mut Vec<Event>) {
        let end = self.tape.end() as f64;
        let State::Picture(rx) = &mut self.state else { return };
        // The averaged lines of the clock measure.
        let span = BLOCK_LINES as f64 * self.p0;
        let mut row = [0u8; COLS];
        loop {
            let at = rx.origin + rx.blocks.len() as f64 * span;
            if at + span + 2.0 > end {
                break;
            }
            let w = self.p0 / COLS as f64;
            for (c, out) in row.iter_mut().enumerate() {
                let sum: f32 = (0..BLOCK_LINES)
                    .map(|l| {
                        let t = at + l as f64 * self.p0 + c as f64 * w;
                        self.tape.boxed(t, t + w)
                    })
                    .sum();
                *out = (sum / BLOCK_LINES as f32).round() as u8;
            }
            rx.blocks.push(&row);
            if let Some(h) = &mut rx.hist {
                for &c in self.tape.slice(at.max(0.0) as u64, (at + span) as u64) {
                    h[c as usize] += 1;
                }
            }
        }
        let mut again = false;
        if rx.blocks.len() >= rx.next_measure.max(2) {
            again = rx.measure(self.p0);
            rx.next_measure = (rx.blocks.len() + 1).max(rx.blocks.len() * 5 / 4);
        }
        let n = (((end - 2.0 - rx.line_at(0.0, self.p0)) / rx.period(self.p0)).floor().max(0.0) as usize).min(MAX_LINES);
        if again || n > rx.lines {
            let first = if again { 0 } else { rx.lines };
            rx.lines = n;
            if n > first {
                ev.push(Event::Lines { first, last: n });
            }
        }
        if n >= MAX_LINES {
            let at = rx.line_at(MAX_LINES as f64, self.p0);
            self.finish(at, false, ev);
            return;
        }
        // Still a fax signal?
        if self.blocks.is_multiple_of(10) {
            let liked = rx.liked;
            let a = end - LOOK_S * self.rate;
            if a >= self.tape.base() as f64 && structure(&self.shape(a, (LOOK_S / LINE_S) as usize), LIKE_GOING).is_fax(LIKE_GOING) {
                if let State::Picture(rx) = &mut self.state {
                    rx.liked = end;
                }
            } else if end - liked >= LOST_S * self.rate {
                self.finish(self.signal_end(), false, ev);
                self.from = end;
            }
        }
    }

    /// The end of a picture whose signal went: the last lines like each
    /// other, and up to 5 s more while the carrier lasted (a border drawn
    /// across is not like the lines before it).
    fn signal_end(&self) -> f64 {
        let at = self.last_alike();
        let first = self.blocks - self.carrier.len() as u64;
        let b = (at / self.block_len as f64) as u64;
        let more = (b..b + 50).take_while(|&k| k >= first && self.carrier.get((k - first) as usize).is_some_and(|&s| (s as f64) < CARRIER_SPREAD)).count();
        at + (more * self.block_len) as f64
    }

    /// The end of the last lines like each other.
    fn last_alike(&self) -> f64 {
        let State::Picture(rx) = &self.state else { return 0.0 };
        let line = |i: usize| self.shape(rx.line_at(i as f64, self.p0), 1);
        let mut i = rx.lines;
        let mut good = 0;
        while i >= 2 && rx.lines - i < 100 {
            if alike(&line(i - 1), &line(i - 2)) >= 0.35 {
                good += 1;
                if good == 2 {
                    return rx.line_at(i as f64 + 1.0, self.p0);
                }
            } else {
                good = 0;
            }
            i -= 1;
        }
        rx.line_at(i as f64, self.p0)
    }

    /// The picture in progress, if any, ends at `at`.
    fn finish(&mut self, at: f64, complete: bool, ev: &mut Vec<Event>) {
        if !matches!(self.state, State::Picture(_)) {
            return;
        }
        let State::Picture(mut rx) = std::mem::replace(&mut self.state, State::Waiting) else { return };
        rx.measure(self.p0);
        // Whole lines; one that lacks less than a third (the tone's first
        // block is known to 0.1 s) is whole.
        let n = ((at - rx.line_at(0.0, self.p0)) / rx.period(self.p0) + 0.33).floor().clamp(0.0, MAX_LINES as f64) as usize;
        self.from = at;
        if n < MIN_LINES {
            ev.push(Event::Dropped);
            return;
        }
        let mut grey = vec![0u8; n * WIDTH];
        self.peak = self.peak.max(self.heap_bytes() + rx.blocks.heap_bytes() + grey.capacity());
        self.draw_rx(&rx, 0, n, &mut grey);
        ev.push(Event::Ended(FaxPicture { info: info(&rx, n, complete), grey }));
        // The next one is looked for from here.
        let keep = (at.max(0.0) as u64).max(self.tape.end().saturating_sub((WAIT_TAPE_S * self.rate) as u64));
        self.tape.drop_before(keep);
    }

    fn draw_rx(&self, rx: &Rx, first: usize, last: usize, out: &mut [u8]) {
        let step = rx.period(self.p0) / WIDTH as f64;
        let half = if rx.weak() { step.max(WEAK_POINT_S * self.rate) } else { step } / 2.0;
        let scale = (255.0 * detect::TAPE_STEP / SPAN_HZ) as f32;
        let zero = (255.0 * (hz(0.0) - BLACK_HZ - rx.tuning_hz) / SPAN_HZ) as f32;
        for (i, row) in (first..last).zip(out.as_chunks_mut::<WIDTH>().0) {
            let t0 = rx.line_at(i as f64, self.p0) + 0.5 * step;
            for (x, v) in row.iter_mut().enumerate() {
                let t = t0 + x as f64 * step;
                *v = (self.tape.boxed(t - half, t + half) * scale + zero).round().clamp(0.0, 255.0) as u8;
            }
        }
    }
}

fn info(rx: &Rx, lines: usize, complete: bool) -> FaxInfo {
    FaxInfo { start: rx.start, lines, aligned: rx.aligned, complete, tuning_hz: rx.tuning_hz, clock_ppm: rx.ppm, weak: rx.weak() }
}
