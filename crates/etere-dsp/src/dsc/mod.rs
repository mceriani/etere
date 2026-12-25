//! DSC, the digital selective calls of ships and coast stations on short wave
//! (ITU-R M.493-16, frequencies of M.541-11 annex 7): 100 Bd, two tones 170 Hz
//! apart, characters of ten bits sent twice, an error check at the end.
//!
//! [`DscReceiver`] takes the band around the dial and reads every channel
//! asked for at the same time: one shift and decimation for all, then a
//! narrow filter each ([`rx`]). A call comes out only with a good error check
//! and enough evidence besides ([`judge`]): seven bits of check are few.
//!
//! The expansion sequence that may follow a distress call (M.821) is not
//! read: a call ends with its error check, the next needs its own phasing.

pub mod call;
pub mod mid;
pub mod rx;
pub mod synth;
#[cfg(test)]
mod tests;

use num_complex::Complex32;
use std::f64::consts::PI;

use crate::data::{Check, DataDecoder, DataEvent, DataStats, DataSystem, Message};
use crate::ddc::Decim;
pub use call::{alert_of, Alert, Call};
use rx::{Candidate, Channel, Char, Read, MAX_CHARS};

/// Input rate the decoder is designed for, Hz (the digital channel's; any
/// rate from about 10 kHz is fine).
pub const CHANNEL_RATE: f64 = 72_000.0;
/// A published (assigned) frequency is this far above the dial in USB.
pub const AUDIO_HZ: f64 = 1700.0;

/// Published frequencies below 30 MHz, in units of 100 Hz (M.541-11 annex 7):
/// distress and safety, ship and coast stations.
const PUBLISHED: [u32; 56] = [
    21_770, 21_875, 21_895, //
    42_075, 42_080, 42_085, 42_090, 42_195, 42_200, 42_205, //
    63_120, 63_125, 63_130, 63_135, 63_310, 63_315, 63_320, //
    84_145, 84_150, 84_155, 84_160, 84_365, 84_370, 84_375, //
    125_770, 125_775, 125_780, 125_785, 126_570, 126_575, 126_580, //
    168_045, 168_050, 168_055, 168_060, 169_030, 169_035, 169_040, //
    188_985, 188_990, 188_995, 197_035, 197_040, 197_045, //
    223_745, 223_750, 223_755, 224_440, 224_445, 224_450, //
    252_085, 252_090, 252_095, 261_210, 261_215, 261_220,
];

/// A published frequency from this far below the dial to this far above it is
/// listened to.
const BELOW_HZ: f64 = 300.0;
const ABOVE_HZ: f64 = 3000.0;
/// With one of them there, the ones just above are read too: 6310.3 kHz
/// covers the whole group from 6312 to 6313.5.
const ABOVE_MORE_HZ: f64 = 3200.0;

fn published(from: f64, to: f64) -> impl Iterator<Item = f64> {
    PUBLISHED.iter().map(|&f| f as f64 * 100.0).filter(move |f| (from - 0.5..=to + 0.5).contains(f))
}

/// A dial (USB) where Automatic listens to DSC alone.
pub fn dial(tuned_hz: f64) -> bool {
    published(tuned_hz - BELOW_HZ, tuned_hz + ABOVE_HZ).next().is_some()
}

/// The channels read with the dial at `tuned_hz`: the published ones there,
/// or the one 1.7 kHz above (in LSB below) the dial.
pub fn channels(tuned_hz: f64, lsb: bool) -> Vec<f64> {
    if lsb {
        return vec![tuned_hz - AUDIO_HZ];
    }
    if dial(tuned_hz) {
        published(tuned_hz - BELOW_HZ, tuned_hz + ABOVE_MORE_HZ).collect()
    } else {
        vec![tuned_hz + AUDIO_HZ]
    }
}

/// Phasing characters (of 14) that must read right by themselves.
const PHASING_MIN: usize = 5;
/// Phasing characters that make an unread call count as one.
const PHASING_CALL: usize = 8;
/// Sum of the doubts of all characters that a call may have.
const DOUBT_MAX: f32 = 0.3;
/// The same for a call whose layout is not a known one.
const DOUBT_ODD: f32 = 0.02;
/// A character read as a whole that its single bits contradict by more than
/// this is not believed. A carrier a few hertz off (fading misleads its
/// measure) turns the same character into the same wrong one everywhere, and
/// an even number of equal errors passes the check.
const AGAINST: f32 = 10.0;
/// The same call on the channel beside, this much stronger: a leak.
const LEAK: f32 = 10.0;

/// The call of a candidate, as far as it arrived: its symbols.
fn judge(c: &Candidate, freq_hz: f64) -> Option<Call> {
    [Read::Whole, Read::Bits].into_iter().find_map(|r| {
        if c.chars() < 12 || c.phasing_right(r) < PHASING_MIN {
            return None;
        }
        let s = c.read(c.chars(), r);
        let format = s[0].value;
        if s[1].value != format || !call::is_format(format) || !c.copy_says(0, format, r) || !c.copy_says(1, format, r) {
            return None;
        }
        // `end`: message character of the end character (the format is there
        // twice, the check counts it once).
        (8..s.len() - 1).find_map(|end| {
            let v = s[end].value;
            if !call::is_end(v) || s[1..=end].iter().fold(0, |a, c| a ^ c.value) != s[end + 1].value {
                return None;
            }
            let again = c.end_again(end + 1, r)?;
            let doubt: f32 = s[..=end + 1].iter().map(|c: &Char| c.doubt).sum();
            if s[..=end + 1].iter().any(|c| c.against > AGAINST) {
                return None;
            }
            if doubt > DOUBT_MAX || (again.value != v && doubt > DOUBT_ODD) {
                return None;
            }
            let symbols: Vec<u8> = s[1..=end].iter().map(|c| c.value).collect();
            let call = Call::new(freq_hz, &symbols, c.off_hz, c.level().1)?;
            (call.known() || (doubt <= DOUBT_ODD && again.value == v)).then_some(call)
        })
    })
}

struct Part {
    freq_hz: f64,
    /// Shift from the common centre: phase in cycles, and per sample.
    phase: f64,
    step: f64,
    rx: Channel,
    /// Time of the receiver when the channel started, s.
    t0: f64,
    last: Option<Done>,
}

/// The last call out of a channel: its time (receiver's), symbols, power.
struct Done {
    start: f64,
    end: f64,
    symbols: Vec<u8>,
    power: f32,
}

/// All the channels around a dial.
pub struct DscReceiver {
    rate: f64,
    lsb: bool,
    tuned_hz: f64,
    centre_hz: f64,
    phase: f64,
    decim: Decim,
    mixed: Vec<Complex32>,
    band: Vec<Complex32>,
    moved: Vec<Complex32>,
    parts: Vec<Part>,
    /// Seconds given so far.
    t: f64,
    stats: DataStats,
}

/// Rate of the band common to all the channels, at least.
const BAND_RATE: f64 = 8000.0;

/// Multiplies by exp(-j 2 pi (phase + step n)); the phase goes on.
fn shift(x: &[Complex32], phase: &mut f64, step: f64, out: &mut Vec<Complex32>) {
    out.clear();
    let w = |cycles: f64| {
        let (s, c) = (-2.0 * PI * cycles).sin_cos();
        Complex32::new(c as f32, s as f32)
    };
    // The rotator is made anew every 64 samples.
    let turn = w(step);
    for c in x.chunks(64) {
        let mut r = w(*phase);
        for v in c {
            out.push(v * r);
            r *= turn;
        }
        *phase = (*phase + step * c.len() as f64).fract();
    }
}

impl DscReceiver {
    /// Samples at `rate` centred on the dial.
    pub fn new(rate: f64, tuned_hz: f64, lsb: bool) -> DscReceiver {
        let mut r = DscReceiver {
            rate,
            lsb,
            tuned_hz,
            centre_hz: tuned_hz,
            phase: 0.0,
            decim: Decim::new(rate, BAND_RATE),
            mixed: Vec::new(),
            band: Vec::new(),
            moved: Vec::new(),
            parts: Vec::new(),
            t: 0.0,
            stats: DataStats::default(),
        };
        r.arrange();
        r
    }

    /// The dial moved: the channels still there go on, calls in progress
    /// included.
    pub fn retune(&mut self, tuned_hz: f64) {
        if tuned_hz != self.tuned_hz {
            self.tuned_hz = tuned_hz;
            self.arrange();
        }
    }

    fn arrange(&mut self) {
        let list = channels(self.tuned_hz, self.lsb);
        self.centre_hz = (list[0] + list[list.len() - 1]) / 2.0;
        let rate = self.decim.output_rate();
        let mut old = std::mem::take(&mut self.parts);
        for freq_hz in list {
            let step = (freq_hz - self.centre_hz) / rate;
            self.parts.push(match old.iter().position(|p| p.freq_hz == freq_hz) {
                Some(k) => Part { step, ..old.swap_remove(k) },
                None => Part { freq_hz, phase: 0.0, step, rx: Channel::new(rate), t0: self.t, last: None },
            });
        }
    }

    /// The channels being read, Hz.
    pub fn channels(&self) -> impl Iterator<Item = f64> + '_ {
        self.parts.iter().map(|p| p.freq_hz)
    }

    /// Calls (and, as failed events, calls that could not be read).
    pub fn receive(&mut self, x: &[Complex32], out: &mut Vec<DataEvent>) {
        // In pieces: a long block does not grow the buffers.
        for x in x.chunks(16_384) {
            shift(x, &mut self.phase, (self.centre_hz - self.tuned_hz) / self.rate, &mut self.mixed);
            self.band.clear();
            self.decim.process(&self.mixed, &mut self.band);
            for p in &mut self.parts {
                shift(&self.band, &mut p.phase, p.step, &mut self.moved);
                p.rx.process(&self.moved);
            }
            self.t += x.len() as f64 / self.rate;
            for k in 0..self.parts.len() {
                self.read(k, false, out);
            }
        }
    }

    /// The candidates of channel `k`; `last`: nothing more will come.
    fn read(&mut self, k: usize, last: bool, out: &mut Vec<DataEvent>) {
        let mut i = 0;
        while i < self.parts[k].rx.calls.len() {
            let p = &self.parts[k];
            let c = &p.rx.calls[i];
            let start = p.t0 + p.rx.time(c.start);
            if p.last.as_ref().is_some_and(|l| start >= l.start - 0.5 && start < l.end) {
                // Inside a call already read.
                self.parts[k].rx.calls.remove(i);
                continue;
            }
            if let Some(call) = c.fresh().then(|| judge(c, p.freq_hz)).flatten() {
                let power = c.level().0;
                if !self.leaked(k, start, power, &call.symbols) {
                    self.stats.bursts += 1;
                    self.stats.valid += 1;
                    let text = call.text();
                    out.push(DataEvent { time: start, system: DataSystem::Dsc, check: Check::Valid { corrected: 0 }, message: Message::Dsc(Box::new(call.clone())), text });
                }
                let p = &mut self.parts[k];
                // Format to check, then the end of the second copies.
                // Another call may start there at once (a distress call is
                // sent several times in a row).
                let end = start + (2 * (call.symbols.len() + 2) + 16) as f64 / 10.0 - 0.3;
                p.last = Some(Done { start, end, symbols: call.symbols, power });
                p.rx.calls.remove(i);
                continue;
            }
            if last || c.chars() >= MAX_CHARS {
                if c.phasing_right(Read::Whole).max(c.phasing_right(Read::Bits)) >= PHASING_CALL {
                    self.stats.bursts += 1;
                    self.stats.failed += 1;
                    let text = format!("DSC {}: call not decoded", call::khz_text(p.freq_hz));
                    out.push(DataEvent { time: start, system: DataSystem::Dsc, check: Check::Failed, message: Message::Undecoded { reason: "no valid error check".into(), detail: String::new() }, text });
                }
                self.parts[k].rx.calls.remove(i);
                continue;
            }
            self.parts[k].rx.calls[i].seen();
            i += 1;
        }
    }

    /// The same call, much stronger, is on another channel at this moment.
    fn leaked(&self, k: usize, start: f64, power: f32, symbols: &[u8]) -> bool {
        self.parts.iter().enumerate().filter(|x| x.0 != k).any(|(_, p)| {
            p.last.as_ref().is_some_and(|l| (l.start - start).abs() < 0.05 && l.power > LEAK * power && l.symbols == symbols)
                || p.rx.calls.iter().any(|c| {
                    (p.t0 + p.rx.time(c.start) - start).abs() < 0.05
                        && c.level().0 > LEAK * power
                        && c.read(c.chars().min(symbols.len() + 1), Read::Whole).iter().skip(1).zip(symbols).all(|(a, b)| a.value == *b)
                })
        })
    }

    pub fn heap_bytes(&self) -> usize {
        self.parts.iter().map(|p| p.rx.heap_bytes()).sum::<usize>() + (self.mixed.capacity() + self.band.capacity() + self.moved.capacity()) * 8
    }
}

/// The line for the scripts: `#dsc;<t>;<kHz>;<symbols>`, `t` the start of the
/// phasing sequence.
pub fn machine_line(t: f64, c: &Call) -> String {
    let s: Vec<String> = c.symbols.iter().map(|v| v.to_string()).collect();
    format!("#dsc;{t:.2};{};{}", c.freq_hz / 1e3, s.join(","))
}

impl DataDecoder for DscReceiver {
    fn system(&self) -> DataSystem {
        DataSystem::Dsc
    }

    fn sample_rate(&self) -> f64 {
        self.rate
    }

    fn process(&mut self, x: &[Complex32], out: &mut Vec<DataEvent>) {
        self.receive(x, out);
    }

    fn finish(&mut self, out: &mut Vec<DataEvent>) {
        // The filters still hold the last characters.
        let rest = vec![Complex32::new(0.0, 0.0); (0.2 * self.rate) as usize];
        self.receive(&rest, out);
        for k in 0..self.parts.len() {
            self.read(k, true, out);
        }
    }

    fn stats(&self) -> DataStats {
        self.stats
    }
}
