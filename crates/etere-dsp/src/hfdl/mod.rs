//! HFDL, the aircraft data link on short wave (receive only): every
//! channel of a slice of the band at the same time.
//!
//! Format: ICAO AMCP/5 (1998), appendix C to the report on agenda item 1
//! (SARPs appendix) and appendix D (technical manual). USB, sub-carrier
//! 1440 Hz above the dial, 1800 symbols/s of 2, 4 or 8-PSK, bursts in slots
//! of 32/13 s.
//!
//! [`HfdlReceiver`] takes the slice and the list of channels; [`front`]
//! splits it, [`sync`] finds the bursts, [`burst`] decodes them, [`pdu`]
//! reads the octets, [`track`] turns them into what a person reads.
//! Only what passes the frame checks comes out.

mod burst;
mod codec;
mod front;
pub mod pdu;
pub mod stations;
mod sync;
pub mod track;

#[cfg(test)]
mod synth;
#[cfg(test)]
mod tests;

use burst::{BurstDecoder, AFTER, BEFORE};
use codec::{PREKEY, SYMBOL_RATE};
use front::{Bank, Tap, CHANNEL_RATE};
use num_complex::Complex32;
use pdu::Pdu;
use sync::{Found, Sync};

/// Sub-carrier above the dial, Hz.
pub const SUBCARRIER_HZ: f64 = 1_440.0;

/// A burst with valid checks.
#[derive(Clone, Debug)]
pub struct Burst {
    /// Dial frequency of its channel, Hz.
    pub channel_hz: f64,
    /// Start of the burst (its tone before the preamble), s of the slice.
    pub time_s: f64,
    /// Bits per second; slots (1 or 2).
    pub rate: u32,
    pub slots: u8,
    /// Tuning error, Hz.
    pub offset_hz: f64,
    /// S/N in 3 kHz, dB.
    pub snr_db: f64,
    /// Header, units and checks; no flush field.
    pub octets: Vec<u8>,
    pub pdu: Pdu,
}

/// Counts and costs.
#[derive(Clone, Copy, Debug, Default)]
pub struct Stats {
    /// Preambles found; bursts decoded; those with some unit damaged.
    pub found: u64,
    pub decoded: u64,
    pub damaged: u64,
    /// Passes of the burst decoder, all bursts.
    pub passes: u64,
    /// Time of the longest burst decoding, s, and of all of them.
    pub worst_s: f64,
    pub burst_s: f64,
}

struct Channel {
    dial_hz: f64,
    tap: Tap,
    /// Samples (two per symbol); `z[0]` is sample `base`.
    z: Vec<Complex32>,
    base: u64,
    sync: Sync,
    wait: Vec<Found>,
    /// Slice time of the channel's sample 0, s.
    t0: f64,
}

/// Samples before a preamble that a burst's decoding needs.
const LEAD: u64 = BEFORE as u64;
/// Slice samples between two burst decodings, s: when many bursts end
/// together the others wait their turn, and no call takes long.
const TURN_S: f64 = 0.03;
/// The channel's buffer is moved down when this much of it is spent.
const SPENT: usize = 1800;

pub struct HfdlReceiver {
    rate: f64,
    centre_hz: f64,
    bank: Bank,
    channels: Vec<Channel>,
    dec: BurstDecoder,
    /// Slice samples taken.
    fed: u64,
    pub stats: Stats,
    peak_work: usize,
    /// Signal since the last burst's turn, s.
    turn: f64,
}

impl HfdlReceiver {
    /// `rate` of the slice, the frequency at its 0 Hz, the channels' dial
    /// frequencies (Hz).
    pub fn new(rate: f64, centre_hz: f64, channels: &[f64]) -> HfdlReceiver {
        let mut r = HfdlReceiver { rate, centre_hz, bank: Bank::new(rate), channels: Vec::new(), dec: BurstDecoder::default(), fed: 0, stats: Stats::default(), peak_work: 0, turn: 0.0 };
        r.set_channels(channels);
        r
    }

    pub fn rate(&self) -> f64 {
        self.rate
    }

    pub fn centre_hz(&self) -> f64 {
        self.centre_hz
    }

    pub fn channels(&self) -> impl Iterator<Item = f64> + '_ {
        self.channels.iter().map(|c| c.dial_hz)
    }

    /// Another list of channels: those already there go on undisturbed.
    pub fn set_channels(&mut self, channels: &[f64]) {
        self.channels.retain(|c| channels.iter().any(|&d| (d - c.dial_hz).abs() < 0.5));
        for &d in channels {
            if self.channels.iter().all(|c| (d - c.dial_hz).abs() >= 0.5) {
                let tap = self.bank.tap(d + SUBCARRIER_HZ - self.centre_hz);
                let t0 = self.fed as f64 / self.rate - self.bank.delay_s();
                self.channels.push(Channel { dial_hz: d, tap, z: Vec::new(), base: 0, sync: Sync::new(0), wait: Vec::new(), t0 });
            }
        }
        self.channels.sort_by(|a, b| a.dial_hz.total_cmp(&b.dial_hz));
    }

    /// Slice samples in, decoded bursts out: at most one for every
    /// [`TURN_S`] of signal, the longest complete first.
    pub fn process(&mut self, x: &[Complex32], out: &mut Vec<Burst>) {
        let HfdlReceiver { bank, channels, dec, stats, peak_work, turn, .. } = self;
        let hop_s = bank.hop_s();
        bank.process(x, |bank| {
            for c in channels.iter_mut() {
                bank.pull(&mut c.tap, &mut c.z);
                let before = c.wait.len();
                c.sync.process(&c.z, c.base, &mut c.wait);
                stats.found += (c.wait.len() - before) as u64;
            }
            *turn += hop_s;
            if *turn >= TURN_S {
                *turn = 0.0;
                decode_next(channels, dec, stats, peak_work, out);
            }
            for c in channels.iter_mut() {
                c.trim();
            }
        });
        self.fed += x.len() as u64;
    }

    /// End of the signal: the bursts that wait their turn.
    pub fn flush(&mut self, out: &mut Vec<Burst>) {
        while decode_next(&mut self.channels, &mut self.dec, &mut self.stats, &mut self.peak_work, out) {}
    }

    /// Heap of the receiver, bytes, with the largest burst decoded so far.
    pub fn memory_bytes(&self) -> usize {
        self.bank.heap_bytes() + self.dec.heap_bytes() + self.peak_work + self.channels.iter().map(|c| 8 * c.z.capacity() + c.tap.heap_bytes()).sum::<usize>()
    }
}

/// Decodes the burst that has been complete for longest; false when there is
/// none.
fn decode_next(channels: &mut [Channel], dec: &mut BurstDecoder, stats: &mut Stats, peak: &mut usize, out: &mut Vec<Burst>) -> bool {
    let next = channels.iter().enumerate().filter_map(|(i, c)| c.ready().map(|(k, late)| (late, i, k))).max();
    let Some((_, i, k)) = next else { return false };
    let c = &mut channels[i];
    let f = c.wait.remove(k);
    let Some(from) = f.at.checked_sub(LEAD + c.base).map(|s| s as usize) else { return true };
    let t = std::time::Instant::now();
    let d = dec.decode(&c.z[from..], f.format, f.offset, f.share);
    dec.release();
    let s = t.elapsed().as_secs_f64();
    stats.burst_s += s;
    stats.worst_s = stats.worst_s.max(s);
    stats.passes += d.passes as u64;
    *peak = (*peak).max(BurstDecoder::work_bytes(f.format));
    let Some(pdu) = Pdu::parse(&d.octets) else { return true };
    stats.decoded += 1;
    stats.damaged += !d.complete as u64;
    // Anything else found inside this burst was not a preamble.
    let end = f.at + 2 * f.format.symbols() as u64;
    c.wait.retain(|w| w.at < f.at || w.at >= end);
    out.push(Burst {
        channel_hz: c.dial_hz,
        time_s: c.t0 + f.at as f64 / CHANNEL_RATE - PREKEY as f64 / SYMBOL_RATE,
        rate: f.format.rate,
        slots: f.format.slots,
        offset_hz: d.offset,
        snr_db: d.snr_db,
        octets: d.octets,
        pdu,
    });
    true
}

impl Channel {
    /// A burst whose samples are all in: its place in the list, and how
    /// many samples came after it.
    fn ready(&self) -> Option<(usize, u64)> {
        let have = self.base + self.z.len() as u64;
        let late = |f: &Found| have.checked_sub(f.at + (2 * f.format.symbols() + AFTER) as u64);
        self.wait.iter().enumerate().filter_map(|(i, f)| late(f).map(|l| (i, l))).max_by_key(|x| x.1)
    }

    /// Lets go of what nobody needs any more.
    fn trim(&mut self) {
        let keep = self.wait.iter().map(|w| w.at).chain([self.sync.keep_from()]).min().unwrap_or(0).saturating_sub(LEAD + 16).max(self.base);
        let n = (keep - self.base) as usize;
        if n >= SPENT {
            self.z.drain(..n.min(self.z.len()));
            self.base = keep;
        }
    }
}
