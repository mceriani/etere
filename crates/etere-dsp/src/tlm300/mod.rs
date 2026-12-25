//! Telemetry at 300 baud on FM voice channels.
//!
//! A polled telemetry network sends bursts of audio FSK with the Bell 103
//! tone pairs (mark 1270 / space 1070 Hz and mark 2225 / space 2025 Hz),
//! asynchronous characters 8N1, least significant bit first. Each burst
//! begins with a steady mark tone; a transmitter often sends the same frame
//! twice, once in each pair. Frame:
//!
//! ```text
//! start  length  address(2)  command/status  data...  checksum  end
//! 0x16   N       ..  ..      ..              ..       ..        0x03
//! 0x01   N       ..  ..      ..              ..       ..        0x04
//! ```
//!
//! N counts the octets after the length octet (checksum and end included);
//! the checksum makes length + ... + checksum = 0xFF modulo 256. Frames
//! whose length octet has bit 7 set never pass it: they are counted as
//! "non decodificato" (nothing declares encryption).
//!
//! [`Tlm300`] takes the FM discriminator audio of a channel (Hz of
//! deviation, the voice branch of [`crate::tones::ToneFrontEnd`]): a cheap
//! gate (four Goertzel bins per 20 ms block) watches for the steady mark
//! tone and only then runs the two demodulators (non-coherent mark / space
//! filters one bit long), the character recovery and the framing.
//! [`TlmDecoder`] wraps it behind [`DataDecoder`] for complex channel
//! samples (front end included).

pub mod synth;

use crate::data::{Check, DataDecoder, DataEvent, DataStats, DataSystem, Message};
use crate::tones::{ToneFrontEnd, ToneSamples};
use num_complex::Complex32;
use std::f64::consts::PI;

/// Character rate, Bd.
pub const BAUD: f64 = 300.0;
/// Channel rate [`TlmDecoder`] is designed for (the live channel's rate).
pub const CHANNEL_RATE: f64 = crate::digital::WORK_RATE;
/// Gate block, s.
const GATE_BLOCK_S: f64 = 0.020;
/// A block is "steady mark" when one mark bin holds this fraction of the
/// block's audio power (a clean 2225 Hz mark measures 0.45-0.5 on a real
/// channel, noise 0.01-0.03 per bin)...
const OPEN_FRACTION: f32 = 0.3;
/// ...and the demodulators start after this many such blocks in a row
/// (100 ms: most bursts begin with ~0.6 s of mark, some answers with only
/// ~0.13 s; a 5-tone call's tone on a mark frequency, ZVEI 1270 Hz, lasts
/// 70 ms).
const OPEN_BLOCKS: u32 = 5;
/// While running, a block is "FSK" when the two bins of a pair hold this
/// fraction of the audio power...
const KEEP_FRACTION: f32 = 0.12;
/// ...and the demodulators stop after this many blocks without (300 ms).
const CLOSE_BLOCKS: u32 = 15;
/// A frame heard in the other pair within this long (between the starts of
/// the two copies) is the same message, s. The second copy is sent about
/// 1.6 s after the first.
pub const MERGE_S: f64 = 2.5;
/// Characters further apart than this are not in the same frame, s.
const CHAR_GAP_S: f64 = 0.2;
/// Length octet range (bit 7 masked): address, command, checksum, end at
/// least; 40 at most.
const MIN_LEN: usize = 5;
const MAX_LEN: usize = 40;
/// Characters kept for the framing.
const KEEP_CHARS: usize = MAX_LEN + 8;
/// A bit is "weak" when decided with less than this margin
/// (|mark - space| / (mark + space) of the bit-long filters' powers)...
const WEAK_MARGIN: f32 = 0.2;
/// ...and a frame with more weak bits than this is dropped even when its
/// checksum holds (noise that happens to pass the 8-bit sum).
const MAX_WEAK_BITS: u32 = 6;

/// The two Bell 103 tone pairs.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Pair {
    /// Mark 1270 Hz, space 1070 Hz ("originate").
    Low,
    /// Mark 2225 Hz, space 2025 Hz ("answer").
    High,
}

impl Pair {
    pub const BOTH: [Pair; 2] = [Pair::Low, Pair::High];

    pub fn mark_hz(self) -> f64 {
        match self {
            Pair::Low => 1270.0,
            Pair::High => 2225.0,
        }
    }

    pub fn space_hz(self) -> f64 {
        match self {
            Pair::Low => 1070.0,
            Pair::High => 2025.0,
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            Pair::Low => "1070/1270 Hz",
            Pair::High => "2025/2225 Hz",
        }
    }

    pub fn index(self) -> usize {
        match self {
            Pair::Low => 0,
            Pair::High => 1,
        }
    }

    fn other(self) -> Pair {
        match self {
            Pair::Low => Pair::High,
            Pair::High => Pair::Low,
        }
    }
}

/// A frame read with a valid checksum.
#[derive(Clone, Debug, PartialEq)]
pub struct TlmMessage {
    /// Start of the first copy's start octet, s from the start of the stream.
    pub time: f64,
    /// Pair of the first copy.
    pub pair: Pair,
    /// 2 when the same frame was heard in the other pair too.
    pub copies: u8,
    /// The whole frame, start to end octet.
    pub octets: Vec<u8>,
}

impl TlmMessage {
    pub fn start(&self) -> u8 {
        self.octets[0]
    }
    pub fn address(&self) -> [u8; 2] {
        [self.octets[2], self.octets[3]]
    }
    pub fn command(&self) -> u8 {
        self.octets[4]
    }
    /// Octets between the command / status octet and the checksum.
    pub fn data(&self) -> &[u8] {
        &self.octets[5..self.octets.len() - 2]
    }
    pub fn checksum(&self) -> u8 {
        self.octets[self.octets.len() - 2]
    }
    /// "SYN…ETX" (0x16 ... 0x03) or "SOH…EOT" (0x01 ... 0x04).
    pub fn start_kind(&self) -> &'static str {
        if self.start() == 0x16 {
            "SYN…ETX"
        } else {
            "SOH…EOT"
        }
    }

    /// "006D".
    pub fn address_hex(&self) -> String {
        let a = self.address();
        format!("{:02X}{:02X}", a[0], a[1])
    }

    /// "7C 10", or "-" without data.
    pub fn data_hex(&self) -> String {
        if self.data().is_empty() {
            "-".to_string()
        } else {
            self.data().iter().map(|b| format!("{b:02X}")).collect::<Vec<_>>().join(" ")
        }
    }

    /// Where it was heard: "2025/2225 Hz" or "2025/2225 e 1070/1270 Hz (×2)".
    pub fn pairs_text(&self) -> String {
        if self.copies >= 2 {
            format!("{} e {} (×2)", self.pair.label().trim_end_matches(" Hz"), self.pair.other().label())
        } else {
            self.pair.label().to_string()
        }
    }

    /// One line in Italian (without the system name).
    pub fn text(&self) -> String {
        format!(
            "address {} · command/status {:02X} · data {} · {} · valid checksum · {}",
            self.address_hex(),
            self.command(),
            self.data_hex(),
            self.start_kind(),
            self.pairs_text()
        )
    }
}

/// What the decoder reports.
#[derive(Clone, Debug, PartialEq)]
pub enum TlmEvent {
    /// A frame with a valid checksum (both copies merged).
    Message(TlmMessage),
    /// A frame with the right start / end octets whose length octet has
    /// bit 7 set: "non decodificato" (content never shown).
    Undecoded { time: f64, pair: Pair, length_octet: u8 },
}

impl TlmEvent {
    pub fn time(&self) -> f64 {
        match self {
            TlmEvent::Message(m) => m.time,
            TlmEvent::Undecoded { time, .. } => *time,
        }
    }
}

/// Running counts.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct TlmStats {
    /// Frames with a valid checksum per pair (before merging), Low / High.
    pub frames: [u64; 2],
    /// Messages reported (a frame heard in both pairs is one).
    pub messages: u64,
    /// Messages heard in both pairs.
    pub merged: u64,
    /// Frames with bit 7 set in the length octet (not decoded).
    pub undecoded: u64,
    /// Frames with the right start, length and end octets whose checksum
    /// failed (or with a character badly framed / decided): dropped.
    pub dropped: u64,
    /// Characters recovered.
    pub chars: u64,
    /// Times the demodulators were started by the gate.
    pub bursts: u64,
    /// Audio time the demodulators ran, s.
    pub demod_s: f64,
}

/// Goertzel bin on blocks.
struct Goertzel {
    coeff: f32,
    s1: f32,
    s2: f32,
}

impl Goertzel {
    fn new(f: f64, rate: f64) -> Self {
        Goertzel { coeff: (2.0 * (2.0 * PI * f / rate).cos()) as f32, s1: 0.0, s2: 0.0 }
    }

    #[inline]
    fn push(&mut self, x: f32) {
        let s = x + self.coeff * self.s1 - self.s2;
        self.s2 = self.s1;
        self.s1 = s;
    }

    /// |X|^2 of the block, and reset.
    fn take(&mut self) -> f32 {
        let p = self.s1 * self.s1 + self.s2 * self.s2 - self.coeff * self.s1 * self.s2;
        self.s1 = 0.0;
        self.s2 = 0.0;
        p.max(0.0)
    }
}

/// The gate's measure on [`GATE_BLOCK_S`] blocks of discriminator audio: the
/// fraction of the block's power in the four tone bins. Shared by the
/// decoder's gate and [`hint`].
struct Gate {
    /// DC blocker state.
    dc_x: f32,
    dc_y: f32,
    dc_a: f32,
    block: usize,
    in_block: usize,
    bins: [Goertzel; 4],
    sx: f64,
    sxx: f64,
}

/// One block's fractions: low mark, low space, high mark, high space.
#[derive(Clone, Copy, Debug)]
struct GateBlock([f32; 4]);

impl GateBlock {
    /// A mark tone holds the block.
    fn mark(self) -> bool {
        self.0[0].max(self.0[2]) >= OPEN_FRACTION
    }

    /// The two tones of a pair hold enough of the block to keep decoding.
    fn fsk(self) -> bool {
        self.0[0] + self.0[1] >= KEEP_FRACTION || self.0[2] + self.0[3] >= KEEP_FRACTION
    }
}

impl Gate {
    fn new(rate: f64) -> Self {
        Gate {
            dc_x: 0.0,
            dc_y: 0.0,
            dc_a: (1.0 - 2.0 * PI * 20.0 / rate) as f32,
            block: (GATE_BLOCK_S * rate).round().max(16.0) as usize,
            in_block: 0,
            bins: [
                Goertzel::new(Pair::Low.mark_hz(), rate),
                Goertzel::new(Pair::Low.space_hz(), rate),
                Goertzel::new(Pair::High.mark_hz(), rate),
                Goertzel::new(Pair::High.space_hz(), rate),
            ],
            sx: 0.0,
            sxx: 0.0,
        }
    }

    /// The sample without its DC (the carrier offset; corner ~20 Hz), added
    /// to the block in progress.
    #[inline]
    fn push(&mut self, x: f32) -> f32 {
        let y = x - self.dc_x + self.dc_a * self.dc_y;
        self.dc_x = x;
        self.dc_y = y;
        for b in &mut self.bins {
            b.push(y);
        }
        self.sx += y as f64;
        self.sxx += (y * y) as f64;
        self.in_block += 1;
        y
    }

    /// The block that ends with the last sample pushed, if one does.
    #[inline]
    fn block_end(&mut self) -> Option<GateBlock> {
        if self.in_block < self.block {
            return None;
        }
        let nb = self.block as f64;
        let var = ((self.sxx - self.sx * self.sx / nb) / nb).max(1e-12);
        let norm = (2.0 / (nb * nb) / var) as f32;
        let f: [f32; 4] = std::array::from_fn(|i| self.bins[i].take() * norm);
        self.sx = 0.0;
        self.sxx = 0.0;
        self.in_block = 0;
        Some(GateBlock(f))
    }
}

/// Bit-long complex filter on one tone (mixer + moving sum).
struct ToneFilter {
    step: Complex32,
    ph: Complex32,
    ring: Vec<Complex32>,
    pos: usize,
    sum: Complex32,
}

impl ToneFilter {
    fn new(f: f64, rate: f64, len: usize) -> Self {
        let w = -2.0 * PI * f / rate;
        ToneFilter { step: Complex32::new(w.cos() as f32, w.sin() as f32), ph: Complex32::new(1.0, 0.0), ring: vec![Complex32::new(0.0, 0.0); len], pos: 0, sum: Complex32::new(0.0, 0.0) }
    }

    fn reset(&mut self) {
        self.ring.fill(Complex32::new(0.0, 0.0));
        self.sum = Complex32::new(0.0, 0.0);
        self.pos = 0;
    }

    /// Power of the bit-long sum after `x`.
    #[inline]
    fn push(&mut self, x: f32) -> f32 {
        let v = self.ph * x;
        self.ph *= self.step;
        self.sum += v - self.ring[self.pos];
        self.ring[self.pos] = v;
        self.pos += 1;
        if self.pos == self.ring.len() {
            self.pos = 0;
        }
        self.sum.norm_sqr()
    }

    /// Keeps the oscillator on the unit circle and the sum exact.
    fn renorm(&mut self) {
        self.ph /= self.ph.norm();
        self.sum = self.ring.iter().sum();
    }
}

/// One recovered character.
#[derive(Clone, Copy, Debug)]
struct Ch {
    /// Start edge, s.
    t: f64,
    b: u8,
    /// Stop bit was mark.
    framed: bool,
    /// Smallest decision margin of its 10 bits.
    conf: f32,
    /// Bits decided with less than [`WEAK_MARGIN`].
    weak: u8,
}

#[derive(Clone, Copy, Debug)]
enum Uart {
    Hunt { prev: bool },
    /// Collecting: next sampling instant (sample index), bit index (0 start,
    /// 1-8 data, 9 stop), byte so far, smallest margin, start edge.
    Char { next: f64, k: u8, byte: u8, conf: f32, weak: u8, edge: f64 },
}

/// Demodulator, character recovery and framing of one tone pair.
struct PairPart {
    pair: Pair,
    mark: ToneFilter,
    space: ToneFilter,
    spb: f64,
    uart: Uart,
    chars: Vec<Ch>,
}

/// A frame found by [`PairPart::frame_at_end`].
enum Found {
    /// Octets, start time, weak bits.
    Valid(Vec<u8>, f64, u32),
    Undecoded(u8, f64),
    /// Right start, length and end octets, but the checksum failed or a
    /// character was badly framed / decided (bit 7: only the latter):
    /// start time, octets, all stop bits mark, weak bits, checksum ok.
    Dropped(f64, Vec<u8>, bool, u32, bool),
}

impl PairPart {
    fn new(pair: Pair, rate: f64) -> Self {
        let spb = rate / BAUD;
        let len = spb.round().max(2.0) as usize;
        PairPart {
            pair,
            mark: ToneFilter::new(pair.mark_hz(), rate, len),
            space: ToneFilter::new(pair.space_hz(), rate, len),
            spb,
            uart: Uart::Hunt { prev: true },
            chars: Vec::with_capacity(KEEP_CHARS + 1),
        }
    }

    fn reset(&mut self) {
        self.mark.reset();
        self.space.reset();
        self.uart = Uart::Hunt { prev: true };
        self.chars.clear();
    }

    /// One audio sample at index `n`; returns a character when one ends.
    #[inline]
    fn push(&mut self, x: f32, n: u64) -> Option<Ch> {
        let pm = self.mark.push(x);
        let ps = self.space.push(x);
        let bit = pm > ps;
        let conf = (pm - ps).abs() / (pm + ps + 1e-30);
        let nf = n as f64;
        match &mut self.uart {
            Uart::Hunt { prev } => {
                if *prev && !bit {
                    // The moving sums cross half a bit after the true edge:
                    // the start bit fills them half a bit after the crossing.
                    let edge = nf - 0.5 - 0.5 * self.spb;
                    self.uart = Uart::Char { next: nf - 0.5 + 0.5 * self.spb, k: 0, byte: 0, conf: 1.0, weak: 0, edge };
                } else {
                    *prev = bit;
                }
                None
            }
            Uart::Char { next, k, byte, conf: c, weak, edge } => {
                if nf < *next {
                    return None;
                }
                *c = c.min(conf);
                if conf < WEAK_MARGIN {
                    *weak += 1;
                }
                match *k {
                    0 if bit => {
                        // False start.
                        self.uart = Uart::Hunt { prev: true };
                        None
                    }
                    9 => {
                        let ch = Ch { t: *edge, b: *byte, framed: bit, conf: *c, weak: *weak };
                        self.uart = Uart::Hunt { prev: bit };
                        Some(ch)
                    }
                    _ => {
                        if *k >= 1 && bit {
                            *byte |= 1 << (*k - 1);
                        }
                        *k += 1;
                        *next += self.spb;
                        None
                    }
                }
            }
        }
    }

    /// Adds a character and looks for a frame ending with it.
    fn add_char(&mut self, ch: Ch) -> Option<Found> {
        let gap = CHAR_GAP_S + 10.0 / BAUD;
        if self.chars.last().is_some_and(|l| ch.t - l.t > gap) {
            self.chars.clear();
        }
        if self.chars.len() >= KEEP_CHARS {
            self.chars.remove(0);
        }
        self.chars.push(ch);
        let found = self.frame_at_end();
        if matches!(found, Some(Found::Valid(..)) | Some(Found::Undecoded(..))) {
            self.chars.clear();
        }
        found
    }

    fn frame_at_end(&self) -> Option<Found> {
        let c = &self.chars;
        let j = c.len() - 1;
        let mut best: Option<Found> = None;
        for len in MIN_LEN..=MAX_LEN {
            if j < len + 1 {
                break;
            }
            let i = j - 1 - len;
            let start = c[i].b;
            let term = match start {
                0x16 => 0x03,
                0x01 => 0x04,
                _ => continue,
            };
            if (c[i + 1].b & 0x7F) as usize != len || c[j].b != term {
                continue;
            }
            let framed = c[i..=j].iter().all(|x| x.framed);
            let weak: u32 = c[i..=j].iter().map(|x| x.weak as u32).sum();
            let clean = framed && weak <= MAX_WEAK_BITS;
            let dropped = |sum_ok: bool| Found::Dropped(c[i].t, c[i..=j].iter().map(|x| x.b).collect(), framed, weak, sum_ok);
            if c[i + 1].b & 0x80 != 0 {
                if clean && !matches!(best, Some(Found::Valid(..))) {
                    best = Some(Found::Undecoded(c[i + 1].b, c[i].t));
                } else if best.is_none() {
                    best = Some(dropped(false));
                }
                continue;
            }
            let sum = c[i + 1..j].iter().fold(0u8, |s, x| s.wrapping_add(x.b));
            if sum == 0xFF && clean {
                best = Some(Found::Valid(c[i..=j].iter().map(|x| x.b).collect(), c[i].t, weak));
            } else if best.is_none() || matches!(best, Some(Found::Dropped(..))) {
                best = Some(dropped(sum == 0xFF));
            }
        }
        best
    }
}

/// The decoder on the discriminator audio of one channel.
pub struct Tlm300 {
    rate: f64,
    /// Samples fed so far.
    n: u64,
    gate: Gate,
    open: bool,
    run: u32,
    quiet: u32,
    renorm_at: usize,
    parts: [PairPart; 2],
    pending: Vec<TlmMessage>,
    stats: TlmStats,
    /// Diagnostics (`--data-test --debug`): gate openings / closings and
    /// the frames dropped, with their octets. Never shown in the window.
    trace: Option<Vec<String>>,
}

impl Tlm300 {
    /// `rate`: audio rate (e.g. [`ToneFrontEnd::voice_rate`], ~12 kHz).
    pub fn new(rate: f64) -> Self {
        Tlm300 {
            rate,
            n: 0,
            gate: Gate::new(rate),
            open: false,
            run: 0,
            quiet: 0,
            renorm_at: 0,
            parts: [PairPart::new(Pair::Low, rate), PairPart::new(Pair::High, rate)],
            pending: Vec::with_capacity(4),
            stats: TlmStats::default(),
            trace: None,
        }
    }

    pub fn rate(&self) -> f64 {
        self.rate
    }

    pub fn stats(&self) -> TlmStats {
        self.stats
    }

    /// Collects diagnostic lines (see [`Tlm300::take_trace`]).
    pub fn set_trace(&mut self, on: bool) {
        self.trace = on.then(Vec::new);
    }

    /// Diagnostic lines since the last call.
    pub fn take_trace(&mut self) -> Vec<String> {
        self.trace.as_mut().map(std::mem::take).unwrap_or_default()
    }

    fn log(&mut self, f: impl FnOnce() -> String) {
        if let Some(t) = self.trace.as_mut() {
            t.push(f());
        }
    }

    /// The demodulators run now (a burst is in progress).
    pub fn running(&self) -> bool {
        self.open
    }

    /// Heap held by the decoder, bytes.
    pub fn heap_bytes(&self) -> usize {
        let part = |p: &PairPart| (p.mark.ring.capacity() + p.space.ring.capacity()) * std::mem::size_of::<Complex32>() + p.chars.capacity() * std::mem::size_of::<Ch>();
        part(&self.parts[0]) + part(&self.parts[1]) + self.pending.capacity() * std::mem::size_of::<TlmMessage>() + self.pending.iter().map(|m| m.octets.capacity()).sum::<usize>()
    }

    /// Discriminator audio (Hz of deviation, any DC) in, events out.
    pub fn process(&mut self, audio: &[f32], out: &mut Vec<TlmEvent>) {
        for &x in audio {
            let y = self.gate.push(x);
            if self.open {
                for k in 0..2 {
                    if let Some(ch) = self.parts[k].push(y, self.n) {
                        self.stats.chars += 1;
                        let ch = Ch { t: ch.t / self.rate, ..ch };
                        self.on_char(k, ch, out);
                    }
                }
            }
            self.n += 1;
            if let Some(b) = self.gate.block_end() {
                self.end_block(b, out);
            }
        }
    }

    fn on_char(&mut self, k: usize, ch: Ch, out: &mut Vec<TlmEvent>) {
        let pair = self.parts[k].pair;
        if self.trace.is_some() {
            self.log(|| format!("{:.3} {} char {:02X} stop {} margin {:.2} weak {}", ch.t, pair.label(), ch.b, ch.framed, ch.conf, ch.weak));
        }
        match self.parts[k].add_char(ch) {
            Some(Found::Valid(octets, t, weak)) => {
                self.stats.frames[k] += 1;
                self.log(|| format!("{t:.3} {} valid, weak bits {weak}", pair.label()));
                match self.pending.iter_mut().find(|m| m.copies == 1 && m.pair != pair && m.octets == octets && (t - m.time).abs() <= MERGE_S) {
                    Some(m) => {
                        m.copies = 2;
                        m.time = m.time.min(t);
                        self.stats.merged += 1;
                    }
                    None => self.pending.push(TlmMessage { time: t, pair, copies: 1, octets }),
                }
            }
            Some(Found::Undecoded(length_octet, t)) => {
                self.stats.undecoded += 1;
                out.push(TlmEvent::Undecoded { time: t, pair, length_octet });
            }
            Some(Found::Dropped(t, octets, framed, weak, sum_ok)) => {
                if octets[1] & 0x80 == 0 {
                    self.stats.dropped += 1;
                }
                self.log(|| format!("{t:.3} {} discarded: {} stop {} weak bits {weak} sum {}", pair.label(), crate::data::hex(&octets), if framed { "ok" } else { "NO" }, if sum_ok { "ok" } else { "NO" }));
            }
            None => {}
        }
    }

    fn end_block(&mut self, b: GateBlock, out: &mut Vec<TlmEvent>) {
        self.run = if b.mark() { self.run + 1 } else { 0 };
        let now = self.n as f64 / self.rate;
        if self.open {
            self.stats.demod_s += self.gate.block as f64 / self.rate;
            self.quiet = if b.fsk() { 0 } else { self.quiet + 1 };
            if self.quiet >= CLOSE_BLOCKS {
                self.open = false;
                self.log(|| format!("{now:.3} demodulators stopped"));
                for p in &mut self.parts {
                    p.reset();
                }
            } else {
                self.renorm_at += 1;
                if self.renorm_at >= 25 {
                    self.renorm_at = 0;
                    for p in &mut self.parts {
                        p.mark.renorm();
                        p.space.renorm();
                    }
                }
            }
        } else if self.run >= OPEN_BLOCKS {
            self.open = true;
            self.log(|| format!("{now:.3} demodulators on (mark tone)"));
            self.quiet = 0;
            self.stats.bursts += 1;
            for p in &mut self.parts {
                p.reset();
            }
        }
        self.flush(now, false, out);
    }

    /// Reports the messages whose merge window is over.
    fn flush(&mut self, now: f64, all: bool, out: &mut Vec<TlmEvent>) {
        if self.pending.is_empty() {
            return;
        }
        let open = self.open;
        let mut i = 0;
        while i < self.pending.len() {
            let m = &self.pending[i];
            let age = now - m.time;
            if all || (age > MERGE_S && (!open || m.copies == 2)) || age > MERGE_S + 2.0 {
                let m = self.pending.remove(i);
                self.stats.messages += 1;
                out.push(TlmEvent::Message(m));
            } else {
                i += 1;
            }
        }
    }

    /// The first message read and not yet reported (held for its second copy,
    /// see [`MERGE_S`]): its checksum is valid already.
    pub fn held(&self) -> Option<&TlmMessage> {
        self.pending.first()
    }

    /// End of the stream: reports the messages still held.
    pub fn finish(&mut self, out: &mut Vec<TlmEvent>) {
        let now = self.n as f64 / self.rate;
        self.flush(now, true, out);
    }
}

/// What a short piece of audio (a scan snapshot, 0.25 s) shows of the modem.
/// Never a proof: only a frame with a valid checksum is.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord)]
pub enum Hint {
    #[default]
    None,
    /// A piece of a tone or of a frame (a burst that begins or ends in it):
    /// too short to call it the modem, but neither speech nor a symbol rate.
    Partial,
    /// A steady mark, or the FSK of one pair.
    Modem,
}

/// [`Hint::Modem`]: a mark tone this many blocks long (120 ms: the longest
/// selective-call tone near a mark, CCIR 1275 Hz, lasts 100 ms), or this many
/// blocks of one pair's FSK...
const HINT_MARK_BLOCKS: u32 = 6;
const HINT_FSK_BLOCKS: u32 = 5;
/// ...and [`Hint::Partial`]: this many.
const PARTIAL_MARK_BLOCKS: u32 = 2;
const PARTIAL_FSK_BLOCKS: u32 = 3;
/// FSK blocks of a frame may be interrupted by this many whose bits happen
/// to leave both bins low.
const HINT_FSK_GAP: u32 = 2;
/// In a pair's FSK the other pair is silent (at most this fraction of it:
/// speech fills the bins otherwise), and many blocks hold both tones (the
/// weaker at least this fraction of the two): this many of them at least. A
/// selective call that steps from a tone near a space to one near a mark
/// (ZVEI 2000 and 2200 Hz) has one such block per step.
const HINT_OTHER_PAIR: f32 = 0.2;
const HINT_MIXED_TONE: f32 = 0.1;
const HINT_MIXED_BLOCKS: u32 = 3;
/// The flags that begin an APRS packet (AFSK at 1200 baud: 7 bits of 2200 Hz
/// and one of 1200 Hz, over and over) are lines 150 Hz apart, the strongest
/// exactly on the high mark. The next one, here, has 11 % of its power; a
/// steady mark leaves nothing there, noise at the gate's limit 3 %.
const APRS_LINE_HZ: f64 = 2075.0;
const APRS_LINE_SHARE: f32 = 0.06;

/// Looks for the modem in a piece of discriminator audio, with the measure
/// of the decoder's gate.
pub fn hint(audio: &[f32], rate: f64) -> Hint {
    let level = |modem: bool, partial: bool| match (modem, partial) {
        (true, _) => Hint::Modem,
        (_, true) => Hint::Partial,
        _ => Hint::None,
    };
    let mut gate = Gate::new(rate);
    let mut near = [Goertzel::new(Pair::High.mark_hz(), rate), Goertzel::new(APRS_LINE_HZ, rate)];
    // Mark run: blocks, and power on the mark and on the APRS line.
    let (mut run, mut on_mark, mut on_aprs) = (0u32, 0f32, 0f32);
    // FSK per pair: blocks, those with both tones, blocks since the last one.
    let mut fsk = [(0u32, 0u32, 0u32); 2];
    let mut found = Hint::None;
    for &x in audio {
        let y = gate.push(x);
        for b in &mut near {
            b.push(y);
        }
        let Some(b) = gate.block_end() else { continue };
        let (m, a) = (near[0].take(), near[1].take());
        if b.mark() {
            run += 1;
            if b.0[2] > b.0[0] {
                on_mark += m;
                on_aprs += a;
            }
            if on_aprs <= APRS_LINE_SHARE * on_mark {
                found = found.max(level(run >= HINT_MARK_BLOCKS, run >= PARTIAL_MARK_BLOCKS));
            }
        } else {
            (run, on_mark, on_aprs) = (0, 0.0, 0.0);
        }
        for (k, (n, mixed, gap)) in fsk.iter_mut().enumerate() {
            let (mark, space) = (b.0[2 * k], b.0[2 * k + 1]);
            let other = b.0[2 - 2 * k] + b.0[3 - 2 * k];
            if mark + space >= KEEP_FRACTION && other <= HINT_OTHER_PAIR * (mark + space) {
                *n += 1;
                *mixed += (mark.min(space) >= HINT_MIXED_TONE * (mark + space)) as u32;
                *gap = 0;
                found = found.max(level(*n >= HINT_FSK_BLOCKS && *mixed >= HINT_MIXED_BLOCKS, *n >= PARTIAL_FSK_BLOCKS && *mixed > 0));
            } else {
                *gap += 1;
                if *gap > HINT_FSK_GAP {
                    (*n, *mixed) = (0, 0);
                }
            }
        }
    }
    found
}

/// [`hint`] on complex channel samples at `rate`, through the front end the
/// decoder listens to.
pub fn channel_hint(x: &[Complex32], rate: f64) -> Hint {
    let mut fe = ToneFrontEnd::new(rate);
    let mut s = ToneSamples::default();
    fe.process(x, &mut s);
    hint(&s.voice, fe.voice_rate())
}

/// The event of the data decoders' interface.
pub fn data_event(e: &TlmEvent) -> DataEvent {
    match e {
        TlmEvent::Message(m) => DataEvent { time: m.time, system: DataSystem::Tlm, check: Check::Valid { corrected: 0 }, message: Message::Tlm(m.clone()), text: m.text() },
        TlmEvent::Undecoded { time, pair, length_octet } => {
            let n = (length_octet & 0x7F) as usize;
            DataEvent {
                time: *time,
                system: DataSystem::Tlm,
                check: Check::Failed,
                message: Message::Undecoded { reason: "not decoded".into(), detail: format!("length with bit 7 high, {n} octets, {}", pair.label()) },
                text: format!("frame not decoded ({n} octets, length with bit 7 high, no valid checksum) · {}", pair.label()),
            }
        }
    }
}

/// [`Tlm300`] behind [`DataDecoder`]: complex channel samples in (the tone
/// detectors' front end makes the discriminator audio).
pub struct TlmDecoder {
    rate: f64,
    fe: ToneFrontEnd,
    samples: ToneSamples,
    core: Tlm300,
    ev: Vec<TlmEvent>,
}

impl TlmDecoder {
    pub fn new(sample_rate: f64) -> Self {
        let fe = ToneFrontEnd::new(sample_rate);
        let core = Tlm300::new(fe.voice_rate());
        TlmDecoder { rate: sample_rate, fe, samples: ToneSamples::default(), core, ev: Vec::with_capacity(8) }
    }

    pub fn core(&self) -> &Tlm300 {
        &self.core
    }

    pub fn core_mut(&mut self) -> &mut Tlm300 {
        &mut self.core
    }

    /// Complex samples in, the decoder's own events out.
    pub fn process_events(&mut self, x: &[Complex32], out: &mut Vec<TlmEvent>) {
        self.samples.clear();
        self.fe.process(x, &mut self.samples);
        self.core.process(&self.samples.voice, out);
    }

    pub fn finish_events(&mut self, out: &mut Vec<TlmEvent>) {
        self.core.finish(out);
    }
}

impl DataDecoder for TlmDecoder {
    fn system(&self) -> DataSystem {
        DataSystem::Tlm
    }

    fn sample_rate(&self) -> f64 {
        self.rate
    }

    fn process(&mut self, x: &[Complex32], out: &mut Vec<DataEvent>) {
        let mut ev = std::mem::take(&mut self.ev);
        self.process_events(x, &mut ev);
        out.extend(ev.iter().map(data_event));
        ev.clear();
        self.ev = ev;
    }

    fn finish(&mut self, out: &mut Vec<DataEvent>) {
        let mut ev = std::mem::take(&mut self.ev);
        self.core.finish(&mut ev);
        out.extend(ev.iter().map(data_event));
        ev.clear();
        self.ev = ev;
    }

    fn stats(&self) -> DataStats {
        let s = self.core.stats();
        DataStats { bursts: s.bursts, valid: s.messages, failed: s.undecoded }
    }
}

#[cfg(test)]
mod tests {
    use super::synth::{frame, Burst, Gen};
    use super::*;

    fn decode(audio: &[f32], rate: f64, chunk: usize) -> (Vec<TlmEvent>, TlmStats) {
        let mut d = Tlm300::new(rate);
        let mut out = Vec::new();
        for c in audio.chunks(chunk) {
            d.process(c, &mut out);
        }
        d.finish(&mut out);
        (out, d.stats())
    }

    #[test]
    fn checksum_and_layout_of_made_up_frames() {
        let f = frame(0x16, [0xA1, 0xB2], 0x20, &[0x33]);
        assert_eq!(f.len(), 8);
        assert_eq!(f[1], 6);
        assert_eq!(*f.last().unwrap(), 0x03);
        let s = f[1..f.len() - 1].iter().fold(0u8, |a, b| a.wrapping_add(*b));
        assert_eq!(s, 0xFF);
        let g = frame(0x01, [0x0C, 0x0D], 0x05, &[]);
        assert_eq!(g[1], 5);
        assert_eq!(*g.last().unwrap(), 0x04);
    }

    #[test]
    fn reads_both_pairs_and_merges_the_copy() {
        let rate = 12_000.0;
        let f1 = frame(0x16, [0x12, 0x34], 0x10, &[0x55, 0x66]);
        let f2 = frame(0x01, [0x0A, 0x0B], 0x05, &[]);
        let mut g = Gen::new(rate, 7);
        g.silence(0.4);
        g.burst(&Burst::new(Pair::High, f1.clone()));
        g.silence(0.5);
        g.burst(&Burst::new(Pair::Low, f1.clone()));
        g.silence(4.0);
        g.burst(&Burst::new(Pair::Low, f2.clone()));
        g.silence(4.0);
        let audio = g.audio(Some(25.0));
        for chunk in [1, 37, 4096, audio.len()] {
            let (ev, st) = decode(&audio, rate, chunk);
            let msgs: Vec<&TlmMessage> = ev.iter().filter_map(|e| if let TlmEvent::Message(m) = e { Some(m) } else { None }).collect();
            assert_eq!(msgs.len(), 2, "chunk {chunk}: {ev:?}");
            assert_eq!(msgs[0].octets, f1);
            assert_eq!(msgs[0].copies, 2);
            assert_eq!(msgs[0].pair, Pair::High);
            assert_eq!(msgs[0].address(), [0x12, 0x34]);
            assert_eq!(msgs[0].command(), 0x10);
            assert_eq!(msgs[0].data(), &[0x55, 0x66]);
            assert_eq!(msgs[1].octets, f2);
            assert_eq!(msgs[1].copies, 1);
            assert_eq!(msgs[1].data_hex(), "-");
            assert_eq!(st.frames, [2, 1]);
            assert_eq!(st.messages, 2);
            assert_eq!((st.undecoded, st.dropped), (0, 0));
        }
    }

    #[test]
    fn bit7_frames_are_counted_not_decoded_and_bad_checksums_dropped() {
        let rate = 12_500.0;
        let mut bad = frame(0x16, [0x01, 0x02], 0x00, &[0x7F]);
        let k = bad.len() - 2;
        bad[k] ^= 0x10;
        let mut odd = vec![0x16u8, 0x89];
        odd.extend_from_slice(&[0x5A, 0xC3, 0x0F, 0xF0, 0x99, 0x66, 0x12, 0x34]);
        odd.push(0x03);
        let mut g = Gen::new(rate, 3);
        g.silence(0.3);
        g.burst(&Burst::new(Pair::Low, bad));
        g.silence(1.0);
        g.burst(&Burst::new(Pair::High, odd));
        g.silence(3.0);
        let (ev, st) = decode(&g.audio(Some(30.0)), rate, 999);
        assert_eq!(st.messages, 0);
        assert_eq!(st.dropped, 1);
        assert_eq!(st.undecoded, 1);
        assert!(matches!(ev.as_slice(), [TlmEvent::Undecoded { pair: Pair::High, length_octet: 0x89, .. }]));
        let de = data_event(&ev[0]);
        assert!(!de.is_valid());
        assert!(!de.text.contains("encrypt"));
    }

    #[test]
    fn noise_and_tones_give_nothing() {
        let rate = 12_000.0;
        let mut g = Gen::new(rate, 11);
        g.silence(30.0);
        // Short tones on the mark frequencies (a ZVEI call's tone length).
        for k in 0..20 {
            g.tone(if k % 2 == 0 { 1270.0 } else { 2225.0 }, 0.07);
            g.silence(0.07);
        }
        let (ev, st) = decode(&g.audio(Some(10.0)), rate, 4096);
        assert!(ev.is_empty());
        assert_eq!(st.bursts, 0);
    }

    #[test]
    fn complex_path_reads_a_frame() {
        let f = frame(0x16, [0x21, 0x43], 0x20, &[0x0F]);
        let mut g = Gen::new(CHANNEL_RATE, 5);
        g.silence(0.5);
        g.burst(&Burst::new(Pair::Low, f.clone()));
        g.silence(3.5);
        let iq = g.fm(-1300.0, Some(25.0));
        let mut d = TlmDecoder::new(CHANNEL_RATE);
        let mut out = Vec::new();
        for c in iq.chunks(4000) {
            DataDecoder::process(&mut d, c, &mut out);
        }
        DataDecoder::finish(&mut d, &mut out);
        assert_eq!(out.len(), 1, "{out:?}");
        assert!(out[0].is_valid());
        assert!(matches!(&out[0].message, Message::Tlm(m) if m.octets == f));
        assert!(d.heap_bytes_ok());
    }

    impl TlmDecoder {
        fn heap_bytes_ok(&self) -> bool {
            self.core.heap_bytes() < 16 * 1024
        }
    }
}
