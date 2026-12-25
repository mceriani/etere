//! TETRA voice in clear (feature `tetra-voice`): which timeslot is played,
//! where a call starts and ends, and the frames handed to the speech
//! decoder ([`super::tetra_sdec`]). Pure logic, driven by the digital
//! worker with the speech frames of the channel decoder.
//!
//! * Timeslot: automatic = the first timeslot that carries decodable
//!   traffic (declared clear, or not declared with a good frame), kept until
//!   its traffic ends (no frame for [`END_GAP_PERIODS`] speech periods),
//!   then the next active one; or the one the user forces.
//! * A call (a stretch of traffic on the played timeslot) starts with a
//!   reset of the speech decoder. Speech periods missing inside it (half
//!   slots stolen for signalling) are given to the decoder as bad frames,
//!   so that the decoder's concealment fills them and the audio keeps the
//!   time axis of the recording (the same frames the reference writer
//!   `--tetra-test --tch-bits` produces).
//! * Encryption rule: frames of slots declared encrypted never reach the
//!   channel decoder, so they never arrive here; a frame marked encrypted
//!   would be refused (and counted) all the same. Not declared: played only
//!   while the frames are good; bad frames play as silence (5 ms ramps).

use etere_dsp::tetra_voice::{FrameVerdict, SpeechFrame};

use super::tetra_sdec::{Synth, FRAME_SAMPLES, SERIAL_LEN};

/// Speech periods (30 ms) without a frame of the played timeslot after
/// which its traffic is over (0.6 s: longer than any gap of a call, frame
/// 18 and stolen halves included).
pub const END_GAP_PERIODS: u64 = 20;
/// The same in channel time, for the end of a call with no frame at all.
pub const END_GAP_S: f64 = 0.6;
/// Mute ramp of not-declared bad frames at 8 kHz: 5 ms.
const RAMP: f32 = 1.0 / 40.0;
/// Frames one input frame can produce (the gap fill plus the frame).
const MAX_OUT: usize = END_GAP_PERIODS as usize + 1;
/// Frames of a timeslot not played (yet) kept to prime the speech decoder
/// when a stretch starts on it: 0.48 s.
const HELD_MAX: usize = 16;

/// One stretch of traffic on the played timeslot (a call, or the part of a
/// call heard).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Stretch {
    /// Timeslot 1..=4.
    pub tn: u8,
    /// Channel time of the first and last frame's burst, s.
    pub start_s: f64,
    pub last_s: f64,
    /// Speech period of the first frame, and the next one expected.
    pub first: u64,
    next: u64,
    /// Frames received, of them with the bad frame indicator set, periods
    /// filled with a bad frame, frames given to the speech decoder.
    pub received: u64,
    pub bad: u64,
    pub filled: u64,
    pub played: u64,
    /// Frames of the same traffic before the first one played, given to
    /// the decoder without output (its state as from the traffic's start).
    pub primed: u64,
    /// Frames received under each verdict.
    pub clear: u64,
    pub undeclared: u64,
    /// The verdict of the last frame.
    pub verdict: FrameVerdict,
    /// Not declared, played because the cell offers no encryption.
    pub cell_clear: bool,
}

impl Stretch {
    /// The verdict of the stretch: declared clear if any frame was.
    pub fn verdict_text(&self) -> &'static str {
        if self.clear > 0 {
            "clear voice (declared)"
        } else if self.cell_clear {
            "voice, encryption not declared (the cell offers no encryption)"
        } else {
            "voice, encryption not declared"
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Event {
    Start(Stretch),
    End(Stretch),
}

/// Frames given to the speech decoder by verdict, and refused.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Totals {
    pub to_synth_clear: u64,
    pub to_synth_undeclared: u64,
    /// Incremented next to the decoder call: stays 0 by construction.
    pub to_synth_encrypted: u64,
    pub refused_encrypted: u64,
}

pub struct Player {
    /// 0 = automatic, 1..=4 forced.
    choice: u8,
    cur: Option<Stretch>,
    gain: f32,
    serial: [i16; SERIAL_LEN],
    pcm16: [i16; FRAME_SAMPLES],
    /// Frames produced by the last call to [`Player::frame`] (8 kHz, -1..1).
    pub out: Vec<[f32; FRAME_SAMPLES]>,
    /// Events of the last calls (taken by the caller).
    pub events: Vec<Event>,
    pub totals: Totals,
    /// Per timeslot: its latest frames not played (see [`HELD_MAX`]).
    held: [Vec<SpeechFrame>; 4],
}

impl Default for Player {
    fn default() -> Self {
        Self::new()
    }
}

impl Player {
    pub fn new() -> Player {
        Player {
            choice: 0,
            cur: None,
            gain: 1.0,
            serial: [0; SERIAL_LEN],
            pcm16: [0; FRAME_SAMPLES],
            out: Vec::with_capacity(MAX_OUT),
            events: Vec::with_capacity(8),
            totals: Totals::default(),
            held: std::array::from_fn(|_| Vec::with_capacity(HELD_MAX)),
        }
    }

    pub fn choice(&self) -> u8 {
        self.choice
    }

    /// The stretch being played.
    pub fn current(&self) -> Option<&Stretch> {
        self.cur.as_ref()
    }

    /// Sets the timeslot choice (0 automatic, 1..=4); forcing another
    /// timeslot ends the stretch being played.
    pub fn set_choice(&mut self, c: u8) {
        let c = if c > 4 { 0 } else { c };
        if c == self.choice {
            return;
        }
        self.choice = c;
        if c != 0 && self.cur.is_some_and(|s| s.tn != c) {
            self.end();
        }
    }

    fn end(&mut self) {
        if let Some(s) = self.cur.take() {
            self.events.push(Event::End(s));
        }
    }

    /// Channel time `t` (s) with no frame: ends a stretch whose traffic
    /// stopped.
    pub fn tick(&mut self, t: f64) {
        if self.cur.is_some_and(|s| t - s.last_s > END_GAP_S) {
            self.end();
        }
    }

    /// The carrier is lost or the channel changed.
    pub fn stop(&mut self) {
        self.end();
    }

    /// Whether a frame may start a stretch on its timeslot.
    fn eligible(&self, f: &SpeechFrame) -> bool {
        if f.verdict == FrameVerdict::Encrypted {
            return false;
        }
        if self.choice != 0 {
            return f.tn == self.choice;
        }
        f.verdict == FrameVerdict::Clear || !f.bfi
    }

    /// One speech frame (burst ending at channel time `t`). The frames for
    /// the output are in [`Player::out`] (cleared here first): the gap fill
    /// and the frame, decoded by `synth` (None: no decoder, nothing is
    /// produced but the stretches are followed all the same). Returns true
    /// when a new stretch started with this frame (the caller resets its
    /// output chain).
    pub fn frame<S: Synth + ?Sized>(&mut self, synth: Option<&mut S>, t: f64, f: &SpeechFrame) -> bool {
        self.out.clear();
        if f.verdict == FrameVerdict::Encrypted {
            self.totals.refused_encrypted += 1;
            // Traffic played as not declared, declared encrypted now: it
            // stops at once.
            if self.cur.is_some_and(|s| s.tn == f.tn) {
                self.end();
            }
            return false;
        }
        if f.prime {
            // Held while waiting for the declaration: only to prime.
            self.hold(f);
            return false;
        }
        let k = f.period + f.index as u64;
        // The played timeslot's traffic ended (a long gap): a new stretch.
        if let Some(s) = self.cur {
            if s.tn == f.tn && k >= s.next && k - s.next > END_GAP_PERIODS {
                self.end();
            }
        }
        let mut synth = synth;
        let mut started = false;
        match self.cur {
            Some(s) if s.tn != f.tn => {
                self.hold(f);
                return false;
            }
            Some(s) if k < s.next => return false,
            Some(_) => {}
            None => {
                if !self.eligible(f) {
                    self.hold(f);
                    return false;
                }
                let mut s = Stretch {
                    tn: f.tn,
                    start_s: t,
                    last_s: t,
                    first: k,
                    next: k,
                    received: 0,
                    bad: 0,
                    filled: 0,
                    played: 0,
                    primed: 0,
                    clear: 0,
                    undeclared: 0,
                    verdict: f.verdict,
                    cell_clear: f.cell_clear,
                };
                self.gain = if f.verdict == FrameVerdict::Undeclared && f.bfi { 0.0 } else { 1.0 };
                if let Some(d) = synth.as_deref_mut() {
                    d.reset();
                }
                s.primed = self.prime(synth.as_deref_mut(), f.tn, k);
                self.cur = Some(s);
                self.events.push(Event::Start(s));
                started = true;
            }
        }
        let mut s = self.cur.expect("set above");
        // Periods missing inside the stretch: bad frames.
        while s.next < k {
            s.filled += 1;
            s.next += 1;
            self.serial[0] = 1;
            self.serial[1..].fill(0);
            self.decode(synth.as_deref_mut(), s.verdict, true, &mut s);
        }
        s.received += 1;
        s.bad += f.bfi as u64;
        match f.verdict {
            FrameVerdict::Clear => s.clear += 1,
            _ => s.undeclared += 1,
        }
        s.verdict = f.verdict;
        s.cell_clear = f.cell_clear;
        s.last_s = t;
        s.next = k + 1;
        self.serial[0] = f.bfi as i16;
        for (d, &b) in self.serial[1..].iter_mut().zip(&f.bits) {
            *d = b as i16;
        }
        self.decode(synth, f.verdict, f.bfi, &mut s);
        self.cur = Some(s);
        started
    }

    /// Keeps a frame not played, for [`Player::prime`].
    fn hold(&mut self, f: &SpeechFrame) {
        let Some(h) = self.held.get_mut((f.tn as usize).wrapping_sub(1)) else { return };
        let k = f.period + f.index as u64;
        if h.last().is_some_and(|l| {
            let lk = l.period + l.index as u64;
            k <= lk || k - lk > END_GAP_PERIODS
        }) {
            h.clear();
        }
        if h.len() == HELD_MAX {
            h.remove(0);
        }
        h.push(*f);
    }

    /// A stretch starts at period `k` on timeslot `tn`: the frames of the
    /// same traffic held before it (and bad frames for the periods missing
    /// between them) go to the freshly reset decoder without output, so
    /// that its state is the one decoding the traffic from its start gives
    /// (the reference decoder's state never forgets its start: begun 4
    /// frames later, the recorded call decodes with a correlation of 0.92
    /// to the reference). Returns the frames given.
    fn prime<S: Synth + ?Sized>(&mut self, mut synth: Option<&mut S>, tn: u8, k: u64) -> u64 {
        let i = (tn as usize).wrapping_sub(1);
        let Some(h) = self.held.get_mut(i) else { return 0 };
        let mut held = std::mem::take(h);
        let mut n = 0;
        if held.last().is_some_and(|l| {
            let lk = l.period + l.index as u64;
            lk < k && k - lk <= END_GAP_PERIODS
        }) {
            let mut next: Option<u64> = None;
            for f in &held {
                let fk = f.period + f.index as u64;
                while let Some(x) = next.filter(|&x| x < fk) {
                    self.serial[0] = 1;
                    self.serial[1..].fill(0);
                    self.decode_only(synth.as_deref_mut(), f.verdict);
                    next = Some(x + 1);
                    n += 1;
                }
                self.serial[0] = f.bfi as i16;
                for (d, &b) in self.serial[1..].iter_mut().zip(&f.bits) {
                    *d = b as i16;
                }
                self.decode_only(synth.as_deref_mut(), f.verdict);
                next = Some(fk + 1);
                n += 1;
            }
            // Up to the frame that starts the stretch.
            while let Some(x) = next.filter(|&x| x < k) {
                self.serial[0] = 1;
                self.serial[1..].fill(0);
                self.decode_only(synth.as_deref_mut(), FrameVerdict::Undeclared);
                next = Some(x + 1);
                n += 1;
            }
        }
        held.clear();
        self.held[i] = held;
        n
    }

    fn decode_only<S: Synth + ?Sized>(&mut self, synth: Option<&mut S>, v: FrameVerdict) {
        let Some(d) = synth else { return };
        match v {
            FrameVerdict::Clear => self.totals.to_synth_clear += 1,
            FrameVerdict::Undeclared => self.totals.to_synth_undeclared += 1,
            FrameVerdict::Encrypted => self.totals.to_synth_encrypted += 1,
        }
        d.frame(&mut self.serial, &mut self.pcm16);
    }

    /// Gives `self.serial` to the decoder and appends the frame's audio:
    /// silent for a bad frame without a declaration of clear.
    fn decode<S: Synth + ?Sized>(&mut self, synth: Option<&mut S>, v: FrameVerdict, bfi: bool, s: &mut Stretch) {
        let Some(d) = synth else { return };
        match v {
            FrameVerdict::Clear => self.totals.to_synth_clear += 1,
            FrameVerdict::Undeclared => self.totals.to_synth_undeclared += 1,
            FrameVerdict::Encrypted => self.totals.to_synth_encrypted += 1,
        }
        d.frame(&mut self.serial, &mut self.pcm16);
        s.played += 1;
        let target = if v == FrameVerdict::Undeclared && bfi { 0.0 } else { 1.0 };
        let mut o = [0f32; FRAME_SAMPLES];
        if target == 1.0 && self.gain == 1.0 {
            for (y, &x) in o.iter_mut().zip(&self.pcm16) {
                *y = x as f32 / 32768.0;
            }
        } else {
            for (y, &x) in o.iter_mut().zip(&self.pcm16) {
                self.gain = if target > self.gain { (self.gain + RAMP).min(1.0) } else { (self.gain - RAMP).max(0.0) };
                *y = x as f32 / 32768.0 * self.gain;
            }
        }
        if self.out.len() < MAX_OUT {
            self.out.push(o);
        }
    }
}

/// Leading silence of a stretch, s, so that every later frame is in the
/// buffer before it is due: the bursts of one timeslot come every 56.67 ms
/// with two 30 ms frames, none in frame 18, so a frame of the multiframe's
/// burst index `i` (0..=16) runs up to `i` x 3.33 ms ahead of the frames
/// that follow until the next multiframe; `margin` covers the block
/// granularity of the worker and of the audio.
pub fn lead_s(first_period: u64, margin: f64) -> f64 {
    let burst = (first_period % 34) / 2;
    // Two frames (60 ms) per frame period of 56.67 ms (1.02 s / 18).
    margin + burst as f64 * (0.06 - 1.02 / 18.0)
}

#[cfg(test)]
mod tests {
    use super::*;
    use etere_dsp::tetra_voice::etere_tetra_codec::channel::FRAME_BITS;

    /// A decoder that writes the frame's first bit and a call counter, and
    /// counts its resets.
    #[derive(Default)]
    struct Stub {
        resets: u32,
        frames: Vec<(i16, i16)>,
    }

    impl Synth for Stub {
        fn reset(&mut self) {
            self.resets += 1;
        }
        fn frame(&mut self, serial: &mut [i16; SERIAL_LEN], out: &mut [i16; FRAME_SAMPLES]) {
            self.frames.push((serial[0], serial[1]));
            out.fill(1000 + self.frames.len() as i16);
        }
    }

    fn fr(tn: u8, k: u64, v: FrameVerdict, bfi: bool) -> SpeechFrame {
        let mut bits = [0u8; FRAME_BITS];
        bits[0] = 1;
        SpeechFrame { tn, period: k & !1, index: (k & 1) as u8, bfi, bits, verdict: v, prime: false, cell_clear: false }
    }

    use FrameVerdict::{Clear, Encrypted, Undeclared};

    /// Feeds frames (tn, period, verdict, bfi) at 30 ms per period.
    fn feed(p: &mut Player, d: &mut Stub, frames: &[(u8, u64, FrameVerdict, bool)]) -> usize {
        let mut n = 0;
        for &(tn, k, v, bfi) in frames {
            p.frame(Some(d), k as f64 * 0.03, &fr(tn, k, v, bfi));
            n += p.out.len();
        }
        n
    }

    #[test]
    fn auto_takes_the_first_decodable_slot_and_keeps_it() {
        let mut p = Player::new();
        let mut d = Stub::default();
        // Slot 2 not declared and bad: not taken; slot 3 clear: taken.
        let mut frames = vec![(2, 0, Undeclared, true), (2, 1, Undeclared, true)];
        for k in 2..40 {
            frames.push((3, k, Clear, false));
            frames.push((1, k, Clear, false));
        }
        let n = feed(&mut p, &mut d, &frames);
        assert_eq!(p.current().unwrap().tn, 3);
        assert_eq!(n, 38);
        assert_eq!(d.resets, 1);
        // Slot 3 stops; slot 1 goes on: after the end gap slot 1 is taken
        // with a new reset.
        let frames: Vec<_> = (40..40 + END_GAP_PERIODS + 5).map(|k| (1, k, Clear, false)).collect();
        feed(&mut p, &mut d, &frames);
        p.tick(39.0 * 0.03 + END_GAP_S - 0.01);
        assert_eq!(p.current().unwrap().tn, 3, "slot 3 is kept until its gap is over the end time");
        p.tick(39.0 * 0.03 + END_GAP_S + 0.01);
        assert!(p.current().is_none());
        feed(&mut p, &mut d, &[(1, 70, Clear, false)]);
        assert_eq!(p.current().unwrap().tn, 1);
        assert_eq!(d.resets, 2);
        let ev: Vec<_> = p.events.iter().map(|e| matches!(e, Event::Start(_))).collect();
        assert_eq!(ev, vec![true, false, true]);
        let Event::End(s) = p.events[1] else { panic!() };
        assert_eq!((s.tn, s.received, s.bad, s.filled, s.played), (3, 38, 0, 0, 38));
    }

    #[test]
    fn not_declared_good_frame_starts_and_bad_frames_are_silent() {
        let mut p = Player::new();
        let mut d = Stub::default();
        feed(&mut p, &mut d, &[(4, 10, Undeclared, false)]);
        assert_eq!(p.current().unwrap().tn, 4);
        assert!(p.out[0].iter().all(|&x| x > 0.0));
        p.frame(Some(&mut d), 0.33, &fr(4, 11, Undeclared, true));
        // Ramp down to silence within 5 ms, silent afterwards.
        assert!(p.out[0][..40].iter().any(|&x| x > 0.0));
        assert!(p.out[0][40..].iter().all(|&x| x == 0.0));
        // Declared clear: bad frames go through the decoder's concealment.
        p.frame(Some(&mut d), 0.36, &fr(4, 12, Clear, true));
        assert!(p.out[0][40..].iter().all(|&x| x > 0.0));
        assert_eq!(p.totals.to_synth_undeclared, 2);
        assert_eq!(p.totals.to_synth_clear, 1);
    }

    #[test]
    fn gaps_are_filled_with_bad_frames_and_repeats_dropped() {
        let mut p = Player::new();
        let mut d = Stub::default();
        let n = feed(&mut p, &mut d, &[(1, 100, Clear, false), (1, 101, Clear, false), (1, 103, Clear, false), (1, 103, Clear, false), (1, 102, Clear, false)]);
        assert_eq!(n, 4);
        // The filled period went to the decoder as a bad frame.
        assert_eq!(d.frames, vec![(0, 1), (0, 1), (1, 0), (0, 1)]);
        let s = p.current().unwrap();
        assert_eq!((s.received, s.filled, s.played), (3, 1, 4));
    }

    /// The frames of the traffic before the first decodable one go to the
    /// decoder (after its reset) without output.
    #[test]
    fn earlier_frames_of_the_traffic_prime_the_decoder() {
        let mut p = Player::new();
        let mut d = Stub::default();
        let n = feed(&mut p, &mut d, &[(4, 0, Undeclared, true), (4, 1, Undeclared, true), (4, 3, Undeclared, true), (2, 4, Clear, false), (4, 4, Clear, false)]);
        // Slot 2 was taken first: slot 4's frames are held.
        assert_eq!(p.current().unwrap().tn, 2);
        assert_eq!((n, d.resets), (1, 1));
        p.stop();
        let mut p = Player::new();
        let mut d = Stub::default();
        let n = feed(&mut p, &mut d, &[(4, 0, Undeclared, true), (4, 1, Undeclared, true), (4, 3, Undeclared, true), (4, 5, Clear, false)]);
        assert_eq!(n, 1);
        assert_eq!(d.resets, 1);
        // 0, 1, fill 2, 3, fill 4, then 5 played.
        assert_eq!(d.frames, vec![(1, 1), (1, 1), (1, 0), (1, 1), (1, 0), (0, 1)]);
        assert_eq!(p.current().unwrap().primed, 5);
        assert_eq!(p.current().unwrap().first, 5);
    }

    #[test]
    fn forced_slot_and_change_of_choice() {
        let mut p = Player::new();
        let mut d = Stub::default();
        p.set_choice(2);
        let mut frames = Vec::new();
        for k in 0..10 {
            frames.push((4, k, Clear, false));
        }
        assert_eq!(feed(&mut p, &mut d, &frames), 0);
        assert!(p.current().is_none());
        // Forced slot with bad not-declared frames: played (as silence).
        feed(&mut p, &mut d, &[(2, 10, Undeclared, true)]);
        assert_eq!(p.current().unwrap().tn, 2);
        assert!(p.out[0].iter().all(|&x| x == 0.0));
        // Forcing slot 4 ends it and the next frame of 4 starts with a reset.
        p.set_choice(4);
        assert!(p.current().is_none());
        feed(&mut p, &mut d, &[(4, 11, Clear, false)]);
        assert_eq!(p.current().unwrap().tn, 4);
        assert_eq!(d.resets, 2);
        // Back to automatic: slot 4 is kept.
        p.set_choice(0);
        assert_eq!(p.current().unwrap().tn, 4);
    }

    #[test]
    fn encrypted_frames_never_reach_the_decoder() {
        let mut p = Player::new();
        let mut d = Stub::default();
        p.set_choice(3);
        let n = feed(&mut p, &mut d, &[(3, 0, Encrypted, false), (3, 1, Encrypted, false)]);
        assert_eq!((n, d.frames.len()), (0, 0));
        assert_eq!(p.totals.refused_encrypted, 2);
        assert_eq!(p.totals.to_synth_encrypted, 0);
    }

    #[test]
    fn no_decoder_follows_the_stretches() {
        let mut p = Player::new();
        p.frame(None::<&mut Stub>, 0.0, &fr(4, 0, Clear, false));
        p.frame(None::<&mut Stub>, 0.03, &fr(4, 1, Clear, false));
        assert!(p.out.is_empty());
        let s = p.current().unwrap();
        assert_eq!((s.received, s.played), (2, 0));
    }

    #[test]
    fn lead_covers_the_frame_18_gap() {
        // Bursts of one timeslot: frame f (0..=16) of multiframe m at
        // (18 m + f) x 56.67 ms, carrying periods 34 m + 2 f and + 1.
        for f0 in 0..17u64 {
            let lead = lead_s(2 * f0, 0.0);
            let a0 = f0 as f64 * 0.17 / 3.0;
            let mut worst = f64::INFINITY;
            for m in 0..3u64 {
                for f in 0..17u64 {
                    let p = 34 * m + 2 * f;
                    if p < 2 * f0 {
                        continue;
                    }
                    let arrival = (18 * m + f) as f64 * 0.17 / 3.0 - a0;
                    let due = lead + (p - 2 * f0) as f64 * 0.03;
                    worst = worst.min(due - arrival);
                }
            }
            assert!(worst >= -1e-9, "first burst {f0}: {worst}");
            assert!(worst < 1e-6, "first burst {f0}: lead larger than needed ({worst})");
        }
    }
}
