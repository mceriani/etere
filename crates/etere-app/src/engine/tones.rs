//! Selective tones on the tuned FM voice channel (automatic mode, NFM):
//! the tone detectors of [`etere_dsp::tones`] run in the digital worker on
//! the channel it already gets, while the squelch is open. They never touch
//! the audio: the window shows the tone of the transmission in progress and
//! the calls heard in the last [`SHOWN_S`].
//!
//! The detectors take their own discriminator from the channel samples (the
//! receiver's audio has lost the sub-audible band). A detection session
//! starts at a squelch opening with the last [`PREROLL_S`] of channel kept
//! while closed (the first tone of a call may come before the opening), and
//! ends [`HANG_S`] after the closing (a CTCSS event ends 0.6 s after its
//! tone), when the detectors are flushed. Not where another decoder owns the
//! channel: the small devices' bands, the radiosonde band, and while DMR,
//! TETRA or NXDN is recognised.
//!
//! The 300 Bd telemetry decoder ([`etere_dsp::tlm300`]) runs in the same
//! sessions on the detectors' own discriminator audio (their voice branch),
//! and also while the squelch stays closed but the worker's channel gate
//! sees something on the channel ([`TLM_HANG_S`] after it): the noise
//! squelch stays closed on weak answers and on FSK at 2025/2225 Hz, which
//! it takes for noise. Then a front end of its own makes the audio. Its gate
//! costs four Goertzel bins per sample and starts the demodulators only on a
//! steady mark tone. Its messages are handed to the worker
//! ([`TonePart::tlm_out`]), which publishes them as the data decoders'.

use std::collections::VecDeque;

use etere_dsp::data::DataEvent;
use etere_dsp::ism::tuned as ism_tuned;
use etere_dsp::tlm300::{self, Tlm300, TlmEvent};
use etere_dsp::tones::detector::{ToneDetector, ToneEvent};
use etere_dsp::tones::{ToneFrontEnd, ToneSamples};
use etere_dsp::tones::tables::CTCSS;
use etere_dsp::tones::voice::VoiceEvent;
use etere_dsp::Complex32;

use super::digital::{DigitalEvent, DigitalSetting, DigitalShared, EVENTS_KEEP};

/// Channel kept while the squelch is closed, fed at the opening, s.
pub const PREROLL_S: f64 = 0.3;
/// The detectors keep running this long after the squelch closed, s.
pub const HANG_S: f64 = 1.0;
/// The telemetry decoder keeps running this long after the tone session
/// ended and the channel gate closed, s.
pub const TLM_HANG_S: f64 = 1.0;
/// A call (5 tones, DTMF, 1750 Hz) stays in the panel's header this long, s.
pub const SHOWN_S: f64 = 10.0;

/// The tone detectors run on the tuned channel: automatic mode, NFM, not
/// where another decoder owns the channel.
pub fn active(setting: DigitalSetting, nfm: bool, tuned_hz: f64) -> bool {
    setting == DigitalSetting::Auto && nfm && !ism_tuned::in_band(tuned_hz) && !super::sonde::in_band(tuned_hz)
}

/// A call heard on the channel (shown for [`SHOWN_S`]).
#[derive(Clone, Debug, PartialEq)]
pub struct ToneNote {
    /// "selective call ZVEI-2 12345", "DTMF 123", "nota a 1750 Hz".
    pub text: String,
    /// Wall clock when it was heard, s since 1970.
    pub unix_s: f64,
}

/// What the window shows of the tones of the tuned channel.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct ToneView {
    /// The CTCSS tone of the transmission in progress, Hz (nominal).
    pub ctcss_hz: Option<f32>,
    /// The DCS code of the transmission in progress ("D023N").
    pub dcs: Option<String>,
    /// Calls heard, newest last (at most 4).
    pub notes: Vec<ToneNote>,
    /// Events per kind: CTCSS, DCS, 5 tones, DTMF, 1750 Hz (test output).
    pub counts: [u64; 5],
}

/// "114.8".
fn hz_text(hz: f32) -> String {
    format!("{hz:.1}")
}

impl ToneView {
    /// The continuous tone or code: "tone 114.8 Hz (CTCSS)", "DCS code D023N".
    pub fn tone_parts(&self) -> Vec<String> {
        let mut p = Vec::new();
        if let Some(hz) = self.ctcss_hz {
            p.push(format!("tone {} Hz (CTCSS)", hz_text(hz)));
        }
        if let Some(c) = &self.dcs {
            p.push(format!("DCS code {c}"));
        }
        p
    }

    /// The calls of the last [`SHOWN_S`] at `now` (newest first), with their
    /// age ("selective call ZVEI-2 12345, 3 s ago") or without.
    pub fn note_parts(&self, now: f64, age: bool) -> Vec<String> {
        self.notes
            .iter()
            .rev()
            .filter(|n| now - n.unix_s < SHOWN_S)
            .map(|n| if age { format!("{}, {} s ago", n.text, (now - n.unix_s).max(0.0).floor() as u64) } else { n.text.clone() })
            .collect()
    }

    /// Something to show at `now` (otherwise the header stays as without tones).
    pub fn shown(&self, now: f64) -> bool {
        self.ctcss_hz.is_some() || self.dcs.is_some() || self.notes.iter().any(|n| now - n.unix_s < SHOWN_S)
    }
}

/// The text of a call for the header and the event list, if it is one.
fn note_text(e: &ToneEvent) -> Option<(String, String)> {
    match e {
        ToneEvent::Voice(VoiceEvent::Selcall(s)) => Some((format!("selective call {} {}", s.standard.name(), s.digits), format!("Selective call {} {}", s.standard.name(), s.digits))),
        ToneEvent::Voice(VoiceEvent::Dtmf(d)) => Some((format!("DTMF {}", d.digits), format!("DTMF digits {} (detector proven only on built signals)", d.digits))),
        ToneEvent::Voice(VoiceEvent::Burst(_)) => Some(("1750 Hz tone".to_string(), "1750 Hz tone (detector proven only on built signals)".to_string())),
        _ => None,
    }
}

fn kind_index(e: &ToneEvent) -> usize {
    match e {
        ToneEvent::Ctcss(_) => 0,
        ToneEvent::Dcs(_) => 1,
        ToneEvent::Voice(VoiceEvent::Selcall(_)) => 2,
        ToneEvent::Voice(VoiceEvent::Dtmf(_)) => 3,
        ToneEvent::Voice(VoiceEvent::Burst(_)) => 4,
    }
}

/// The tone detectors of one channel (worker side).
pub(super) struct TonePart {
    pub gen: u64,
    chan_rate: f64,
    /// Stream time of the channel's first sample, s (test output).
    t0: f64,
    tuned_hz: f64,
    det: Option<ToneDetector>,
    /// Channel time of the session's first sample, s.
    session_t0: f64,
    hang_left: f64,
    kept: VecDeque<Vec<Complex32>>,
    kept_s: f64,
    free: Vec<Vec<Complex32>>,
    ev: Vec<ToneEvent>,
    /// What the report shows now: CTCSS tone index, DCS label.
    shown: (Option<usize>, Option<String>),
    /// The telemetry decoder, its front end while no tone session runs, the
    /// channel time of its first sample and its hang, s.
    tlm: Option<Tlm300>,
    tlm_fe: Option<(ToneFrontEnd, ToneSamples)>,
    tlm_t0: f64,
    tlm_hang: f64,
    tlm_ev: Vec<TlmEvent>,
    /// Telemetry events in channel time, for the worker to publish.
    pub tlm_out: Vec<DataEvent>,
    /// Telemetry messages and undecoded frames of this channel so far.
    tlm_valid: u64,
    tlm_failed: u64,
}

impl TonePart {
    pub fn new(gen: u64, chan_rate: f64, t0: f64, tuned_hz: f64) -> TonePart {
        TonePart {
            gen,
            chan_rate,
            t0,
            tuned_hz,
            det: None,
            session_t0: 0.0,
            hang_left: 0.0,
            kept: VecDeque::with_capacity(16),
            kept_s: 0.0,
            free: Vec::new(),
            ev: Vec::with_capacity(8),
            shown: (None, None),
            tlm: None,
            tlm_fe: None,
            tlm_t0: 0.0,
            tlm_hang: 0.0,
            tlm_ev: Vec::new(),
            tlm_out: Vec::new(),
            tlm_valid: 0,
            tlm_failed: 0,
        }
    }

    /// One channel block starting at channel time `t` (s). `eligible`: the
    /// detectors may run on this channel now; `sq_open`: the squelch was
    /// open during the block; `occupied`: the worker's channel gate saw
    /// something in it (the telemetry runs then too).
    pub fn block(&mut self, buf: &[Complex32], t: f64, eligible: bool, sq_open: bool, occupied: bool, shared: &DigitalShared) {
        let dur = buf.len() as f64 / self.chan_rate;
        if !eligible {
            self.end_session(shared);
            self.end_tlm();
            self.drop_kept();
            return;
        }
        if sq_open && self.det.is_none() {
            let mut det = ToneDetector::new(self.chan_rate);
            self.session_t0 = t - self.kept_s;
            // A telemetry decoder not running yet starts with the session
            // (pre-roll included); a running one goes on with its audio.
            let mut fresh = self.tlm.is_none().then(|| Tlm300::new(det.front_end().voice_rate()));
            while let Some(k) = self.kept.pop_front() {
                det.process(&k, &mut self.ev);
                if let Some(tlm) = fresh.as_mut() {
                    tlm.process(&det.last_samples().voice, &mut self.tlm_ev);
                }
                self.free.push(k);
            }
            self.kept_s = 0.0;
            self.det = Some(det);
            if fresh.is_some() {
                self.tlm = fresh;
                self.tlm_t0 = self.session_t0;
            }
        }
        match self.det.as_mut() {
            Some(det) => {
                det.process(buf, &mut self.ev);
                if let Some(tlm) = self.tlm.as_mut() {
                    tlm.process(&det.last_samples().voice, &mut self.tlm_ev);
                }
                self.tlm_fe = None;
                self.tlm_hang = TLM_HANG_S;
                self.take_tlm();
                if sq_open {
                    self.hang_left = HANG_S;
                } else {
                    self.hang_left -= dur;
                }
                if self.hang_left <= 0.0 {
                    self.end_session(shared);
                } else {
                    self.publish(shared);
                }
            }
            None => {
                self.keep(buf, dur);
                self.tlm_alone(buf, t, dur, occupied);
            }
        }
    }

    /// The telemetry decoder without a tone session: its own front end,
    /// while the channel gate sees something and [`TLM_HANG_S`] after.
    fn tlm_alone(&mut self, buf: &[Complex32], t: f64, dur: f64, occupied: bool) {
        if occupied {
            self.tlm_hang = TLM_HANG_S;
        } else {
            self.tlm_hang -= dur;
        }
        if self.tlm.is_none() {
            if !occupied {
                return;
            }
            let fe = ToneFrontEnd::new(self.chan_rate);
            self.tlm = Some(Tlm300::new(fe.voice_rate()));
            self.tlm_fe = Some((fe, ToneSamples::default()));
            self.tlm_t0 = t;
        }
        let rate = self.chan_rate;
        let (fe, s) = self.tlm_fe.get_or_insert_with(|| (ToneFrontEnd::new(rate), ToneSamples::default()));
        s.clear();
        fe.process(buf, s);
        if let Some(tlm) = self.tlm.as_mut() {
            tlm.process(&s.voice, &mut self.tlm_ev);
        }
        if self.tlm_hang <= 0.0 {
            self.end_tlm();
        }
        self.take_tlm();
    }

    /// Flushes the telemetry decoder (the messages it still holds).
    fn end_tlm(&mut self) {
        if let Some(mut tlm) = self.tlm.take() {
            tlm.finish(&mut self.tlm_ev);
            self.take_tlm();
        }
        self.tlm_fe = None;
        self.tlm_hang = 0.0;
    }

    fn keep(&mut self, buf: &[Complex32], dur: f64) {
        let mut b = self.free.pop().unwrap_or_default();
        b.clear();
        b.extend_from_slice(buf);
        self.kept.push_back(b);
        self.kept_s += dur;
        while self.kept_s > PREROLL_S + 1e-9 {
            let Some(k) = self.kept.pop_front() else { break };
            self.kept_s -= k.len() as f64 / self.chan_rate;
            self.free.push(k);
        }
        if self.kept.is_empty() {
            self.kept_s = 0.0;
        }
    }

    fn drop_kept(&mut self) {
        while let Some(k) = self.kept.pop_front() {
            self.free.push(k);
        }
        self.kept_s = 0.0;
    }

    /// The telemetry events of the session, to channel time.
    fn take_tlm(&mut self) {
        for e in self.tlm_ev.drain(..) {
            match &e {
                TlmEvent::Message(_) => self.tlm_valid += 1,
                TlmEvent::Undecoded { .. } => self.tlm_failed += 1,
            }
            let mut d = tlm300::data_event(&e);
            d.time += self.tlm_t0;
            self.tlm_out.push(d);
        }
    }

    /// New telemetry events wait for the worker.
    pub fn tlm_changed(&self) -> bool {
        !self.tlm_out.is_empty()
    }

    /// (messages, undecoded frames) of this channel.
    pub fn tlm_counts(&self) -> (u64, u64) {
        (self.tlm_valid, self.tlm_failed)
    }

    /// Flushes the detectors (their last events) and clears the live state.
    pub fn end_session(&mut self, shared: &DigitalShared) {
        if let Some(mut det) = self.det.take() {
            det.finish(&mut self.ev);
            self.publish(shared);
            self.hang_left = 0.0;
        }
        if self.shown != (None, None) {
            self.shown = (None, None);
            let mut rep = shared.lock();
            rep.tones.ctcss_hz = None;
            rep.tones.dcs = None;
            rep.seq += 1;
        }
    }

    /// Events and the live tone to the report (only when something changed).
    fn publish(&mut self, shared: &DigitalShared) {
        let live = match &self.det {
            Some(d) => (d.detectors.open_ctcss(), d.detectors.open_dcs().map(|c| c.names[0].label())),
            None => (None, None),
        };
        if self.ev.is_empty() && live == self.shown {
            return;
        }
        let (clock, unix) = (super::digital::clock(), super::items::unix_now());
        if !self.ev.is_empty() {
            if let Some(v) = shared.test_log.lock().unwrap_or_else(|p| p.into_inner()).as_mut() {
                for e in &self.ev {
                    let (h, m) = crate::tonetest::event_lines(e, self.tuned_hz / 1e6, self.t0 + self.session_t0);
                    v.push(format!("[tone {:.2} s] {h}", self.t0 + self.session_t0 + e.start_s()));
                    v.push(m);
                }
            }
        }
        let mut rep = shared.lock();
        for e in self.ev.drain(..) {
            rep.tones.counts[kind_index(&e)] += 1;
            let Some((note, line)) = note_text(&e) else { continue };
            rep.tones.notes.push(ToneNote { text: note, unix_s: unix });
            if rep.tones.notes.len() > 4 {
                rep.tones.notes.remove(0);
            }
            if rep.events.len() >= EVENTS_KEEP {
                rep.events.pop_front();
            }
            rep.events.push_back(DigitalEvent { clock: clock.clone(), t: self.session_t0 + e.start_s(), text: line });
            rep.events_total += 1;
        }
        if live != self.shown {
            rep.tones.ctcss_hz = live.0.map(|i| CTCSS[i].hz);
            rep.tones.dcs.clone_from(&live.1);
            self.shown = live;
        }
        rep.seq += 1;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn activation_and_texts() {
        assert!(active(DigitalSetting::Auto, true, 162.386e6));
        assert!(active(DigitalSetting::Auto, true, 145.6e6));
        assert!(!active(DigitalSetting::Auto, false, 162.386e6));
        assert!(!active(DigitalSetting::Dmr, true, 162.386e6));
        assert!(!active(DigitalSetting::Auto, true, 433.92e6));
        assert!(!active(DigitalSetting::Auto, true, 404.9e6));
        let mut v = ToneView { ctcss_hz: Some(114.8), ..Default::default() };
        assert_eq!(v.tone_parts(), vec!["tone 114.8 Hz (CTCSS)".to_string()]);
        assert!(v.shown(0.0));
        v.ctcss_hz = None;
        assert!(!v.shown(0.0));
        v.notes.push(ToneNote { text: "selective call ZVEI-2 12345".into(), unix_s: 100.0 });
        assert_eq!(v.note_parts(103.4, true), vec!["selective call ZVEI-2 12345, 3 s ago".to_string()]);
        assert!(v.shown(109.9));
        assert!(!v.shown(110.0));
        assert!(v.note_parts(110.0, true).is_empty());
    }

    /// A made-up telemetry frame on a carrier: read with the squelch closed
    /// while the channel gate is open, and when the squelch opens mid-frame;
    /// nothing while neither is open.
    #[test]
    fn telemetry_without_squelch() {
        use etere_dsp::tlm300::synth::{frame, Burst, Gen};
        use etere_dsp::tlm300::{Pair, CHANNEL_RATE};
        let rate = CHANNEL_RATE;
        let mut g = Gen::new(rate, 11);
        g.silence(0.5);
        g.burst(&Burst::new(Pair::High, frame(0x16, [0x12, 0x34], 0x05, &[0x42])));
        g.silence(3.5);
        let iq = g.fm(0.0, Some(30.0));
        // (occupied, squelch open from this time on, s)
        for (occupied, sq_from, want) in [(true, f64::INFINITY, 1), (true, 1.2, 1), (false, f64::INFINITY, 0)] {
            let shared = DigitalShared::new();
            let mut p = TonePart::new(1, rate, 0.0, 162.0e6);
            let n = (rate * 0.02) as usize;
            let mut t = 0.0;
            for c in iq.chunks(n) {
                p.block(c, t, true, t >= sq_from, occupied, &shared);
                t += c.len() as f64 / rate;
            }
            p.end_session(&shared);
            p.end_tlm();
            assert_eq!(p.tlm_counts(), (want, 0), "occupied {occupied}, squelch from {sq_from} s");
            if want == 1 {
                assert!((p.tlm_out[0].time - 1.1).abs() < 0.1, "time {}", p.tlm_out[0].time);
            }
        }
    }
}
