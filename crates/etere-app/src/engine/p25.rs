//! P25 phase 1 on the tuned channel: the digital worker's side
//! ([`etere_dsp::p25`] does the decoding) and what the window shows.
//!
//! Where it runs ([`active`]): with Decoding on Automatic in NFM, beside
//! DMR and on the samples DMR's front end makes; the setting "P25" forces
//! it, with a front end of its own. The decoder gives the voice of the
//! transmissions declared clear only; nothing else reaches the vocoder.

use etere_dsp::p25::{Note, P25Decoder, P25Event, Talk};
#[cfg(feature = "vocoder")]
use etere_dsp::p25::UNIT_VOICE;
use etere_dsp::{Complex32, Mode};

#[cfg(feature = "vocoder")]
use super::digital::Voice;
use super::digital::{DigitalSetting, EVENTS_KEEP};
use super::items::ItemKind;
use crate::p25test::{self, Teller};

/// P25 stays the system shown this long after its last unit.
const SHOWN_S: f64 = 2.0;
/// Silence before a transmission's voice, samples at 48 kHz (120 ms): its
/// frames arrive nine at a time, every 180 ms and as much later as a block
/// of samples lasts (65 ms at 2 MS/s), and the buffer would run dry between
/// them. Not needed after frames held for their declaration.
#[cfg(feature = "vocoder")]
const LEAD: usize = 5_760;

/// P25 is searched (see the module documentation).
pub fn active(setting: DigitalSetting, mode: Mode) -> bool {
    setting == DigitalSetting::P25 || (setting == DigitalSetting::Auto && mode == Mode::Nfm)
}

/// The header rows.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct View {
    pub shown: bool,
    /// "NAC 293" / "control channel · network ABCDE · system 321 · ...".
    pub identity: String,
    pub call: String,
    pub state: String,
}

/// What a block gave to publish.
#[derive(Default)]
pub struct News {
    /// Lines of the transmissions; lines of the control channel, whose
    /// repeats collapse; messages only counted (line, count).
    pub lines: Vec<(f64, String)>,
    pub repeated: Vec<(f64, String)>,
    pub counted: Vec<(f64, String, u32)>,
    pub items: Vec<ItemKind>,
    #[cfg_attr(feature = "vocoder", allow(dead_code))]
    pub voice_not_played: bool,
}

pub struct P25Part {
    dec: P25Decoder,
    ev: Vec<P25Event>,
    /// Channel time fed to the decoder, s.
    fed: f64,
    alive: Option<f64>,
    teller: Teller,
    /// The transmission followed, or the last one until it is no longer
    /// shown.
    talk: Option<Talk>,
    nac: Option<u16>,
    /// A unit was read since the last call; channel time of the last one,
    /// and of the last control message.
    fresh: bool,
    last: f64,
    control_at: Option<f64>,
    transmissions: u64,
    messages: u64,
    pub published: (View, u64, u64),
    #[cfg(feature = "vocoder")]
    voice: Option<Voice>,
    #[cfg(feature = "vocoder")]
    begun: bool,
}

impl P25Part {
    pub fn new(chan_rate: f64) -> P25Part {
        P25Part {
            dec: P25Decoder::new(chan_rate),
            ev: Vec::with_capacity(16),
            fed: 0.0,
            alive: None,
            teller: Teller::default(),
            talk: None,
            nac: None,
            fresh: false,
            last: f64::MIN,
            control_at: None,
            transmissions: 0,
            messages: 0,
            published: Default::default(),
            #[cfg(feature = "vocoder")]
            voice: None,
            #[cfg(feature = "vocoder")]
            begun: false,
        }
    }

    pub fn locked(&self) -> bool {
        self.dec.locked()
    }

    /// (transmissions, control messages) so far.
    pub fn counts(&self) -> (u64, u64) {
        (self.transmissions, self.messages)
    }

    /// One block of the channel: `freq`, the samples of DMR's front end, or
    /// `None` for a front end of its own. Gives the time, in seconds from
    /// the start of the block, up to which the channel is P25, if that
    /// moved.
    pub fn feed(&mut self, buf: &[Complex32], freq: Option<&[f32]>, chan_rate: f64) -> Option<f64> {
        let start = self.fed;
        self.fed += buf.len() as f64 / chan_rate;
        match freq {
            Some([]) => self.dec.finish(&mut self.ev), // another system has the channel
            Some(f) => self.dec.process_frequency(f, &mut self.ev),
            None => self.dec.process(buf, &mut self.ev),
        }
        let v = self.dec.last_alive();
        if v == self.alive {
            return None;
        }
        self.alive = v;
        self.fresh = true;
        v.map(|v| v - start)
    }

    /// Nothing decoded since the last call, and nothing shown to take off.
    pub fn idle(&self) -> bool {
        self.ev.is_empty() && !self.published.0.shown
    }

    /// The events since the last call; `now`: channel time.
    pub fn news(&mut self, now: f64, #[cfg(feature = "vocoder")] ring: &mut rtrb::Producer<f32>) -> News {
        let mut n = News::default();
        let off = now - self.fed;
        #[cfg(feature = "vocoder")]
        let held = self.ev.iter().filter(|e| matches!(e, P25Event::Voice { .. })).count() > UNIT_VOICE;
        for e in std::mem::take(&mut self.ev) {
            let t = e.time() + off;
            // What is read of a carrier is news of it, before its unit ends.
            self.fresh |= !matches!(e, P25Event::End { .. } | P25Event::Lost { .. });
            match &e {
                P25Event::Found { nac, .. } => {
                    if self.nac != Some(*nac) {
                        self.talk = None;
                    }
                    self.nac = Some(*nac);
                }
                P25Event::Start { talk, .. } => {
                    self.talk = Some(*talk);
                    self.transmissions += 1;
                    #[cfg(feature = "vocoder")]
                    {
                        self.begun = false;
                    }
                }
                P25Event::Talk { talk, .. } => self.talk = Some(*talk),
                P25Event::Voice { frame, .. } => {
                    #[cfg(feature = "vocoder")]
                    {
                        let v = self.voice.get_or_insert_with(Voice::full_rate);
                        if !std::mem::replace(&mut self.begun, true) {
                            v.restart(if held { 0 } else { LEAD }, ring);
                        }
                        v.full(frame.as_ref(), t, ring);
                    }
                    #[cfg(not(feature = "vocoder"))]
                    {
                        let _ = frame;
                        n.voice_not_played = true;
                    }
                }
                P25Event::Message { .. } => {
                    self.messages += 1;
                    self.control_at = Some(now);
                }
                _ => {}
            }
            if let Some(l) = self.teller.line(&e) {
                n.lines.push((t, l));
            }
            for note in self.teller.notes(&e) {
                let line = note.line();
                match note {
                    Note::System(text) => {
                        n.lines.push((t, line));
                        n.items.push(ItemKind::Message { from: String::new(), to: String::new(), text, note: "" });
                    }
                    Note::Traffic { from, to, text } => {
                        n.repeated.push((t, line));
                        n.items.push(ItemKind::Message { from, to, text, note: "" });
                    }
                    Note::Counted { n: k, .. } => match n.counted.iter_mut().find(|c| c.1 == line) {
                        Some(c) => (c.0, c.2) = (t, k),
                        None => n.counted.push((t, line, k)),
                    },
                }
            }
        }
        if std::mem::take(&mut self.fresh) {
            self.last = now;
        }
        n
    }

    /// The header rows at channel time `now`.
    pub fn view(&mut self, now: f64) -> View {
        if now - self.last > SHOWN_S {
            self.talk = None;
            self.nac = None;
            self.control_at = None;
        }
        let Some(nac) = self.nac else { return View::default() };
        let nac = format!("NAC {nac:03X}");
        if self.control_at.is_some_and(|t| now - t <= SHOWN_S) && self.teller.control.is_control() {
            return View { shown: true, identity: format!("control channel · {}", self.teller.control.identity()), ..View::default() };
        }
        match &self.talk {
            Some(t) => View { shown: true, identity: nac, call: p25test::who(t), state: p25test::state(t) },
            None => View { shown: true, identity: nac, ..View::default() },
        }
    }
}

/// "P25 · from 7654321 to group 1234 · voice · NAC 293", "P25 control
/// channel · network ABCDE · ...".
pub fn status_line(identity: &str, call: &str, state: &str) -> String {
    if identity.starts_with("control channel") {
        return format!("P25 {identity}");
    }
    ["P25", call, state, identity].into_iter().filter(|s| !s.is_empty()).collect::<Vec<_>>().join(" · ")
}

/// The line of messages only counted, in its place in the list: updated
/// there, or listed (again) when it is not.
pub fn counted_line(events: &mut std::collections::VecDeque<super::digital::DigitalEvent>, clock: &str, t: f64, line: &str, n: u32) -> bool {
    let text = if n == 1 { line.to_string() } else { format!("{line}: {n} messages, the last at {clock}") };
    if let Some(e) = events.iter_mut().rev().find(|e| e.text.strip_prefix(line).is_some_and(|r| r.is_empty() || r.starts_with(": "))) {
        e.text = text;
        return false;
    }
    if events.len() >= EVENTS_KEEP {
        events.pop_front();
    }
    events.push_back(super::digital::DigitalEvent { clock: clock.to_string(), t, text });
    true
}

#[cfg(test)]
mod tests {
    use super::*;
    use etere_dsp::p25::synth;

    const FS: f64 = 72_000.0;

    /// The units of `u` through a part, block by block: the lines, the
    /// views as they change, and the voice samples.
    fn hear(u: &[Vec<u8>]) -> (Vec<String>, Vec<View>, usize) {
        let mut p = P25Part::new(FS);
        #[cfg(feature = "vocoder")]
        let (mut ring, voice) = rtrb::RingBuffer::new(48_000 * 20);
        let mut x = synth::modulate(&u.concat(), FS, 0.0, false);
        x.resize(x.len() + (3.0 * FS) as usize, Complex32::new(0.0, 0.0));
        let (mut lines, mut views, mut now) = (Vec::new(), vec![View::default()], 0.0);
        for c in x.chunks(500) {
            p.feed(c, None, FS);
            now += c.len() as f64 / FS;
            let n = p.news(
                now,
                #[cfg(feature = "vocoder")]
                &mut ring,
            );
            lines.extend(n.lines.into_iter().chain(n.repeated).map(|l| l.1));
            lines.extend(n.counted.into_iter().map(|c| format!("{} ×{}", c.1, c.2)));
            let v = p.view(now);
            if views.last() != Some(&v) {
                views.push(v);
            }
        }
        #[cfg(feature = "vocoder")]
        let samples = voice.slots();
        #[cfg(not(feature = "vocoder"))]
        let samples = 0;
        (lines, views, samples)
    }

    /// A call of four voice units with silent (or random) frames.
    fn call(alg: u8, options: u8) -> Vec<Vec<u8>> {
        let key = if alg == 0x80 { 0 } else { 0x0A0B };
        let v = [[0u8; 72]; 9];
        let one = synth::voice_unit(0x293, &synth::group_call(options, 1234, 7654321), &v);
        let two = synth::voice_unit(0x293, &synth::encryption(alg, key), &v);
        vec![synth::header(0x293, 0, alg, key, 1234), one.clone(), two.clone(), one, two, synth::end(0x293, None)]
    }

    #[test]
    fn a_clear_call_is_told_and_played() {
        let (lines, views, samples) = hear(&call(0x80, 0x80));
        let voice = if cfg!(feature = "vocoder") { "voice" } else { "clear voice (vocoder not built in)" };
        assert_eq!(
            lines,
            [
                format!("P25 · transmission start: to group 1234 · {voice} · NAC 293"),
                format!("P25 · from 7654321 to group 1234 · emergency · {voice} · NAC 293"),
                format!("P25 · transmission end: from 7654321 to group 1234 · emergency · {voice}: 0.8 s, 36 voice frames of 20 ms · regular end"),
            ]
        );
        let last = &views[views.len() - 2];
        assert_eq!(status_line(&last.identity, &last.call, &last.state), format!("P25 · from 7654321 to group 1234 · emergency · {voice} · NAC 293"));
        assert_eq!(views.last(), Some(&View::default()));
        if cfg!(feature = "vocoder") {
            // The lead, and 36 frames of 20 ms (less the resampler's delay).
            assert!((LEAD_AND_CALL - 200..=LEAD_AND_CALL).contains(&samples), "{samples}");
        }
    }

    const LEAD_AND_CALL: usize = 5_760 + 36 * 960;

    #[test]
    fn an_encrypted_call_is_labelled_and_silent() {
        let (lines, views, samples) = hear(&call(0x84, 0x40));
        assert_eq!(samples, 0);
        assert_eq!(lines[1], "P25 · from 7654321 to group 1234 · encrypted (AES) · key 0A0B · NAC 293");
        assert!(lines.iter().all(|l| l.contains("encrypted (AES)")));
        assert!(views.iter().filter(|v| v.shown && !v.call.is_empty()).all(|v| v.state.starts_with("encrypted (AES)")));
    }

    #[test]
    fn a_control_channel_shows_its_system() {
        let table = 1 << 60 | 5 << 56 | 100 << 32 | 86_000_000;
        let site = 0x321 << 40 | 3 << 32 | 7 << 24 | (1 << 12 | 284) << 8;
        let net = 0xABCDE << 36 | 0x321 << 24;
        let m = [synth::message(0x34, 0, table), synth::message(0x3A, 0, site), synth::message(0x3B, 0, net)];
        let other = [synth::message(0x1F, 0, 1), synth::message(0x1F, 0, 2)];
        let (lines, views, _) = hear(&[synth::control(0x123, &m), synth::control(0x123, &other), synth::control(0x123, &m)]);
        assert_eq!(lines[lines.len() - 3..], ["P25 control channel · network ABCDE · system 321 · site 3-7 · 433.5500 MHz", "P25 · message type 0x1F, not interpreted ×1", "P25 · message type 0x1F, not interpreted ×2"]);
        let v = &views[views.len() - 2];
        assert_eq!(status_line(&v.identity, &v.call, &v.state), "P25 control channel · network ABCDE · system 321 · site 3-7 · 433.5500 MHz");
    }

    #[test]
    fn counted_messages_keep_one_line() {
        let mut ev = std::collections::VecDeque::new();
        assert!(counted_line(&mut ev, "10:00:00", 1.0, "P25 · protected message", 1));
        assert!(counted_line(&mut ev, "10:00:01", 2.0, "P25 · message type 0x1F, not interpreted", 1));
        assert!(!counted_line(&mut ev, "10:00:02", 3.0, "P25 · protected message", 5));
        assert_eq!(ev.len(), 2);
        assert_eq!(ev[0].text, "P25 · protected message: 5 messages, the last at 10:00:02");
    }

    #[test]
    fn searched_in_automatic_only_in_nfm() {
        assert!(active(DigitalSetting::Auto, Mode::Nfm));
        assert!(!active(DigitalSetting::Auto, Mode::Am));
        assert!(active(DigitalSetting::P25, Mode::Usb));
        assert!(!active(DigitalSetting::Dmr, Mode::Nfm));
    }
}
