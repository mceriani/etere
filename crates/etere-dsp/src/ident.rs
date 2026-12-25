//! Identification of a logged signal from several short snapshots: what
//! each snapshot said ([`Snap`]) and the settled verdict ([`Tally`]).
//! Fixed size and `Copy`, so it lives inside [`crate::LogEntry`].
//!
//! Settling rule: two snapshots that agree and are more than half of the
//! results so far, or one very confident snapshot, settle the type (a
//! verdict two snapshots out of five gave does not; it would flip with the
//! moments the snapshots happen to catch); after [`MAX_SNAPS`] snapshots without that, the most
//! frequent result if it holds at least half of them, otherwise "unknown".
//! A snapshot in which the signal was no longer there is counted apart and
//! never blocks later ones. An analogue voice result outranks a settled
//! carrier or "unknown": a station heard idle and then speaking is a voice.
//! Voice FM / AM results carry measured speech (confidence 100, so one
//! settles); modulation without speech so far stays open for further
//! snapshots until the speech analysis gives up on it.
//! Telemetry at 300 Bd is not a snapshot result: a snapshot is shorter than
//! any message and only hints at the modem; the name comes from a message
//! with a valid checksum heard by a listening ([`Tally::note_telemetry`]). It
//! outranks everything but measured speech and a system's sync words.

/// What one snapshot found.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Default)]
#[repr(u8)]
pub enum Ident {
    #[default]
    None,
    /// Analogue voice: narrow FM, AM, broadcast FM, single sideband.
    VoiceFm,
    VoiceAm,
    BroadcastFm,
    VoiceSsb,
    /// Digital voice systems recognised by their sync words.
    Dmr,
    Dpmr,
    Nxdn,
    Tetra,
    /// Digital, not a known system (`extra` = symbol rate, Hz, 0 unknown).
    Digital,
    /// A steady line without modulation.
    Carrier,
    /// Analysed, fits nothing.
    Unknown,
    /// Analogue FM / AM modulation in which no speech has been measured
    /// (yet): `extra` = audio analysed for speech so far, tenths of a
    /// second. Voice (`VoiceFm` / `VoiceAm`) needs measured speech, see
    /// [`crate::speech`].
    ModulationFm,
    ModulationAm,
    /// Telemetry at 300 baud: a message with a valid checksum was read (see
    /// [`crate::tlm300`]). Only as a settled verdict.
    Telemetry,
    /// P25 phase 1, by its sync word and network identifier.
    P25,
}

impl Ident {
    /// Something one can listen to with Etere.
    pub fn listenable(self) -> bool {
        matches!(self, Ident::VoiceFm | Ident::VoiceAm | Ident::BroadcastFm | Ident::VoiceSsb)
    }

    pub fn digital(self) -> bool {
        matches!(self, Ident::Dmr | Ident::Dpmr | Ident::Nxdn | Ident::P25 | Ident::Tetra | Ident::Digital | Ident::Telemetry)
    }
}

/// One snapshot result. `extra`: DMR = colour code + 1 in the low 5 bits
/// (0 = not read), [`DMR_VOICE_FLAG`], [`DMR_CLEAR_FLAG`],
/// [`DMR_ENCRYPTED_FLAG`] and the sync kind code << 8; Digital = symbol rate, Hz
/// (the four-level ones flagged in bit 15); Tetra = network identity code
/// ([`crate::tetra::network_code`], 0 = not read); others 0.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub struct Snap {
    pub ident: Ident,
    /// 0..=100.
    pub confidence: u8,
    pub extra: u16,
}

/// Results kept per entry.
pub const MAX_SNAPS: usize = 6;
/// A single snapshot at least this confident settles the type.
pub const VERY_CONFIDENT: u8 = 90;
/// Results after which a generic digital verdict is final.
pub const DIGITAL_FINAL_RESULTS: usize = 4;
/// Speech analysis given up on a row (tenths of a second, see
/// [`crate::speech::MAX_SECONDS`]).
pub const SPEECH_GIVEN_UP_TENTHS: u16 = (crate::speech::MAX_SECONDS * 10.0) as u16;
/// Bit of `Snap::extra` marking a four-level FSK rate (Digital).
pub const FOUR_LEVEL_FLAG: u16 = 0x8000;
/// Bit of `Snap::extra` (DMR): a voice sync proven in the snapshot (see
/// [`crate::fsk4::Fsk4Detection::voice`]).
pub const DMR_VOICE_FLAG: u16 = 0x20;
/// DMR: the colour code + 1 (0 = not read).
const DMR_COLOUR_MASK: u16 = 0x1F;
/// Bits of `Snap::extra` (DMR): a voice call LC (voice header, terminator
/// or embedded LC) read with a valid checksum in the snapshot declared the
/// call in clear / encrypted (its privacy service option). Nothing else
/// sets them.
pub const DMR_CLEAR_FLAG: u16 = 0x40;
pub const DMR_ENCRYPTED_FLAG: u16 = 0x80;
/// The DMR flags that belong to the row, not to the representative value.
const DMR_ROW_FLAGS: u16 = DMR_VOICE_FLAG | DMR_CLEAR_FLAG | DMR_ENCRYPTED_FLAG;

/// The settled verdict.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Settled {
    pub ident: Ident,
    /// Representative extra (see [`Snap`]): the most frequent among the
    /// agreeing snapshots; a symbol rate only when they agree within 3 %.
    pub extra: u16,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub struct Tally {
    snaps: [Snap; MAX_SNAPS],
    /// Snapshots with a result (also beyond the stored ones).
    results: u8,
    /// Snapshots in which the signal was not there.
    absent: u8,
    /// Index of the next slot to overwrite once full.
    next: u8,
    /// Audio analysed for speech, tenths of a second (the largest reported
    /// by a modulation result).
    speech_tenths: u16,
    /// A DMR voice sync was proven in any snapshot so far (also beyond the
    /// stored ones): kept for good.
    dmr_voice: bool,
    /// A checksum-valid voice LC declared a call in clear / encrypted in
    /// any snapshot so far: kept for good.
    dmr_clear: bool,
    dmr_encrypted: bool,
    /// A snapshot heard the 300 Bd modem ([`crate::tlm300::Hint::Modem`]):
    /// worth a listening.
    tlm_hint: bool,
    /// A telemetry message with a valid checksum was read on the row.
    telemetry: bool,
}

impl Tally {
    /// Adds a result; `Ident::None` counts as "not there".
    pub fn add(&mut self, s: Snap) {
        if s.ident == Ident::None {
            self.absent = self.absent.saturating_add(1);
            return;
        }
        if matches!(s.ident, Ident::ModulationFm | Ident::ModulationAm) {
            self.speech_tenths = self.speech_tenths.max(s.extra);
        }
        if s.ident == Ident::Dmr {
            self.dmr_voice |= s.extra & DMR_VOICE_FLAG != 0;
            self.dmr_clear |= s.extra & DMR_CLEAR_FLAG != 0;
            self.dmr_encrypted |= s.extra & DMR_ENCRYPTED_FLAG != 0;
        }
        let i = if (self.results as usize) < MAX_SNAPS { self.results as usize } else { self.next as usize };
        self.snaps[i] = s;
        if self.results as usize >= MAX_SNAPS {
            self.next = ((self.next as usize + 1) % MAX_SNAPS) as u8;
        }
        self.results = self.results.saturating_add(1);
    }

    /// Stored results, oldest first is not guaranteed after wrap-around.
    pub fn snaps(&self) -> &[Snap] {
        &self.snaps[..(self.results as usize).min(MAX_SNAPS)]
    }

    pub fn results(&self) -> u32 {
        self.results as u32
    }

    pub fn absent(&self) -> u32 {
        self.absent as u32
    }

    /// A DMR voice sync was seen in any of the snapshots.
    pub fn dmr_voice(&self) -> bool {
        self.dmr_voice
    }

    /// Calls declared in clear / encrypted by a checksum-valid voice LC in
    /// any of the snapshots (see [`DMR_CLEAR_FLAG`]).
    pub fn dmr_privacy(&self) -> (bool, bool) {
        (self.dmr_clear, self.dmr_encrypted)
    }

    /// A snapshot heard the telemetry modem.
    pub fn tlm_hint(&self) -> bool {
        self.tlm_hint
    }

    pub fn note_tlm_hint(&mut self) {
        self.tlm_hint = true;
    }

    /// A telemetry message with a valid checksum was read on the row (also
    /// when measured speech keeps it a voice row).
    pub fn telemetry(&self) -> bool {
        self.telemetry
    }

    pub fn note_telemetry(&mut self) {
        self.telemetry = true;
    }

    /// Worth a telemetry listening: hinted, nothing read yet, and not a
    /// system known by its sync words.
    pub fn wants_tlm_listening(&self) -> bool {
        self.tlm_hint && !self.telemetry && !self.settled().is_some_and(|s| matches!(s.ident, Ident::Dmr | Ident::Dpmr | Ident::Nxdn | Ident::P25 | Ident::Tetra))
    }

    /// Audio analysed for speech without finding it, seconds.
    pub fn speech_seconds(&self) -> f32 {
        self.speech_tenths as f32 / 10.0
    }

    /// Two tallies of the same emission logged twice: the one with more
    /// results wins, the absences add up.
    pub fn merge(&mut self, o: &Tally) {
        let tenths = self.speech_tenths.max(o.speech_tenths);
        let voice = self.dmr_voice || o.dmr_voice;
        let (clear, encrypted) = (self.dmr_clear || o.dmr_clear, self.dmr_encrypted || o.dmr_encrypted);
        let (hint, telemetry) = (self.tlm_hint || o.tlm_hint, self.telemetry || o.telemetry);
        if o.results > self.results {
            let absent = self.absent.saturating_add(o.absent);
            *self = *o;
            self.absent = absent;
        } else {
            self.absent = self.absent.saturating_add(o.absent);
        }
        self.speech_tenths = tenths;
        self.dmr_voice = voice;
        self.dmr_clear = clear;
        self.dmr_encrypted = encrypted;
        self.tlm_hint = hint;
        self.telemetry = telemetry;
    }

    /// The settled verdict, if any (see the module documentation).
    pub fn settled(&self) -> Option<Settled> {
        let s = self.snaps();
        let telemetry = self.telemetry.then_some(Settled { ident: Ident::Telemetry, extra: 0 });
        if s.is_empty() {
            return telemetry;
        }
        let count = |id: Ident| s.iter().filter(|x| same(x, id)).count();
        let extra_of = |id: Ident| representative_extra(s, id);
        // Analogue voice first: two agreeing, more than half of the results
        // other than carriers (a station heard idle shows its carrier), or
        // one very confident.
        let carriers = count(Ident::Carrier);
        let mut voice: Option<(Ident, usize)> = None;
        for id in [Ident::VoiceFm, Ident::VoiceAm, Ident::BroadcastFm, Ident::VoiceSsb] {
            let n = count(id);
            let sure = s.iter().any(|x| x.ident == id && x.confidence >= VERY_CONFIDENT);
            let agreed = n >= 2 && 2 * n > s.len() - carriers;
            // On a telemetry channel only measured speech is a voice.
            if self.telemetry && !(sure && id == Ident::VoiceFm) {
                continue;
            }
            if (agreed || sure) && voice.is_none_or(|v| n > v.1) {
                voice = Some((id, n));
            }
        }
        if let Some((id, _)) = voice {
            return Some(Settled { ident: id, extra: 0 });
        }
        // A system recognised by its sync words (very confident) outranks
        // generic digital results: a mobile's snapshot without the sync
        // burst only shows four-level FSK.
        if let Some(x) = s.iter().filter(|x| x.confidence >= VERY_CONFIDENT && matches!(x.ident, Ident::Dmr | Ident::Dpmr | Ident::Nxdn | Ident::P25 | Ident::Tetra)).max_by_key(|x| x.confidence) {
            return Some(Settled { ident: x.ident, extra: extra_of(x.ident) });
        }
        if telemetry.is_some() {
            return telemetry;
        }
        // Then the rest: two agreeing (the most frequent kind) or one very
        // confident.
        let mut best: Option<(Ident, usize)> = None;
        for x in s {
            let n = count(x.ident);
            if best.is_none_or(|b| n > b.1) {
                best = Some((x.ident, n));
            }
        }
        let (id, n) = best?;
        if n >= 2 && 2 * n > s.len() {
            return Some(Settled { ident: id, extra: extra_of(id) });
        }
        if let Some(x) = s.iter().filter(|x| x.confidence >= VERY_CONFIDENT && !x.ident.listenable()).max_by_key(|x| x.confidence) {
            return Some(Settled { ident: x.ident, extra: x.extra });
        }
        if self.results as usize >= MAX_SNAPS {
            return Some(if n * 2 >= MAX_SNAPS { Settled { ident: id, extra: extra_of(id) } } else { Settled { ident: Ident::Unknown, extra: 0 } });
        }
        None
    }

    /// Settled with a type worth no further snapshot: anything but a
    /// carrier or "unknown" (those may still turn out to be a voice heard
    /// idle), modulation still being analysed for speech or, before
    /// [`DIGITAL_FINAL_RESULTS`] results, generic digital (a later snapshot
    /// may catch the sync word of a known system) and DMR without its colour
    /// code (a later one often reads it). Telemetry stays open too:
    /// its channels are shared with DMR and voice (162.386 MHz: telemetry,
    /// then a DMR repeater 50 s later), and both outrank it.
    pub fn final_type(&self) -> bool {
        self.settled().is_some_and(|x| match x.ident {
            Ident::Carrier | Ident::Unknown | Ident::Telemetry => false,
            Ident::ModulationFm | Ident::ModulationAm => self.speech_tenths >= SPEECH_GIVEN_UP_TENTHS,
            Ident::Digital => self.results as usize >= DIGITAL_FINAL_RESULTS,
            Ident::Dmr => x.extra & DMR_COLOUR_MASK != 0 || self.results as usize >= DIGITAL_FINAL_RESULTS,
            _ => true,
        })
    }
}

/// The classifier kind closest to a snapshot result (single sideband is
/// reported as upper sideband; digital systems as `Digital`).
pub fn signal_kind(id: Ident) -> crate::classify::SignalKind {
    use crate::classify::SignalKind as K;
    match id {
        Ident::VoiceFm | Ident::ModulationFm => K::Nfm,
        Ident::VoiceAm | Ident::ModulationAm => K::Am,
        Ident::BroadcastFm => K::Wfm,
        Ident::VoiceSsb => K::Usb,
        Ident::Tetra => K::Tetra,
        Ident::Dmr | Ident::Dpmr | Ident::Nxdn | Ident::P25 | Ident::Digital | Ident::Telemetry => K::Digital,
        Ident::Carrier => K::Carrier,
        Ident::Unknown | Ident::None => K::Unknown,
    }
}

fn same(x: &Snap, id: Ident) -> bool {
    x.ident == id
}

/// The `extra` most often seen among results of `id`. Symbol rates (Digital)
/// are representative only when every one is within 3 % of their median.
fn representative_extra(s: &[Snap], id: Ident) -> u16 {
    // The DMR voice flag is the row's (`Tally::dmr_voice`), not part of
    // the representative value.
    let strip = if id == Ident::Dmr { DMR_ROW_FLAGS } else { 0 };
    let mut v: Vec<u16> = s.iter().filter(|x| x.ident == id).map(|x| x.extra & !strip).collect();
    if v.is_empty() {
        return 0;
    }
    // DMR: the colour code of the snapshots that read one.
    if id == Ident::Dmr && v.iter().any(|&e| e & DMR_COLOUR_MASK != 0) {
        v.retain(|&e| e & DMR_COLOUR_MASK != 0);
    }
    // TETRA: the network identity (code) of the snapshots that read one.
    if id == Ident::Tetra {
        v.retain(|&e| e != 0);
        if v.is_empty() {
            return 0;
        }
    }
    if id == Ident::Digital {
        let mut r: Vec<u16> = v.iter().map(|e| e & !FOUR_LEVEL_FLAG).filter(|&e| e > 0).collect();
        if r.is_empty() {
            return 0;
        }
        r.sort_unstable();
        // The largest group of rates within 3 % of one another; it must
        // hold at least two results and more than half of them.
        let near = |a: u16, b: u16| (a as f64 - b as f64).abs() <= 0.03 * a.max(b) as f64;
        let Some(&c) = r.iter().max_by_key(|&&x| r.iter().filter(|&&y| near(x, y)).count()) else { return 0 };
        let group: Vec<u16> = r.iter().copied().filter(|&y| near(c, y)).collect();
        if group.len() < 2.min(r.len()) || (r.len() > 1 && group.len() * 2 <= r.len()) {
            return 0;
        }
        let m = group[(group.len() - 1) / 2];
        let four = v.iter().any(|e| e & FOUR_LEVEL_FLAG != 0);
        return m | if four { FOUR_LEVEL_FLAG } else { 0 };
    }
    if id == Ident::Dmr {
        // Prefer a read colour code.
        let with_cc: Vec<u16> = v.iter().copied().filter(|e| e & 0x1F != 0).collect();
        if !with_cc.is_empty() {
            return mode(&with_cc);
        }
    }
    mode(&v)
}

fn mode(v: &[u16]) -> u16 {
    let mut best = (v[0], 0);
    for &x in v {
        let n = v.iter().filter(|&&y| y == x).count();
        if n > best.1 {
            best = (x, n);
        }
    }
    best.0
}

#[cfg(test)]
mod tests {
    use super::*;

    fn snap(ident: Ident, confidence: u8) -> Snap {
        Snap { ident, confidence, extra: 0 }
    }

    #[test]
    fn settling() {
        let mut t = Tally::default();
        assert_eq!(t.settled(), None);
        t.add(snap(Ident::None, 0));
        assert_eq!((t.absent(), t.results()), (1, 0));
        t.add(snap(Ident::VoiceFm, 60));
        assert_eq!(t.settled(), None, "one snapshot of moderate confidence");
        t.add(snap(Ident::Unknown, 50));
        assert_eq!(t.settled(), None);
        t.add(snap(Ident::VoiceFm, 70));
        assert_eq!(t.settled().unwrap().ident, Ident::VoiceFm);
        // One very confident digital result settles.
        let mut d = Tally::default();
        d.add(Snap { ident: Ident::Dmr, confidence: 95, extra: 3 });
        assert_eq!(d.settled(), Some(Settled { ident: Ident::Dmr, extra: 3 }));
        // Carriers settle, and a voice later outranks them.
        let mut c = Tally::default();
        c.add(snap(Ident::Carrier, 80));
        c.add(snap(Ident::Carrier, 80));
        assert_eq!(c.settled().unwrap().ident, Ident::Carrier);
        assert!(!c.final_type());
        c.add(snap(Ident::VoiceAm, 95));
        assert_eq!(c.settled().unwrap().ident, Ident::VoiceAm);
        // Six results, no two alike: unknown.
        let mut u = Tally::default();
        for id in [Ident::VoiceFm, Ident::VoiceAm, Ident::Carrier, Ident::Tetra, Ident::Digital, Ident::Unknown] {
            u.add(snap(id, 40));
        }
        assert_eq!(u.settled().unwrap().ident, Ident::Unknown);
        // A seventh result overwrites the oldest, the count goes on.
        u.add(snap(Ident::Tetra, 40));
        assert_eq!(u.results(), 7);
        assert_eq!(u.settled().unwrap().ident, Ident::Unknown, "two of six is no majority");
        // Two voice results among more "unknown" ones (a weak line next to
        // a repeater, 420.478 MHz) do not settle as voice.
        let mut w = Tally::default();
        for id in [Ident::Unknown, Ident::VoiceFm, Ident::Unknown, Ident::VoiceFm, Ident::Unknown] {
            w.add(snap(id, 80));
        }
        assert_eq!(w.settled().unwrap().ident, Ident::Unknown);
        // An idle station's carriers do not count against its voice.
        let mut v = Tally::default();
        for id in [Ident::Carrier, Ident::Carrier, Ident::VoiceFm, Ident::Carrier, Ident::VoiceFm] {
            v.add(snap(id, 80));
        }
        assert_eq!(v.settled().unwrap().ident, Ident::VoiceFm);
    }

    #[test]
    fn dmr_waits_for_its_colour_code() {
        let d = |extra: u16| Snap { ident: Ident::Dmr, confidence: 75, extra: extra | 0x100 };
        let mut t = Tally::default();
        t.add(d(0));
        t.add(d(0));
        assert_eq!(t.settled(), Some(Settled { ident: Ident::Dmr, extra: 0x100 }));
        assert!(!t.final_type());
        // Read once: it counts, whatever the others missed.
        let mut read = t;
        read.add(d(2));
        assert_eq!(read.settled(), Some(Settled { ident: Ident::Dmr, extra: 0x102 }));
        assert!(read.final_type());
        // Not for ever.
        t.add(d(0));
        t.add(d(0));
        assert!(t.final_type());
    }

    #[test]
    fn modulation_waits_for_speech() {
        let m = |tenths| Snap { ident: Ident::ModulationFm, confidence: 80, extra: tenths };
        let mut t = Tally::default();
        t.add(m(2));
        t.add(m(5));
        assert_eq!(t.settled().unwrap().ident, Ident::ModulationFm);
        assert!(!t.final_type(), "still being analysed for speech");
        assert_eq!(t.speech_seconds(), 0.5);
        // Measured speech settles at once, over the modulation results.
        let mut v = t;
        v.add(Snap { ident: Ident::VoiceFm, confidence: 100, extra: 0 });
        assert_eq!(v.settled().unwrap().ident, Ident::VoiceFm);
        assert!(v.final_type());
        // Given up after the maximum: final, still not voice.
        t.add(m(SPEECH_GIVEN_UP_TENTHS));
        assert_eq!(t.settled().unwrap().ident, Ident::ModulationFm);
        assert!(t.final_type());
        assert!(!Ident::ModulationFm.listenable() && !Ident::ModulationAm.listenable());
    }

    #[test]
    fn symbol_rates_must_agree() {
        let mut t = Tally::default();
        t.add(Snap { ident: Ident::Digital, confidence: 60, extra: 8000 });
        t.add(Snap { ident: Ident::Digital, confidence: 60, extra: 8040 });
        assert_eq!(t.settled(), Some(Settled { ident: Ident::Digital, extra: 8000 }));
        let mut t = Tally::default();
        t.add(Snap { ident: Ident::Digital, confidence: 60, extra: 7553 });
        t.add(Snap { ident: Ident::Digital, confidence: 60, extra: 8683 });
        assert_eq!(t.settled(), Some(Settled { ident: Ident::Digital, extra: 0 }));
        // Two agreeing out of three: their rate.
        t.add(Snap { ident: Ident::Digital, confidence: 60, extra: 8690 });
        assert_eq!(t.settled(), Some(Settled { ident: Ident::Digital, extra: 8683 }));
    }
}
