//! Digital decoding of the tuned channel for normal listening: DMR and
//! TETRA on the complex baseband of one channel.
//!
//! [`DigitalDecoder`] takes the channel at [`WORK_RATE`] (or the nearest
//! rate above it a DDC gives) and runs the decoders of [`crate::dmr`] and
//! [`crate::tetra`] / [`crate::tetra_mac`]. In automatic mode it searches
//! with both until one proves the carrier (DMR: a colour code read twice
//! in a row from checksum-valid fields; TETRA: a BSCH with a valid CRC),
//! then runs only that one; with nothing valid for [`HOLD_S`] it searches
//! again. Forced modes run one decoder only.
//!
//! Nothing protected is decoded here either: the decoders report a
//! declaration of encryption read from a checksum-valid field and drop the
//! protected content (DMR voice frames, TETRA PDUs with encryption mode
//! != 0). Before DMR is proven, its events are held back (a false sync on
//! speech or noise must not show anything) and dropped after 2 s.

use std::collections::{HashMap, HashSet};

use num_complex::Complex32;

use crate::dmr::{Dmr, DmrEvent, DmrFrontEnd, Event as DmrEv};
use crate::tetra::{NetworkId, Tetra};
use crate::tetra_mac::LowerMac;
use crate::tetra_pdu::{Call, EncryptedPdu, Sds};

/// Channel rate wanted (4 samples per TETRA symbol; DMR works at any rate
/// above ~20 kHz).
pub const WORK_RATE: f64 = 4.0 * crate::tetra::SYMBOL_RATE;
/// Automatic mode: with no valid sync for this long, back to searching.
pub const HOLD_S: f64 = 2.0;
/// DMR events kept while DMR is not yet proven, at most.
const PENDING_MAX: usize = 64;
/// TETRA calls kept by the upper MAC (released ones are dropped first).
const CALLS_KEEP: usize = 64;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Want {
    Auto,
    Dmr,
    Tetra,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum System {
    Dmr,
    Tetra,
}

#[derive(Clone, Debug, PartialEq)]
pub enum TetraEvent {
    /// Network identity of the cell (first BSCH, or a change).
    Network(NetworkId),
    /// A call as seen in the clear signalling: new, or changed.
    Call(Call),
    Status { from: Option<u32>, to: Option<u32>, status: u16 },
    Sds(Sds),
    /// A PDU declared encrypted by its MAC-RESOURCE (only its clear header).
    Encrypted(EncryptedPdu),
}

#[derive(Clone, Debug, PartialEq)]
pub enum Output {
    /// A system proved the carrier.
    Found(System),
    /// Automatic mode: nothing valid for [`HOLD_S`], searching again.
    Searching,
    /// A DMR event (time: seconds of channel since the decoder started).
    Dmr(DmrEvent),
    Tetra { time: f64, event: TetraEvent },
}

/// Counts of what was decoded (test reports).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Counts {
    pub tetra_calls: u64,
    pub tetra_status: u64,
    pub tetra_sds: u64,
    pub tetra_encrypted: u64,
    pub dmr_voice_frames: u64,
}

struct DmrPart {
    fe: DmrFrontEnd,
    dmr: Dmr,
    /// Channel time at which this decoder started, s.
    t0: f64,
    confirmed: Option<f64>,
}

struct TetraPart {
    demod: Tetra,
    mac: LowerMac,
    /// Channel time at which this demodulator started, s (its symbol
    /// counter starts there).
    #[cfg(feature = "tetra-voice")]
    t0: f64,
    bsch_valid: u64,
    network: Option<NetworkId>,
    /// What was last reported of each call (by call identifier).
    reported: HashMap<u16, CallKey>,
}

/// The fields of a call whose change is worth an event.
type CallKey = (usize, Option<&'static str>, Option<u8>, Option<u32>, Option<u32>, usize, u8, Option<bool>, Option<bool>, Option<u8>);

fn call_key(c: &Call) -> CallKey {
    (c.pdus.len(), c.pdus.last().copied(), c.comm_type, c.addressed, c.calling, c.talkers.len(), c.mac_mode, c.service_encryption, c.tx_encryption, c.disconnect_cause)
}

pub struct DigitalDecoder {
    fs: f64,
    want: Want,
    active: Option<System>,
    /// Channel time fed so far, s.
    t: f64,
    last_valid: Option<f64>,
    dmr: Option<DmrPart>,
    tetra: Option<TetraPart>,
    fm: Vec<f32>,
    dmr_ev: Vec<DmrEvent>,
    pending: Vec<DmrEvent>,
    calls_seen: HashSet<u16>,
    counts: Counts,
    /// TETRA traffic in clear (feature `tetra-voice`): the speech frames
    /// recovered by the channel decoder, with the channel time of the end
    /// of the burst that carried them.
    #[cfg(feature = "tetra-voice")]
    tetra_voice: bool,
    #[cfg(feature = "tetra-voice")]
    speech: Vec<(f64, crate::tetra_voice::SpeechFrame)>,
}

impl DigitalDecoder {
    /// `fs`: channel rate (>= [`WORK_RATE`]).
    pub fn new(fs: f64, want: Want) -> Self {
        let mut d = DigitalDecoder {
            fs,
            want,
            active: None,
            t: 0.0,
            last_valid: None,
            dmr: None,
            tetra: None,
            fm: Vec::with_capacity(16_384),
            dmr_ev: Vec::with_capacity(64),
            pending: Vec::with_capacity(PENDING_MAX),
            calls_seen: HashSet::new(),
            counts: Counts::default(),
            #[cfg(feature = "tetra-voice")]
            tetra_voice: false,
            #[cfg(feature = "tetra-voice")]
            speech: Vec::with_capacity(64),
        };
        d.search();
        d
    }

    pub fn rate(&self) -> f64 {
        self.fs
    }

    pub fn want(&self) -> Want {
        self.want
    }

    /// The system proven on the carrier (in a forced mode: once proven).
    pub fn active(&self) -> Option<System> {
        self.active
    }

    /// Channel time of the last valid sync (DMR: confirmed colour code;
    /// TETRA: valid BSCH), s.
    pub fn last_valid(&self) -> Option<f64> {
        self.last_valid
    }

    /// Channel time fed so far, s.
    pub fn time(&self) -> f64 {
        self.t
    }

    pub fn counts(&self) -> Counts {
        self.counts
    }

    /// The instantaneous frequency (Hz) of the samples last given to
    /// [`DigitalDecoder::process`], as DMR's front end made it (P25 is
    /// searched on it too); empty when DMR was not searched.
    pub fn frequency(&self) -> &[f32] {
        &self.fm
    }

    /// (Re)starts the decoders the mode asks for, from the current time.
    fn search(&mut self) {
        self.active = None;
        self.pending.clear();
        let dmr = matches!(self.want, Want::Auto | Want::Dmr);
        let tetra = matches!(self.want, Want::Auto | Want::Tetra);
        self.dmr = dmr.then(|| self.new_dmr());
        self.tetra = tetra.then(|| self.new_tetra());
    }

    fn new_dmr(&self) -> DmrPart {
        let fe = DmrFrontEnd::new(self.fs);
        let dmr = Dmr::new(fe.rate());
        DmrPart { fe, dmr, t0: self.t, confirmed: None }
    }

    fn new_tetra(&self) -> TetraPart {
        let mut demod = Tetra::new(self.fs);
        demod.enable_bursts();
        #[allow(unused_mut)]
        let mut mac = LowerMac::new();
        #[cfg(feature = "tetra-voice")]
        if self.tetra_voice {
            mac.tch = Some(Self::tch());
        }
        TetraPart {
            demod,
            mac,
            #[cfg(feature = "tetra-voice")]
            t0: self.t,
            bsch_valid: 0,
            network: None,
            reported: HashMap::new(),
        }
    }

    #[cfg(feature = "tetra-voice")]
    fn tch() -> crate::tetra_voice::TchDecoder {
        let mut t = crate::tetra_voice::TchDecoder::new();
        t.keep_frames = true;
        t.frames.reserve(16);
        t
    }

    /// TETRA traffic in clear (feature `tetra-voice`): the traffic slots
    /// go through the encryption rule and the channel decoder; the speech
    /// frames are collected for [`DigitalDecoder::take_speech`].
    #[cfg(feature = "tetra-voice")]
    pub fn enable_tetra_voice(&mut self) {
        self.tetra_voice = true;
        if let Some(p) = self.tetra.as_mut() {
            if p.mac.tch.is_none() {
                p.mac.tch = Some(Self::tch());
            }
        }
    }

    /// Moves the speech frames recovered so far to `out` (channel time of
    /// the end of their burst, frame), in the order received. No
    /// allocation once both vectors have grown to their working size.
    #[cfg(feature = "tetra-voice")]
    pub fn take_speech(&mut self, out: &mut Vec<(f64, crate::tetra_voice::SpeechFrame)>) {
        out.append(&mut self.speech);
    }

    /// The traffic counters of the four timeslots (TETRA running with
    /// [`DigitalDecoder::enable_tetra_voice`]).
    #[cfg(feature = "tetra-voice")]
    pub fn tetra_slots(&self) -> Option<&[crate::tetra_voice::SlotStats; 4]> {
        self.tetra.as_ref()?.mac.tch.as_ref().map(|t| &t.slots)
    }

    /// The TETRA cell's SYSINFO: it offers air interface encryption (None:
    /// no SYSINFO yet, or not TETRA).
    #[cfg(feature = "tetra-voice")]
    pub fn tetra_cell_encryption(&self) -> Option<bool> {
        self.tetra.as_ref()?.mac.upper.cell_encryption
    }

    fn found(&mut self, s: System, out: &mut Vec<Output>) {
        if self.active == Some(s) {
            return;
        }
        self.active = Some(s);
        out.push(Output::Found(s));
        match s {
            System::Dmr => {
                self.tetra = None;
                // What came before the proof, in order.
                for e in self.pending.drain(..) {
                    if matches!(e.event, DmrEv::Voice(_)) {
                        self.counts.dmr_voice_frames += 1;
                    }
                    out.push(Output::Dmr(e));
                }
            }
            System::Tetra => {
                self.dmr = None;
                self.pending.clear();
            }
        }
    }

    /// Feeds channel samples; what was decoded is appended to `out`.
    pub fn process(&mut self, x: &[Complex32], out: &mut Vec<Output>) {
        let t_end = self.t + x.len() as f64 / self.fs;
        self.fm.clear();
        if let Some(p) = self.dmr.as_mut() {
            p.fe.process(x, &mut self.fm);
            p.dmr.process(&self.fm, &mut self.dmr_ev);
            let c = p.dmr.confirmed_at().map(|v| v + p.t0);
            let new = c.is_some() && c != p.confirmed;
            p.confirmed = c;
            let t0 = p.t0;
            for e in &mut self.dmr_ev {
                e.time += t0;
            }
            if new {
                self.last_valid = match (c, self.last_valid) {
                    (Some(a), Some(b)) => Some(a.max(b)),
                    (a, b) => a.or(b),
                };
                self.found(System::Dmr, out);
            }
            if self.active == Some(System::Dmr) {
                for e in self.dmr_ev.drain(..) {
                    if matches!(e.event, DmrEv::Voice(_)) {
                        self.counts.dmr_voice_frames += 1;
                    }
                    out.push(Output::Dmr(e));
                }
            } else {
                // Not proven yet: held back for 2 s at most.
                self.pending.append(&mut self.dmr_ev);
                let keep_from = t_end - 2.0;
                self.pending.retain(|e| e.time >= keep_from);
                if self.pending.len() > PENDING_MAX {
                    let cut = self.pending.len() - PENDING_MAX;
                    self.pending.drain(..cut);
                }
            }
        }
        if self.tetra.is_some() {
            self.tetra_block(x, t_end, out);
        }
        self.t = t_end;
        // Automatic mode: the carrier went away.
        if self.want == Want::Auto && self.active.is_some() && self.last_valid.is_none_or(|v| self.t - v > HOLD_S) {
            out.push(Output::Searching);
            self.search();
        }
    }

    fn tetra_block(&mut self, x: &[Complex32], t_end: f64, out: &mut Vec<Output>) {
        let Some(p) = self.tetra.as_mut() else { return };
        p.demod.process(x);
        for b in p.demod.take_bursts() {
            p.mac.process(&b);
            #[cfg(feature = "tetra-voice")]
            if let Some(t) = p.mac.tch.as_mut() {
                if !t.frames.is_empty() {
                    let end = p.t0 + (b.symbol + crate::tetra::SLOT_SYMBOLS as u64) as f64 / crate::tetra::SYMBOL_RATE;
                    self.speech.extend(t.frames.drain(..).map(|f| (end, f)));
                }
            }
        }
        let s = p.demod.stats();
        let new_valid = s.bsch_valid > p.bsch_valid;
        p.bsch_valid = s.bsch_valid;
        let net_change = s.network.is_some() && s.network != p.network;
        p.network = s.network.or(p.network);
        if new_valid {
            self.last_valid = Some(t_end);
            self.found(System::Tetra, out);
        }
        let Some(p) = self.tetra.as_mut() else { return };
        if net_change {
            if let Some(id) = p.network {
                out.push(Output::Tetra { time: t_end, event: TetraEvent::Network(id) });
            }
        }
        let u = &mut p.mac.upper;
        for (from, to, status) in u.status.drain(..) {
            self.counts.tetra_status += 1;
            out.push(Output::Tetra { time: t_end, event: TetraEvent::Status { from, to, status } });
        }
        for m in u.sds.drain(..) {
            self.counts.tetra_sds += 1;
            out.push(Output::Tetra { time: t_end, event: TetraEvent::Sds(m) });
        }
        for e in u.encrypted.drain(..) {
            self.counts.tetra_encrypted += 1;
            out.push(Output::Tetra { time: t_end, event: TetraEvent::Encrypted(e) });
        }
        for c in &u.calls {
            let k = call_key(c);
            if p.reported.get(&c.id) != Some(&k) {
                p.reported.insert(c.id, k);
                if self.calls_seen.insert(c.id) {
                    self.counts.tetra_calls += 1;
                }
                out.push(Output::Tetra { time: t_end, event: TetraEvent::Call(c.clone()) });
            }
        }
        // Bounded memory: released calls go first, then the oldest.
        if u.calls.len() > CALLS_KEEP {
            let released: Vec<u16> = u.calls.iter().filter(|c| c.disconnect_cause.is_some()).map(|c| c.id).collect();
            u.calls.retain(|c| c.disconnect_cause.is_none());
            for id in released {
                p.reported.remove(&id);
            }
            while u.calls.len() > CALLS_KEEP {
                let c = u.calls.remove(0);
                p.reported.remove(&c.id);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::digitext;
    use crate::dmr::fec::*;
    use crate::dmr::tests::{bits_of, lead, Tx};
    use crate::dmr::{ambe, CallSummary, Declaration, Lc, Privacy};
    use crate::fsk4;

    const FS: f64 = 72_000.0;

    /// FM: instantaneous frequency (Hz) -> complex baseband at `FS`.
    fn fm(freq: &[f32]) -> Vec<Complex32> {
        let mut ph = 0.0f64;
        freq.iter()
            .map(|&f| {
                ph = (ph + 2.0 * std::f64::consts::PI * f as f64 / FS) % (2.0 * std::f64::consts::PI);
                Complex32::new(ph.cos() as f32 * 0.5, ph.sin() as f32 * 0.5)
            })
            .collect()
    }

    fn run(d: &mut DigitalDecoder, x: &[Complex32]) -> Vec<Output> {
        let mut out = Vec::new();
        for c in x.chunks(2_000) {
            d.process(c, &mut out);
        }
        out
    }

    fn dmr_events(out: &[Output]) -> Vec<&DmrEvent> {
        out.iter().filter_map(|o| if let Output::Dmr(e) = o { Some(e) } else { None }).collect()
    }

    fn texts(out: &[Output]) -> Vec<String> {
        dmr_events(out).into_iter().filter_map(digitext::dmr_event_text).collect()
    }

    fn voice_frames(out: &[Output]) -> usize {
        dmr_events(out).iter().filter(|e| matches!(e.event, DmrEv::Voice(_))).count()
    }

    #[test]
    fn encrypted_dmr_call_is_labelled_and_never_played() {
        let mut tx = Tx { cc: 9, sym: Vec::new(), n: 0 };
        lead(&mut tx);
        let lc = Lc { protect: false, flco: 0, fid: 0, service_options: 0, target: 1201, source: 23456 };
        tx.call(&lc, Some((0x21, 5)), 0x5_0000_0000);
        lead(&mut tx);
        let x = fm(&tx.modulate_at(FS, 100.0, &mut 3u64.clone()));
        for want in [Want::Auto, Want::Dmr] {
            let mut d = DigitalDecoder::new(FS, want);
            let out = run(&mut d, &x);
            assert!(out.contains(&Output::Found(System::Dmr)), "{want:?}");
            let t = texts(&out);
            assert!(t.iter().any(|l| l.starts_with("call: group 1201 from 23456, encrypted (declared: algorithm 0x21, key 5)")), "{t:#?}");
            assert!(!t.iter().any(|l| l.contains("clear")), "{t:#?}");
            assert_eq!(voice_frames(&out), 0);
            assert_eq!(d.counts().dmr_voice_frames, 0);
            let call = dmr_events(&out).iter().find_map(|e| if let DmrEv::Call(c) = e.event { Some(c) } else { None }).unwrap();
            assert_eq!(digitext::privacy_short(call.privacy), "encrypted");
            assert_eq!(call.privacy, Privacy::Declared(Declaration::PiHeader { algorithm: 0x21, key_id: 5 }));
        }
    }

    /// A call whose LC never arrives valid (headers with a wrong checksum,
    /// no embedded LC) and whose EMBs are unreadable: nothing says whether
    /// it is in clear.
    fn undeclared_call(tx: &mut Tx) {
        let info = Lc { protect: false, flco: 0, fid: 0, service_options: 0, target: 1201, source: 23456 }.bytes();
        for _ in 0..2 {
            let mut w = rs129_encode(&info, RS_MASK_VOICE_HEADER);
            w[9] ^= 0x5A;
            w[10] ^= 0xA5;
            tx.data(1, 1, &bptc196_encode(&w));
            tx.idle_other();
        }
        for sf in 0..3u64 {
            for bi in 0..6u64 {
                let base = 0x9_0000_0000 + 18 * sf + 3 * bi;
                let f = [base, base + 1, base + 2];
                let mut b = [0u8; 264];
                ambe::put_burst_frames(&mut b, f);
                if bi == 0 {
                    let (w, _) = fsk4::sync_word(fsk4::SyncKind::BsVoice);
                    b[108..156].copy_from_slice(&bits_of(w, 48));
                } else {
                    // An EMB with too many errors for its code.
                    let mut e = bits_of(fsk4::emb(tx.cc, false, 0) as u64, 16);
                    for k in [0, 3, 6, 9, 12] {
                        e[k] ^= 1;
                    }
                    b[108..116].copy_from_slice(&e[..8]);
                    b[148..156].copy_from_slice(&e[8..]);
                }
                tx.burst(1, &b);
                tx.idle_other();
            }
        }
    }

    #[test]
    fn dmr_call_without_valid_lc_is_not_decoded() {
        let mut tx = Tx { cc: 9, sym: Vec::new(), n: 0 };
        lead(&mut tx);
        undeclared_call(&mut tx);
        for _ in 0..20 {
            lead(&mut tx);
        }
        let x = fm(&tx.modulate_at(FS, 100.0, &mut 7u64.clone()));
        let mut d = DigitalDecoder::new(FS, Want::Auto);
        let out = run(&mut d, &x);
        assert!(out.contains(&Output::Found(System::Dmr)));
        let t = texts(&out);
        assert_eq!(voice_frames(&out), 0, "{t:#?}");
        assert!(!t.iter().any(|l| l.contains("encrypted") || l.contains(", clear")), "{t:#?}");
        let ends: Vec<CallSummary> = dmr_events(&out).iter().filter_map(|e| if let DmrEv::CallEnd(s) = e.event { Some(s) } else { None }).collect();
        assert!(ends.iter().any(|s| s.frames > 0 && s.withheld == s.frames), "{ends:?}");
        assert!(t.iter().any(|l| l.contains("not decoded (without a valid LC saying whether they are clear)")), "{t:#?}");
        let call = dmr_events(&out).iter().find_map(|e| if let DmrEv::Call(c) = e.event { Some(c) } else { None });
        if let Some(c) = call {
            assert_eq!(digitext::privacy_short(c.privacy), "not decoded");
        }
    }

    #[test]
    fn automatic_mode_follows_the_signal() {
        // DMR for a while, then nothing (noise), then TETRA.
        let mut tx = Tx { cc: 9, sym: Vec::new(), n: 0 };
        for _ in 0..10 {
            lead(&mut tx);
        }
        let lc = Lc { protect: false, flco: 0, fid: 0, service_options: 0, target: 1201, source: 23456 };
        tx.call(&lc, None, 0x1_0000_0000);
        for _ in 0..10 {
            lead(&mut tx);
        }
        let mut x = fm(&tx.modulate_at(FS, 100.0, &mut 5u64.clone()));
        let dmr_end = x.len() as f64 / FS;
        let mut rng = crate::tetra::tests::Rng(41);
        x.extend((0..(3.0 * FS) as usize).map(|_| Complex32::new(rng.gauss() as f32 * 0.05, rng.gauss() as f32 * 0.05)));
        let bits = crate::tetra::tests::downlink_bits(400, &mut rng);
        x.extend(crate::tetra::tests::modulate(&bits, FS, 500.0, 20.0, &mut rng));
        let mut d = DigitalDecoder::new(FS, Want::Auto);
        let mut out = Vec::new();
        let mut states = Vec::new();
        for c in x.chunks(2_000) {
            d.process(c, &mut out);
            if states.last() != Some(&d.active()) {
                states.push(d.active());
            }
        }
        assert_eq!(states, vec![None, Some(System::Dmr), None, Some(System::Tetra)], "{out:?}");
        let found: Vec<&Output> = out.iter().filter(|o| matches!(o, Output::Found(_) | Output::Searching)).collect();
        assert_eq!(found, vec![&Output::Found(System::Dmr), &Output::Searching, &Output::Found(System::Tetra)]);
        // Back to searching 2 s after the last DMR burst, not before.
        assert!(d.last_valid().unwrap() > dmr_end + 3.0);
        assert!(out.iter().any(|o| matches!(o, Output::Tetra { event: TetraEvent::Network(id), .. } if *id == crate::tetra::tests::ID)));
        // The clear call's voice frames came through.
        assert_eq!(voice_frames(&out), 18);
    }

    #[test]
    fn noise_and_forced_modes_find_nothing_else() {
        let mut rng = crate::tetra::tests::Rng(7);
        let x: Vec<Complex32> = (0..(5.0 * FS) as usize).map(|_| Complex32::new(rng.gauss() as f32 * 0.05, rng.gauss() as f32 * 0.05)).collect();
        let mut d = DigitalDecoder::new(FS, Want::Auto);
        assert!(run(&mut d, &x).is_empty());
        // TETRA forced on a DMR carrier: nothing.
        let mut tx = Tx { cc: 9, sym: Vec::new(), n: 0 };
        for _ in 0..30 {
            lead(&mut tx);
        }
        let y = fm(&tx.modulate_at(FS, 100.0, &mut 9u64.clone()));
        let mut d = DigitalDecoder::new(FS, Want::Tetra);
        assert!(run(&mut d, &y).is_empty());
        assert_eq!(d.active(), None);
    }
}
