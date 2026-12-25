//! The scan's listening for the 300 Bd telemetry: the rows in which a
//! snapshot heard its modem are decoded on the live stream until a message
//! with a valid checksum names them (a snapshot is shorter than a message).
//! Which rows, when and for how long; no message content leaves this module.

use etere_dsp::scan::LogEntry;
use etere_dsp::tlm300::{TlmDecoder, TlmEvent, TlmMessage, CHANNEL_RATE};
use etere_dsp::{Complex32, Ddc};

use crate::scancheck;

/// A listening lasts this long at most, s...
pub const LISTEN_MAX_S: f64 = 3.0;
/// ...and is not started when the budget leaves less than this: the time from
/// the start of a transmission to the end of its message (0.5-1.2 s).
pub const LISTEN_MIN_S: f64 = 1.2;
/// It ends early after this long without the modem, s, when it began with a
/// transmission just caught: the scan catches the next one as well...
const QUIET_FRESH_S: f64 = 0.3;
/// ...after this long if it has not heard it at all (a carrier may be on for
/// some tenths of a second before its tone)...
const QUIET_START_S: f64 = 0.5;
/// ...and after this long when the rows were seen by an earlier tuning of the
/// sweep: the pauses within an exchange are 0.5-1.4 s.
const QUIET_S: f64 = 1.5;
/// A transmission seen since longer than this, s, is too far on: the message
/// follows 0.1-0.9 s of tone...
const FRESH_S: f64 = 0.4;
/// ...unless the row has been there for so long that it is not one
/// transmission (they last up to 2.3 s, with a second copy 3.5 s): a carrier
/// always on, or passes longer than the pauses.
const NOT_ONE_S: f64 = 4.0;
/// Longest wait after listenings without a message, sightings.
const MAX_WAIT: u32 = 8;
/// Stream time for the listenings: one free, plus this share of the scan's.
pub const FREE_S: f64 = LISTEN_MAX_S;
pub const SHARE: f64 = 0.05;
/// Rows decoded together at most.
pub const MAX_ROWS: usize = 4;
/// The same message on two rows within this long (s) is one transmission: a
/// copy of the receiver. A few bits: the decoders' clocks are independent.
const COPY_SAME_TIME_S: f64 = 0.02;
/// Listening goes on this long after the last row was read, so that the copy
/// of its message on another row is complete too.
const GRACE_S: f64 = 0.1;

/// Length of a listening the budget allows now, s: `spent` so far, `elapsed`
/// stream seconds of scan. None: too little left.
pub fn allowance(spent: f64, elapsed: f64) -> Option<f64> {
    let left = (FREE_S + SHARE * elapsed - spent).min(LISTEN_MAX_S);
    (left >= LISTEN_MIN_S).then_some(left)
}

/// What the scan remembers of a hinted line.
struct Line {
    freq_hz: f64,
    /// Listenings without a message; passes with a sighting still to wait
    /// (1, 2, 4, 8, as for the dwells).
    failures: u32,
    wait: u32,
    /// The latest pass that sighted it, and the stream time at which the run
    /// of consecutive passes with a sighting began.
    pass: u32,
    since_s: f64,
}

#[derive(Default)]
pub struct Lines(Vec<Line>);

impl Lines {
    fn at(&self, f: f64, same_hz: f64) -> Option<usize> {
        self.0.iter().position(|l| (l.freq_hz - f).abs() <= same_hz)
    }

    /// A snapshot of `pass` heard the modem on the line, by `now_s`: the
    /// transmission began well before, the next one is worth a listening.
    pub fn hinted(&mut self, f: f64, same_hz: f64, pass: u32, now_s: f64) {
        if self.at(f, same_hz).is_none() {
            self.0.push(Line { freq_hz: f, failures: 0, wait: 0, pass, since_s: now_s - FRESH_S });
        }
    }

    /// A line sighted in `pass` (the current one) may be listened to at
    /// stream time `now_s`.
    pub fn ready(&self, f: f64, same_hz: f64, pass: u32, now_s: f64) -> bool {
        let Some(l) = self.at(f, same_hz).map(|i| &self.0[i]) else { return true };
        let seen_before = l.pass == pass || l.pass + 1 == pass;
        l.wait == 0 && (!seen_before || !(FRESH_S..NOT_ONE_S).contains(&(now_s - l.since_s)))
    }

    /// At the end of `pass`, begun at `start_s`: the line was sighted in it.
    pub fn sighted(&mut self, f: f64, same_hz: f64, pass: u32, start_s: f64) {
        match self.at(f, same_hz) {
            Some(i) => {
                let l = &mut self.0[i];
                if l.pass + 1 < pass {
                    l.since_s = start_s;
                }
                l.pass = pass;
                l.wait = l.wait.saturating_sub(1);
            }
            None => self.0.push(Line { freq_hz: f, failures: 0, wait: 0, pass, since_s: start_s }),
        }
    }

    /// A listening asked for by the line (sighted before) read nothing.
    pub fn failed(&mut self, f: f64, same_hz: f64) {
        if let Some(i) = self.at(f, same_hz) {
            let l = &mut self.0[i];
            l.failures += 1;
            l.wait = scancheck::dwell_backoff(l.failures).min(MAX_WAIT);
        }
    }
}

/// A row to decode.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Pick {
    pub id: u32,
    pub freq_hz: f64,
    pub snr_db: f32,
    pub role: Role,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Role {
    /// Hinted and on the air in the pass just closed: the reason to listen.
    Wanted,
    /// Hinted, silent or waiting: decoded as well, as long as it sends.
    Along,
    /// A stronger row already named: only to recognise its copies.
    Reference,
}

/// The rows of one listening: those of the scan tuning (`tune_of`) of the
/// strongest wanted row, at most [`MAX_ROWS`], the wanted ones first,
/// strongest first.
pub fn choose(entries: &[LogEntry], pass: u32, wanted: &[u32], tune_of: impl Fn(f64) -> Option<usize>) -> Option<(usize, Vec<Pick>)> {
    let mut c: Vec<Pick> = entries
        .iter()
        .filter(|e| !e.pedestal && e.device.is_none())
        .filter_map(|e| {
            let role = if wanted.contains(&e.id) {
                Role::Wanted
            } else if e.artefact().is_none() && e.tally.wants_tlm_listening() {
                Role::Along
            } else if e.tally.telemetry() && e.last_pass == pass {
                Role::Reference
            } else {
                return None;
            };
            Some(Pick { id: e.id, freq_hz: e.centre_hz, snr_db: e.snr_db, role })
        })
        .collect();
    let key = |p: &Pick| match p.role {
        Role::Wanted => 0,
        Role::Reference => 1,
        Role::Along => 2,
    };
    c.sort_by(|a, b| key(a).cmp(&key(b)).then(b.snr_db.total_cmp(&a.snr_db)));
    let first = c.first().filter(|p| p.role == Role::Wanted)?;
    let tune = tune_of(first.freq_hz)?;
    c.retain(|p| tune_of(p.freq_hz) == Some(tune));
    // A reference weaker than every wanted row tells nothing about them.
    let weakest = c.iter().filter(|p| p.role == Role::Wanted).map(|p| p.snr_db).fold(f32::INFINITY, f32::min);
    c.retain(|p| p.role != Role::Reference || p.snr_db > weakest);
    c.truncate(MAX_ROWS);
    Some((tune, c))
}

/// Worth listening to: hinted, nothing read yet, sighted in `pass`.
pub fn eligible(e: &LogEntry, pass: u32) -> bool {
    e.last_pass == pass && !e.pedestal && e.device.is_none() && e.artefact().is_none() && e.tally.wants_tlm_listening()
}

struct Row {
    pick: Pick,
    ddc: Ddc,
    dec: TlmDecoder,
    read: Option<TlmMessage>,
}

/// What a listening found about a row.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Heard {
    /// A message with a valid checksum.
    Message,
    /// The same message, at the same instant, as a stronger row.
    Copy,
    Nothing,
}

/// The listening in progress.
pub struct TlmListen {
    rows: Vec<Row>,
    rate: f64,
    /// First sample listened to.
    from: u64,
    want: u64,
    got: u64,
    /// `got` when the modem was last there on a row not read yet, and when
    /// the last row was read.
    active: u64,
    read_at: u64,
    fresh: bool,
    chan: Vec<Complex32>,
    ev: Vec<TlmEvent>,
}

impl TlmListen {
    /// `centre_hz`: hardware centre, in the rows' frame. `fresh`: the tuning
    /// has just seen them.
    pub fn new(rows: Vec<Pick>, centre_hz: f64, rate: u32, from: u64, seconds: f64, fresh: bool) -> TlmListen {
        let rate = rate as f64;
        let rows = rows
            .into_iter()
            .map(|pick| {
                let ddc = Ddc::new(rate, CHANNEL_RATE, pick.freq_hz - centre_hz);
                let dec = TlmDecoder::new(ddc.output_rate());
                Row { pick, ddc, dec, read: None }
            })
            .collect();
        TlmListen { rows, rate, from, want: (seconds * rate) as u64, got: 0, active: 0, read_at: 0, fresh, chan: Vec::new(), ev: Vec::new() }
    }

    /// Stream seconds listened to.
    pub fn seconds(&self) -> f64 {
        self.got as f64 / self.rate
    }

    /// Decodes one block (`start` = index of its first sample). True when the
    /// listening is over.
    pub fn feed(&mut self, iq: &[i8], start: u64) -> bool {
        let n = (iq.len() / 2) as u64;
        if start + n <= self.from {
            return false;
        }
        let iq = &iq[2 * self.from.saturating_sub(start) as usize..];
        self.got += (iq.len() / 2) as u64;
        for r in &mut self.rows {
            self.chan.clear();
            r.ddc.process(iq, &mut self.chan);
            self.ev.clear();
            r.dec.process_events(&self.chan, &mut self.ev);
            let unread = r.read.is_none();
            if unread {
                r.read = r.dec.core().held().cloned().or_else(|| self.ev.iter().find_map(|e| if let TlmEvent::Message(m) = e { Some(m.clone()) } else { None }));
            }
            if r.pick.role != Role::Reference && unread {
                if r.read.is_some() {
                    self.read_at = self.got;
                } else if r.dec.core().running() {
                    self.active = self.got;
                }
            }
        }
        let after = |at: u64, s: f64| (self.got - at) as f64 >= s * self.rate;
        let all_read = |along: bool| self.rows.iter().all(|r| r.read.is_some() || r.pick.role == Role::Reference || (r.pick.role == Role::Along && !along));
        // With the wanted rows read, the others are worth what they are
        // sending now.
        let quiet = match self.active.max(self.read_at) {
            _ if !self.fresh && !all_read(false) => QUIET_S,
            0 => QUIET_START_S,
            _ => QUIET_FRESH_S,
        };
        self.got >= self.want || after(self.active.max(self.read_at), if all_read(true) { GRACE_S } else { quiet })
    }

    /// The rows to judge (the references are not) and what was heard.
    pub fn results(&self) -> Vec<(Pick, Heard)> {
        self.rows
            .iter()
            .filter(|r| r.pick.role != Role::Reference)
            .map(|r| {
                let heard = match &r.read {
                    None => Heard::Nothing,
                    Some(m) if self.rows.iter().any(|o| o.pick.snr_db > r.pick.snr_db && o.read.as_ref().is_some_and(|x| same_transmission(m, x))) => Heard::Copy,
                    Some(_) => Heard::Message,
                };
                (r.pick, heard)
            })
            .collect()
    }
}

fn same_transmission(a: &TlmMessage, b: &TlmMessage) -> bool {
    a.octets == b.octets && a.pair == b.pair && (a.time - b.time).abs() <= COPY_SAME_TIME_S
}

#[cfg(test)]
mod tests {
    use super::*;
    use etere_dsp::ident::{Ident, Snap};
    use etere_dsp::scan::Detection;
    use etere_dsp::tlm300::synth::{frame, Burst, Gen};
    use etere_dsp::tlm300::Pair;
    use etere_dsp::SignalLog;

    const RATE: u32 = 500_000;
    const SAME_HZ: f64 = 3_000.0;

    #[test]
    fn budget_is_one_free_and_five_percent() {
        assert_eq!(allowance(0.0, 0.0), Some(3.0));
        assert_eq!(allowance(3.0, 20.0), None, "1 s left");
        assert_eq!(allowance(3.0, 30.0), Some(1.5));
        assert_eq!(allowance(3.0, 200.0), Some(3.0), "never longer than one listening");
        // Always listening when allowed: the total stays within the budget.
        let (mut spent, mut t) = (0.0, 0.0);
        while t < 600.0 {
            let s = allowance(spent, t).unwrap_or(0.0);
            spent += s;
            t += s + 0.1;
            assert!(spent <= FREE_S + SHARE * t + 1e-9);
        }
        assert!(spent > 30.0);
    }

    #[test]
    fn waits_double_up_to_eight_sightings() {
        let mut w = Lines::default();
        let f = 100e6;
        let mut pass = 0;
        w.hinted(f, SAME_HZ, pass, 0.0);
        for expect in [1, 2, 4, 8, 8] {
            w.failed(f, SAME_HZ);
            let mut waited = 0;
            // Seen again and again, never in consecutive passes.
            loop {
                pass += 2;
                if w.ready(f + 500.0, SAME_HZ, pass, pass as f64) {
                    break;
                }
                w.sighted(f + 500.0, SAME_HZ, pass, pass as f64);
                waited += 1;
            }
            assert_eq!(waited, expect);
        }
        w.failed(f, SAME_HZ);
        assert!(w.ready(100.0125e6, SAME_HZ, pass, 0.0), "another line does not wait");
    }

    #[test]
    fn only_a_transmission_just_begun_is_listened_to() {
        let mut w = Lines::default();
        let f = 100e6;
        // Hinted by a snapshot of the transmission in progress: too late.
        w.hinted(f, SAME_HZ, 7, 0.7);
        assert!(!w.ready(f, SAME_HZ, 7, 0.75) && !w.ready(f, SAME_HZ, 8, 0.8));
        // Passes of 0.1 s, the row there again from pass 10 on.
        assert!(w.ready(f, SAME_HZ, 10, 1.05));
        w.sighted(f, SAME_HZ, 10, 1.0);
        for (pass, now, want) in [(11, 1.2, true), (12, 1.3, true), (14, 1.5, false), (40, 4.0, false), (52, 5.2, true)] {
            for p in 11..pass {
                w.sighted(f, SAME_HZ, p, p as f64 / 10.0);
            }
            assert_eq!(w.ready(f, SAME_HZ, pass, now), want, "pass {pass}");
        }
        // Gone for a pass and back: another transmission.
        assert!(w.ready(f, SAME_HZ, 70, 7.0));
        w.sighted(f, SAME_HZ, 70, 6.9);
        assert!(!w.ready(f, SAME_HZ, 71, 7.5));
    }

    fn entries(rows: &[(f64, f32, bool, bool)]) -> Vec<LogEntry> {
        let mut log = SignalLog::new(5_000.0);
        for &(f, snr, hint, named) in rows {
            let d = Detection { centre_hz: f, lo_hz: f - 3e3, hi_hz: f + 3e3, width_hz: 6e3, width_6db_hz: 5e3, peak_hz: f, peak_dbfs: snr - 90.0, snr_db: snr, floor_dbfs: -90.0, flatness_db: -1.0, truncated: false, image_suspect: false, pedestal: false };
            log.add_seen(&d, 0, Some(0), 0, 40.0);
            let id = log.entries().iter().find(|e| e.centre_hz == f).unwrap().id;
            log.add_snapshot(id, f, Snap { ident: Ident::ModulationFm, confidence: 90, extra: 0 });
            if hint {
                log.note_tlm_hint(id, f);
            }
            if named {
                log.note_telemetry(id, f);
            }
        }
        log.entries().to_vec()
    }

    #[test]
    fn rows_of_one_tuning_strongest_first() {
        let e = entries(&[
            (160.00e6, 15.0, true, false),
            (160.10e6, 25.0, true, false),
            (160.20e6, 40.0, false, false),
            (160.30e6, 35.0, true, true),
            (160.40e6, 10.0, true, true),
            (160.50e6, 20.0, true, false),
            (160.60e6, 30.0, true, false),
            (170.00e6, 12.0, true, false),
        ]);
        let id = |f: f64| e.iter().find(|x| x.centre_hz == f).unwrap().id;
        assert!(eligible(&e[0], 0) && !eligible(&e[0], 1), "only a row just sighted");
        assert!(!e.iter().any(|x| x.centre_hz == 160.20e6 && eligible(x, 0)), "no hint, no listening");
        let tune = |f: f64| Some((f >= 165e6) as usize);
        let (t, p) = choose(&e, 0, &[id(160.00e6), id(160.10e6), id(170.00e6)], tune).unwrap();
        assert_eq!(t, 0);
        let got: Vec<(f64, Role)> = p.iter().map(|p| (p.freq_hz, p.role)).collect();
        // Room for one more after the stronger named row: the strongest of
        // those that wait. The weaker named row says nothing.
        assert_eq!(got, [(160.10e6, Role::Wanted), (160.00e6, Role::Wanted), (160.30e6, Role::Reference), (160.60e6, Role::Along)]);
        assert!(choose(&e, 0, &[], tune).is_none());
    }

    /// Interleaved i8 of stations (offset, amplitude, starts, octets) sending
    /// one burst each.
    fn scene(stations: &[(f64, f32, f64, &[u8])], seconds: f64) -> Vec<i8> {
        let n = (seconds * RATE as f64) as usize;
        let mut sum = vec![Complex32::new(0.0, 0.0); n];
        for (k, &(off, amp, start, octets)) in stations.iter().enumerate() {
            let mut g = Gen::new(RATE as f64, 7 + k as u64);
            g.burst(&Burst { lead_s: 0.4, ..Burst::new(Pair::High, octets.to_vec()) });
            let at = (start * RATE as f64) as usize;
            for (s, x) in sum[at..].iter_mut().zip(g.fm(off, None)) {
                *s += x * amp;
            }
        }
        let mut lcg = 1u32;
        let mut noise = || {
            lcg = lcg.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            (lcg >> 24) as f32 / 64.0 - 2.0
        };
        sum.iter().flat_map(|z| [z.re, z.im]).map(|v| (v * 127.0 + noise()).round() as i8).collect()
    }

    fn listen(iq: &[i8], rows: &[(f64, f32, Role)], seconds: f64) -> (f64, Vec<Heard>) {
        listen_as(iq, rows, seconds, true)
    }

    fn listen_as(iq: &[i8], rows: &[(f64, f32, Role)], seconds: f64, fresh: bool) -> (f64, Vec<Heard>) {
        let picks = rows.iter().enumerate().map(|(i, &(freq_hz, snr_db, role))| Pick { id: i as u32, freq_hz, snr_db, role }).collect();
        let mut l = TlmListen::new(picks, 0.0, RATE, 0, seconds, fresh);
        let mut at = 0;
        for b in iq.chunks(8_192) {
            let over = l.feed(b, at);
            at += (b.len() / 2) as u64;
            if over {
                break;
            }
        }
        (l.seconds(), l.results().into_iter().map(|r| r.1).collect())
    }

    #[test]
    fn only_a_valid_checksum_names() {
        let good = frame(0x16, [0x5A, 0xC3], 0x21, &[0x10, 0x20]);
        let mut bad = good.clone();
        let k = bad.len() - 2;
        bad[k] ^= 0x10;
        // Length with bit 7 set: counted elsewhere, names nothing here.
        let mut bit7 = good.clone();
        bit7[1] |= 0x80;
        let (secs, h) = listen(&scene(&[(60e3, 0.3, 0.1, &good)], 4.0), &[(60e3, 30.0, Role::Wanted)], 3.0);
        assert_eq!(h, [Heard::Message]);
        assert!((0.8..1.2).contains(&secs), "ends with the message: {secs}");
        for octets in [&bad, &bit7] {
            let (secs, h) = listen(&scene(&[(60e3, 0.3, 0.1, octets)], 4.0), &[(60e3, 30.0, Role::Wanted)], 3.0);
            assert_eq!(h, [Heard::Nothing]);
            assert!((1.3..1.8).contains(&secs), "ends with the transmission: {secs}");
            assert!((2.5..3.0).contains(&listen_as(&scene(&[(60e3, 0.3, 0.1, octets)], 4.0), &[(60e3, 30.0, Role::Wanted)], 3.0, false).0), "waits for the answer");
        }
        for (fresh, quiet) in [(true, QUIET_START_S), (false, QUIET_S)] {
            let (secs, h) = listen_as(&scene(&[], 4.0), &[(60e3, 30.0, Role::Wanted)], 3.0, fresh);
            assert_eq!(h, [Heard::Nothing]);
            assert!((secs - quiet).abs() < 0.05, "{secs}");
        }
        // A silent row along does not keep it going; the budget cuts it.
        let iq = scene(&[(60e3, 0.3, 0.1, &good)], 4.0);
        let (secs, h) = listen(&iq, &[(60e3, 30.0, Role::Wanted), (-90e3, 30.0, Role::Along)], 3.0);
        assert_eq!(h, [Heard::Message, Heard::Nothing]);
        assert!(secs < 1.4, "{secs}");
        assert_eq!(listen(&iq, &[(60e3, 30.0, Role::Wanted)], 0.5).1, [Heard::Nothing]);
    }

    #[test]
    fn a_copy_of_a_stronger_row_is_not_named() {
        let a = frame(0x16, [0x5A, 0xC3], 0x21, &[0x10, 0x20]);
        let b = frame(0x16, [0x5A, 0xC4], 0x21, &[0x10, 0x20]);
        let rows = [(60e3, 35.0, Role::Wanted), (-90e3, 20.0, Role::Wanted)];
        // The same message at the same instant.
        assert_eq!(listen(&scene(&[(60e3, 0.4, 0.1, &a), (-90e3, 0.1, 0.1, &a)], 3.0), &rows, 3.0).1, [Heard::Message, Heard::Copy]);
        // Another message, or the same one later: two stations.
        assert_eq!(listen(&scene(&[(60e3, 0.4, 0.1, &a), (-90e3, 0.1, 0.1, &b)], 3.0), &rows, 3.0).1, [Heard::Message; 2]);
        assert_eq!(listen(&scene(&[(60e3, 0.4, 0.1, &a), (-90e3, 0.1, 0.4, &a)], 3.0), &rows, 3.0).1, [Heard::Message; 2]);
        // The stronger row named earlier: decoded, not judged.
        let rows = [(60e3, 35.0, Role::Reference), (-90e3, 20.0, Role::Wanted)];
        assert_eq!(listen(&scene(&[(60e3, 0.4, 0.1, &a), (-90e3, 0.1, 0.1, &a)], 3.0), &rows, 3.0).1, [Heard::Copy]);
    }

    /// Processing time of a listening at the scan's rate, one to four rows:
    /// `cargo test --release -p etere-app tlm_listening_cost -- --ignored --nocapture`.
    #[test]
    #[ignore]
    fn tlm_listening_cost() {
        let rate = 20_000_000u32;
        let iq: Vec<i8> = (0..2 * rate as usize / 10).map(|i| (i * 37 % 23) as i8 - 11).collect();
        for n in 1..=MAX_ROWS {
            let picks = (0..n).map(|i| Pick { id: i as u32, freq_hz: 1e6 * (i as f64 + 0.3), snr_db: 30.0, role: Role::Wanted }).collect();
            let mut l = TlmListen::new(picks, 0.0, rate, 0, 3.0, false);
            let t = std::time::Instant::now();
            for k in 0..10u64 {
                for (j, b) in iq.chunks(crate::source::SCAN_BLOCK).enumerate() {
                    l.feed(b, k * iq.len() as u64 / 2 + (j * crate::source::SCAN_BLOCK / 2) as u64);
                }
            }
            eprintln!("{n} rows at 20 MS/s: {:.1} % of a core", 100.0 * t.elapsed().as_secs_f64());
        }
    }
}
