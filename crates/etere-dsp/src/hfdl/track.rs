//! From decoded bursts to what a person reads: who speaks to whom, in
//! words, one row per message.
//!
//! A frame names an aircraft by a number the station gave it at log-on. The
//! flight is learnt from what is heard: a log-on request carries address
//! and flight, its confirmation gives that address a number, performance
//! data give the flight of a number. Long messages come in segments and
//! make a row when the last one is in.

use super::pdu::{self, Fix, Frame, Link, Net, Pdu, Segment, Squitter};
use super::stations::{self, TABLE_VERSION};
use super::Burst;
use std::collections::{BTreeMap, HashMap};

/// A number's flight is forgotten when it has not been heard for this long.
const FORGET_S: f64 = 3600.0;
/// Segments of a message wait this long for the others.
const SEGMENTS_S: f64 = 180.0;
/// Characters of a text shown in the row (all of it in the details).
const SHOWN: usize = 70;

/// One row.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Row {
    /// Its number in the list (kept while the row is updated).
    pub id: u64,
    /// Time of the burst, unix s.
    pub unix: f64,
    /// Dial frequency of the channel, Hz.
    pub channel_hz: f64,
    pub from: String,
    pub to: String,
    /// The ground station speaking or spoken to.
    pub station: u8,
    pub message: String,
    /// Degrees, north and east positive.
    pub position: Option<(f64, f64)>,
    /// What the row opens to: one line each, the first about the message.
    pub details: Vec<String>,
    /// A station's own broadcast: one row, heard so many times.
    pub squitter: bool,
    pub count: u64,
}

impl Row {
    /// The station speaks.
    pub fn from_ground(&self) -> bool {
        self.from == stations::name(self.station)
    }
}

/// What is known of a number on a station.
#[derive(Clone, Debug, Default)]
struct Known {
    address: Option<u32>,
    flight: String,
    heard: f64,
}

/// Station, aircraft number, from the aircraft, reference number, priority.
type Key = (u8, u8, bool, u8, u8);

#[derive(Default)]
struct Partial {
    since: f64,
    parts: BTreeMap<u8, Vec<u8>>,
    /// Number of the last segment, once seen.
    last: Option<u8>,
}

#[derive(Default)]
pub struct Tracker {
    numbers: HashMap<(u8, u8), Known>,
    /// Flight of an address, and when it was heard.
    flights: HashMap<u32, (String, f64)>,
    partial: HashMap<Key, Partial>,
    /// Messages made whole lately: a repetition gives no second row.
    whole: HashMap<Key, (Vec<u8>, f64)>,
}

/// "17 967".
pub fn khz_text(khz: f64) -> String {
    let k = khz.floor() as i64;
    let mut s = if k >= 1000 { format!("{} {:03}", k / 1000, k % 1000) } else { k.to_string() };
    let rest = ((khz - k as f64) * 10.0).round() as i64;
    if rest > 0 {
        s.push_str(&format!(".{rest}"));
    }
    s
}

/// "4B0A11".
fn hex(address: u32) -> String {
    format!("{address:06X}")
}

fn octets_text(b: &[u8]) -> String {
    b.iter().map(|o| format!("{o:02X}")).collect::<Vec<_>>().join(" ")
}

fn count_text(n: usize, one: &str) -> String {
    format!("{n} {one}{}", if n == 1 { "" } else { "s" })
}

fn clock(s: u32) -> String {
    format!("{:02}:{:02}:{:02}", s / 3600 % 24, s / 60 % 60, s % 60)
}

/// "Al Muharraq 17 967, 21 982 kHz"; how many when its list does not say
/// which they are.
fn station_freqs(id: u8, bits: u32) -> String {
    let f = stations::frequencies(id, bits);
    if f.is_empty() {
        return match bits.count_ones() {
            0 => format!("{} (none)", stations::name(id)),
            n => format!("{} ({})", stations::name(id), if n == 1 { "1 frequency".to_string() } else { format!("{n} frequencies") }),
        };
    }
    format!("{} {} kHz", stations::name(id), f.iter().map(|&k| khz_text(k as f64)).collect::<Vec<_>>().join(", "))
}

/// A text on one line, cut after [`SHOWN`] characters.
fn short(t: &str) -> String {
    let t = t.split_whitespace().collect::<Vec<_>>().join(" ");
    if t.chars().count() <= SHOWN {
        t
    } else {
        format!("{}\u{2026}", t.chars().take(SHOWN).collect::<String>().trim_end())
    }
}

/// What a unit says: row text, words for the details, more detail lines,
/// position.
#[derive(Default)]
struct Said {
    message: String,
    about: Vec<String>,
    lines: Vec<String>,
    fix: Option<Fix>,
}

impl Said {
    fn new(message: impl Into<String>) -> Said {
        Said { message: message.into(), ..Default::default() }
    }
}

impl Tracker {
    /// The rows of a burst received at `unix` (s). A squitter's row has
    /// `count` 1: the list adds it to the one it has.
    pub fn take(&mut self, b: &Burst, unix: f64) -> Vec<Row> {
        self.forget(unix);
        let mut rows = match &b.pdu {
            Pdu::Squitter(s) => vec![squitter_row(s)],
            Pdu::Frame(f) => self.frame(f, unix),
        };
        let quality = format!(
            "{} bit/s · {} slot · S/N {:.0} dB · tuning error {}{} Hz corrected · check ok",
            b.rate,
            if b.slots == 1 { "single" } else { "double" },
            b.snr_db,
            if b.offset_hz.round() < 0.0 { "\u{2212}" } else { "+" },
            b.offset_hz.round().abs()
        );
        let damaged: usize = if let Pdu::Frame(f) = &b.pdu { f.groups.iter().map(|g| g.damaged).sum() } else { 0 };
        for r in &mut rows {
            r.unix = unix;
            r.channel_hz = b.channel_hz;
            r.count = 1;
            r.details.push(match damaged {
                0 => quality.clone(),
                n => format!("{quality} ({} of the same burst damaged)", if n == 1 { "another message".to_string() } else { format!("{n} other messages") }),
            });
        }
        rows
    }

    fn forget(&mut self, now: f64) {
        // Also what lies in the future: a recording that started again.
        let old = |t: f64, s: f64| now - t > s || t - now > s;
        self.numbers.retain(|_, k| !old(k.heard, FORGET_S));
        self.flights.retain(|_, f| !old(f.1, FORGET_S));
        self.partial.retain(|_, p| !old(p.since, SEGMENTS_S));
        self.whole.retain(|_, w| !old(w.1, SEGMENTS_S));
    }

    /// Flight, else address, else "aircraft 34".
    fn aircraft(&self, station: u8, id: u8, address: Option<u32>) -> String {
        let k = self.numbers.get(&(station, id));
        let address = address.or(k.and_then(|k| k.address));
        if let Some(f) = k.map(|k| &k.flight).filter(|f| !f.is_empty()) {
            return f.clone();
        }
        match address {
            Some(a) => self.flights.get(&a).map_or_else(|| hex(a), |f| f.0.clone()),
            None if id == 0 => "everyone".into(),
            None if id == 255 => "aircraft not logged on".into(),
            None => format!("aircraft {id}"),
        }
    }

    fn frame(&mut self, f: &Frame, now: f64) -> Vec<Row> {
        let mut rows = Vec::new();
        for g in &f.groups {
            if let Some(k) = self.numbers.get_mut(&(f.station, g.aircraft)) {
                k.heard = now;
            }
            for l in &g.links {
                let mut address = None;
                let mut gone = false;
                let said = match l {
                    Link::LogOn { address: a, dls, resume, net } => {
                        address = Some(*a);
                        let mut s = net.as_ref().map(|n| self.net(n, f.station, g.aircraft, Some(*a), now)).unwrap_or_default();
                        s.message = if *resume { "Log-on (resume)" } else { "Log-on request" }.into();
                        s.about.insert(0, if *resume { "log-on request, resuming an earlier session" } else { "log-on request" }.into());
                        if *dls {
                            s.about.push("direct link service".into());
                        }
                        Some(s)
                    }
                    Link::Confirm { address: a, aircraft, resume, .. } => {
                        address = Some(*a);
                        // The number is this aircraft's now, and only this.
                        self.numbers.retain(|k, v| k.0 != f.station || v.address != Some(*a));
                        let flight = self.flights.get(a).map(|f| f.0.clone()).unwrap_or_default();
                        self.numbers.insert((f.station, *aircraft), Known { address: Some(*a), flight, heard: now });
                        let mut s = Said::new(if *resume { "Log-on confirmed (resume)" } else { "Log-on confirmed" });
                        s.about.push(format!("the station gives it number {aircraft}"));
                        Some(s)
                    }
                    Link::Denied { address: a, reason } => {
                        address = Some(*a);
                        let mut s = Said::new(format!("Log-on denied: {}", pdu::denied_reason(*reason)));
                        s.about.push(format!("log-on denied, reason {reason}: {}", pdu::denied_reason(*reason)));
                        Some(s)
                    }
                    Link::LogOff { address: a, reason } => {
                        address = Some(*a);
                        gone = true;
                        let mut s = Said::new(format!("Log-off: {}", pdu::log_off_reason(*reason)));
                        s.about.push(format!("log-off, reason {reason}: {}", pdu::log_off_reason(*reason)));
                        Some(s)
                    }
                    Link::Data { net, .. } => net.as_ref().map(|n| self.net(n, f.station, g.aircraft, None, now)),
                    Link::Segment(s) => self.segment(s, (f.station, g.aircraft, f.down, s.rn, s.priority), now).map(|(b, n)| {
                        let mut s = self.net(&Net::parse(&b), f.station, g.aircraft, None, now);
                        if n > 1 {
                            s.about.push(format!("received in {n} parts"));
                        }
                        s
                    }),
                    Link::Other(b) => {
                        let mut s = Said::new(format!("Unknown message, {}", count_text(b.len(), "octet")));
                        s.lines.push(octets_text(b));
                        Some(s)
                    }
                };
                let Some(said) = said else { continue };
                let known = address.or(self.numbers.get(&(f.station, g.aircraft)).and_then(|k| k.address));
                let who = self.aircraft(f.station, g.aircraft, address);
                let mut head = vec![who.clone()];
                if let Some(a) = known {
                    head.push(format!("aircraft address {}", hex(a)));
                }
                if !matches!(g.aircraft, 0 | 255) && !who.starts_with("aircraft ") && !matches!(l, Link::Confirm { .. }) {
                    head.push(format!("number {} on this station", g.aircraft));
                }
                head.extend(said.about);
                if let Some(x) = said.fix {
                    head.push(format!("sent at {} UTC", clock(x.utc_s)));
                }
                let station = stations::name(f.station);
                let (from, to) = if f.down { (who, station) } else { (station, who) };
                rows.push(Row {
                    from,
                    to,
                    station: f.station,
                    message: said.message,
                    position: said.fix.filter(Fix::valid).map(|x| (x.lat, x.lon)),
                    details: std::iter::once(head.join(" · ")).chain(said.lines).collect(),
                    ..Default::default()
                });
                if gone {
                    self.numbers.remove(&(f.station, g.aircraft));
                    self.numbers.retain(|k, v| k.0 != f.station || v.address != address);
                }
            }
        }
        rows
    }

    /// A segment in; the whole message when nothing is missing, and the
    /// number of its parts.
    fn segment(&mut self, s: &Segment, key: Key, now: f64) -> Option<(Vec<u8>, usize)> {
        let p = self.partial.entry(key).or_default();
        // The same place with other content, or places beyond the end: the
        // reference number serves a new message.
        let clash = p.parts.get(&s.place).is_some_and(|d| *d != s.data) || p.last.is_some_and(|l| s.place > l) || (!s.more && p.parts.keys().next_back().is_some_and(|&k| k > s.place));
        if clash {
            *p = Partial::default();
        }
        if p.parts.is_empty() {
            p.since = now;
        }
        p.parts.insert(s.place, s.data.clone());
        if !s.more {
            p.last = Some(s.place);
        }
        let n = p.last? as usize + 1;
        if p.parts.len() < n {
            return None;
        }
        let whole = self.partial.remove(&key)?.parts.into_values().flatten().collect::<Vec<u8>>();
        if self.whole.get(&key).is_some_and(|w| w.0 == whole) {
            return None;
        }
        self.whole.insert(key, (whole.clone(), now));
        (!whole.is_empty()).then_some((whole, n))
    }

    /// Notes which flight a number or an address is.
    fn learn(&mut self, flight: &str, station: u8, id: u8, address: Option<u32>, now: f64) {
        if flight.is_empty() {
            return;
        }
        let address = if matches!(id, 0 | 255) {
            address
        } else {
            let k = self.numbers.entry((station, id)).or_default();
            k.flight = flight.to_string();
            k.heard = now;
            address.or(k.address)
        };
        if let Some(a) = address {
            self.flights.insert(a, (flight.to_string(), now));
        }
    }

    fn net(&mut self, n: &Net, station: u8, id: u8, address: Option<u32>, now: f64) -> Said {
        let data = |name: &str, b: &[u8]| {
            let mut s = Said::new(format!("{name}, {}", count_text(b.len(), "octet")));
            s.lines.push(octets_text(b));
            s
        };
        match n {
            Net::Acars(m) => {
                // Line ends come as bars.
                let text = m.text.trim_matches(|c: char| c == '|' || c.is_whitespace());
                let mut s = Said::new(if text.is_empty() { format!("ACARS {}, no text", m.label) } else { format!("ACARS {}: \u{201c}{}\u{201d}", m.label, short(&text.replace('|', " "))) });
                s.about.push(format!("registration {}", m.registration.trim_start_matches('.')));
                if let Some(f) = &m.flight {
                    s.about.push(format!("flight {}", f.trim()));
                }
                s.about.push(format!("ACARS label {}, block {}{}", m.label, m.block_id, if m.more { ", more blocks follow" } else { "" }));
                if let Some(n) = &m.msg_no {
                    s.about.push(format!("message {n}"));
                }
                if !text.is_empty() {
                    s.lines.extend(text.split('|').map(str::trim_end).filter(|l| !l.is_empty()).map(str::to_string));
                }
                s
            }
            Net::Performance(p) => {
                self.learn(&p.flight, station, id, address, now);
                let mut s = Said::new("Performance report");
                s.about.push(format!("flight leg {}", p.leg));
                s.fix = Some(p.fix);
                let khz = stations::frequencies(p.station, p.freq_id.checked_sub(1).map_or(0, |b| 1u32.checked_shl(b as u32).unwrap_or(0)));
                s.lines.push(format!("On {}{}", stations::name(p.station), khz.first().map_or_else(String::new, |&k| format!(" {} kHz (table {TABLE_VERSION})", khz_text(k as f64)))));
                // The four rates, fastest first; those never used left out.
                let rates = |a: &[u8; 4], b: &[u8; 4], word: &str| {
                    let t: Vec<String> = [1800, 1200, 600, 300].iter().zip(a.iter().zip(b)).filter(|(_, (a, b))| **a > 0 || **b > 0).map(|(r, (a, b))| format!("{a} at {r} bit/s ({b} {word})")).collect();
                    if t.is_empty() {
                        "none".to_string()
                    } else {
                        t.join(", ")
                    }
                };
                s.lines.push(format!("Messages received: {} · sent: {}", rates(&p.received, &p.errors, "with errors"), rates(&p.sent, &p.delivered, "delivered at once")));
                s.lines.push(format!("Station broadcasts received {}, lost {} · frequency searches {} (previous leg {}) · last frequency change: {}", p.squitters, p.squitters_lost, p.searches[1], p.searches[0], pdu::change_reason(p.change)));
                s
            }
            Net::Frequencies(q) => {
                self.learn(&q.flight, station, id, address, now);
                let mut s = Said::new("Frequency report");
                s.fix = Some(q.fix);
                let heard: Vec<String> = q.stations.iter().filter(|x| x.1 != 0).map(|x| station_freqs(x.0, x.1)).collect();
                let deaf: Vec<String> = q.stations.iter().filter(|x| x.1 == 0).map(|x| stations::name(x.0)).collect();
                if !heard.is_empty() {
                    s.lines.push(format!("Hears: {} (table {TABLE_VERSION})", heard.join(" · ")));
                }
                if !deaf.is_empty() {
                    s.lines.push(format!("Does not hear: {}", deaf.join(", ")));
                }
                s
            }
            Net::SystemTable { part, parts, version, stations: list } => {
                let mut s = Said::new(format!("System table {version}, part {part} of {parts}"));
                for t in list {
                    let f: Vec<String> = t.freqs.iter().map(|f| khz_text(f.0 as f64 / 1e3)).collect();
                    s.lines.push(format!("{} ({:.2}, {:.2}): {} kHz", stations::name(t.station), t.lat, t.lon, f.join(", ")));
                }
                s
            }
            Net::TableRequest(m) => {
                let parts: Vec<String> = (0..16).filter(|i| m >> i & 1 == 1).map(|i| (i + 1).to_string()).collect();
                Said::new(if *m == u16::MAX { "Asks for the system table".to_string() } else { format!("Asks for the system table, part {}", parts.join(", ")) })
            }
            Net::Echo(b) => data("Echo test", b),
            Net::Enveloped(b) => data("Data", b),
            Net::Packet(name, b) => data(&format!("Network packet, {name}"), b),
            Net::Other(b) => data("Unknown message", b),
        }
    }
}

fn squitter_row(s: &Squitter) -> Row {
    let mut head = vec![stations::full_name(s.station)];
    head.push(if s.utc_sync { "clock on UTC" } else { "clock not on UTC" }.into());
    head.push(format!("frame {} of the day, offset {}", s.frame, count_text(s.offset as usize, "slot")));
    head.push(format!("{} of 12 slots free for any aircraft", s.free_slots));
    head.push(format!("system table {}", s.table));
    let note = match s.change {
        1 => ", channel closing",
        2 => ", about to change frequency",
        3 => ", closing",
        _ => "",
    };
    let others: Vec<String> = s.others.iter().filter(|o| o.0 != 0).map(|o| station_freqs(o.0, o.2)).collect();
    let mut details = vec![head.join(" · "), format!("On the air: {} (table {TABLE_VERSION})", station_freqs(s.station, s.freqs))];
    if !others.is_empty() {
        details.push(format!("Other stations: {} (table {TABLE_VERSION})", others.join(" · ")));
    }
    Row {
        from: stations::name(s.station),
        to: "everyone".into(),
        station: s.station,
        message: format!("Station on the air{note}"),
        position: stations::station(s.station).map(|s| (s.lat, s.lon)),
        details,
        squitter: true,
        ..Default::default()
    }
}

/// The rows as the panel keeps them: messages, and one row per station and
/// channel for the broadcasts.
#[derive(Clone, Debug, Default)]
pub struct Rows {
    /// Newest last.
    pub messages: std::collections::VecDeque<Row>,
    pub stations: Vec<Row>,
    next: u64,
}

/// Messages kept.
pub const KEEP: usize = 500;

impl Rows {
    pub fn add(&mut self, r: Row) {
        self.next += 1;
        let r = Row { id: self.next, ..r };
        if r.squitter {
            match self.stations.iter_mut().find(|s| s.station == r.station && s.channel_hz == r.channel_hz) {
                Some(s) => *s = Row { id: s.id, count: s.count + 1, ..r },
                None => self.stations.push(r),
            }
        } else {
            if self.messages.len() >= KEEP {
                self.messages.pop_front();
            }
            self.messages.push_back(r);
        }
    }

    pub fn len(&self) -> usize {
        self.messages.len() + self.stations.len()
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    pub fn clear(&mut self) {
        self.messages.clear();
        self.stations.clear();
    }

    /// In the order shown: messages newest first, then the stations, the
    /// last heard first.
    pub fn shown(&self) -> Vec<&Row> {
        let mut st: Vec<&Row> = self.stations.iter().collect();
        st.sort_by(|a, b| b.unix.total_cmp(&a.unix));
        self.messages.iter().rev().chain(st).collect()
    }
}

impl Row {
    /// The message's text in the row; a station's says how often it was
    /// heard.
    pub fn text(&self) -> String {
        if self.squitter && self.count > 1 {
            format!("{} · heard {} times", self.message, self.count)
        } else {
            self.message.clone()
        }
    }
}
