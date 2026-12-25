//! Decoded content for the window's "Digitale" panel: messages and
//! positions read with a valid checksum, one [`DataItem`] each, with the
//! frequency they were received on.
//!
//! The digital worker builds the items wherever it formats a
//! content-bearing event for the log (TETRA short data, status messages and
//! LIP positions, DMR text, data and GPS, APRS messages / status /
//! positions / weather, ACARS and VDL2 texts, POCSAG and FLEX messages, DSC calls) and pushes
//! them into an
//! [`ItemQueue`]; the window copies only the items it has not seen yet
//! (sequence number, no lock while nothing is new). Nothing here runs on
//! the audio path.

use std::collections::VecDeque;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Mutex;

use etere_dsp::ax25;
use etere_dsp::data::{DataEvent, Message as DataMessage};
use etere_dsp::pocsag::Kind as PocsagKind;
use etere_dsp::vdl2::Payload;

/// What an item says.
#[derive(Clone, Debug, PartialEq)]
pub enum ItemKind {
    /// A text: `from` / `to` as read (empty when not sent); `note`: a short
    /// qualifier shown in the header line ("status", "alias"), or empty.
    Message { from: String, to: String, text: String, note: &'static str },
    /// A station's position; `note`: speed, altitude, weather, comment.
    Position { station: String, lat: f64, lon: f64, note: String },
    /// Data that is not text (the window keeps one row per sender):
    /// `what` says what it is, `raw` its octets in hexadecimal.
    Data { from: String, to: String, what: String, raw: String },
}

/// One decoded item.
#[derive(Clone, Debug, PartialEq)]
pub struct DataItem {
    /// Local time of day, "HH:MM:SS".
    pub clock: String,
    /// Wall-clock time, seconds since 1970 (repeats within 60 s collapse).
    pub unix_s: f64,
    /// Frequency the item was received on (centre + offset), Hz.
    pub freq_hz: f64,
    /// "TETRA", "DMR", "APRS", "ACARS", "VDL2", "POCSAG", "FLEX", "DSC".
    pub system: &'static str,
    pub kind: ItemKind,
}

/// Items kept for the window between two of its copies (it copies every
/// frame it draws; 256 is far more than arrive meanwhile).
pub const QUEUE_KEEP: usize = 256;

/// Worker -> window.
#[derive(Default)]
pub struct ItemQueue {
    items: Mutex<VecDeque<DataItem>>,
    /// Items ever pushed (the sequence number the window follows).
    total: AtomicU64,
}

impl ItemQueue {
    pub fn push(&self, it: DataItem) {
        let mut q = self.items.lock().unwrap_or_else(|p| p.into_inner());
        if q.len() >= QUEUE_KEEP {
            q.pop_front();
        }
        q.push_back(it);
        self.total.fetch_add(1, Ordering::Release);
    }

    /// Items ever pushed.
    pub fn total(&self) -> u64 {
        self.total.load(Ordering::Acquire)
    }

    /// Appends to `out` the items pushed after the first `seen` (the ones
    /// still kept) and returns the new count to remember. Locks only when
    /// something is new.
    pub fn since(&self, seen: u64, out: &mut Vec<DataItem>) -> u64 {
        if self.total() == seen {
            return seen;
        }
        let q = self.items.lock().unwrap_or_else(|p| p.into_inner());
        let total = self.total.load(Ordering::Acquire);
        let new = total.saturating_sub(seen).min(q.len() as u64) as usize;
        out.extend(q.iter().skip(q.len() - new).cloned());
        total
    }
}

/// Wall-clock seconds since 1970.
pub fn unix_now() -> f64 {
    std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_or(0.0, |d| d.as_secs_f64())
}

/// Octets as "02 01 13 ..." (at most `max`, then "…").
pub fn hex_octets(b: &[u8], max: usize) -> String {
    let mut s = b.iter().take(max).map(|x| format!("{x:02X}")).collect::<Vec<_>>().join(" ");
    if b.len() > max {
        s.push_str(" …");
    }
    s
}

fn msg(from: impl Into<String>, to: impl Into<String>, text: impl Into<String>, note: &'static str) -> ItemKind {
    ItemKind::Message { from: from.into(), to: to.into(), text: text.into(), note }
}

/// The second item of a DSC call that says where a ship is: the station on
/// the map.
pub fn dsc_place(e: &DataEvent) -> Option<ItemKind> {
    let DataMessage::Dsc(c) = &e.message else { return None };
    c.place().map(|p| ItemKind::Position { station: p.station.clone(), lat: p.at.lat, lon: p.at.lon, note: p.note.clone() })
}

/// The item of a data message with a valid checksum (None for failed
/// bursts and for content with nothing to read: acknowledgements, empty
/// ACARS blocks, binary VDL2 frames, POCSAG and FLEX tone-only calls, FLEX
/// instructions and network lines).
pub fn from_data(e: &DataEvent) -> Option<ItemKind> {
    if !e.is_valid() {
        return None;
    }
    match &e.message {
        DataMessage::Ax25(f) if e.system == etere_dsp::data::DataSystem::Packet9600 => packet9600(f),
        DataMessage::Ax25(f) => aprs(f),
        DataMessage::Acars(m) => acars(m),
        DataMessage::Vdl2(f) => match &f.payload {
            Payload::Acars(m) => acars(m),
            _ => None,
        },
        DataMessage::Pocsag(m) => (m.kind != PocsagKind::Tone && !m.text.trim().is_empty()).then(|| msg("", format!("RIC {}", m.ric), m.text.trim(), "")),
        DataMessage::Flex(m) => flex(m),
        DataMessage::Tlm(m) => Some(msg(format!("address {}", m.address_hex()), "", format!("command/status {:02X} · data {}", m.command(), m.data_hex()), "")),
        DataMessage::Ais(m) => ais(m),
        DataMessage::Dsc(c) => Some(msg(c.from.text(), c.to(), c.content(), "")),
        DataMessage::Undecoded { .. } => None,
    }
}

/// FLEX: texts and numbers; a binary message as data, a secure one only
/// announced.
fn flex(m: &etere_dsp::flex::FlexMessage) -> Option<ItemKind> {
    use etere_dsp::flex::{Body, FlexMessage};
    let FlexMessage::Page { number, body, incomplete, .. } = m else { return None };
    let to = format!("pager {number}");
    let note = if *incomplete { "incomplete" } else { "" };
    match body {
        Body::Text(s) | Body::Numeric(s) => (!s.trim().is_empty()).then(|| msg("", to, s.trim(), note)),
        Body::Binary { bits, hex } => Some(msg("", to, format!("binary, {bits} bits: {hex}"), note)),
        Body::Secure { .. } => Some(msg("", to, "encrypted message", "")),
        Body::Tone { .. } | Body::Instruction { .. } | Body::Roaming => None,
    }
}

/// AIS: a report with a position is a station on the map (the rest of the
/// line as its note), static data a message from the station, a type not
/// read one "dati non testuali" row.
fn ais(m: &etere_dsp::ais::msg::AisMessage) -> Option<ItemKind> {
    use etere_dsp::ais::msg::Body;
    let station = m.station();
    if m.body == Body::Unread {
        return Some(ItemKind::Data { from: station, to: String::new(), what: format!("AIS message of type {}, not read", m.msg_type), raw: hex_octets(&m.raw, 64) });
    }
    let text = m.text();
    let rest: Vec<&str> = text.split(" · ").skip(1).collect();
    if let Some((lat, lon)) = m.position().and_then(|p| Some((p.lat?, p.lon?))) {
        let at = etere_dsp::ais::msg::latlon_text(lat, lon);
        let note = rest.iter().filter(|p| **p != at).copied().collect::<Vec<_>>().join(" · ");
        return Some(ItemKind::Position { station, lat, lon, note });
    }
    Some(msg(station, "", rest.join(" · "), ""))
}

fn acars(m: &etere_dsp::acars::AcarsMessage) -> Option<ItemKind> {
    let text = m.text.trim();
    if text.is_empty() {
        return None;
    }
    let reg = m.registration.trim_start_matches('.').trim();
    let from = match m.flight.as_deref().map(str::trim).filter(|f| !f.is_empty()) {
        Some(f) if !reg.is_empty() => format!("flight {f} ({reg})"),
        Some(f) => format!("flight {f}"),
        None => reg.to_string(),
    };
    Some(msg(from, "", text, ""))
}

fn printable(b: &[u8]) -> String {
    b.iter().map(|&c| if (0x20..0x7F).contains(&c) { c as char } else { ' ' }).collect::<String>().trim().to_string()
}

/// APRS: a position (also objects, items, third-party), a message to a
/// station (acknowledgements skipped) or a status text.
pub fn aprs(f: &ax25::Frame) -> Option<ItemKind> {
    if !f.is_ui() {
        return None;
    }
    let info = f.info.as_slice();
    if let Some(p) = &f.position {
        let (station, note) = aprs_station_note(&f.source.text(), info, p.symbol.1);
        return Some(ItemKind::Position { station, lat: p.lat, lon: p.lon, note });
    }
    match info.first() {
        Some(b':') if info.len() >= 11 && info[10] == b':' => {
            let to = printable(&info[1..10]);
            let mut text = printable(&info[11..]);
            if text.starts_with("ack") || text.starts_with("rej") {
                return None;
            }
            // Message number "{nn" at the end.
            if let Some(i) = text.rfind('{') {
                text.truncate(i);
            }
            let text = text.trim().to_string();
            (!text.is_empty()).then(|| msg(f.source.text(), to, text, ""))
        }
        Some(b'>') => {
            let text = printable(&info[1..]);
            (!text.is_empty()).then(|| msg(f.source.text(), "", text, "status"))
        }
        _ => None,
    }
}

/// AX.25 9600 (satellites): APRS content as APRS; otherwise the frame as a
/// message from its source to its destination, or, when the information
/// field is not text, the whole field in hexadecimal.
fn packet9600(f: &ax25::Frame) -> Option<ItemKind> {
    if let Some(k) = aprs(f) {
        return Some(k);
    }
    let (from, to) = (f.source.text(), f.dest.text());
    let info = f.info.as_slice();
    if info.is_empty() {
        return None;
    }
    if info.iter().all(|&c| (0x20..0x7F).contains(&c) || c == b'\r' || c == b'\n') {
        let text = printable(info);
        return (!text.is_empty()).then(|| msg(from, to, text, ""));
    }
    Some(ItemKind::Data { from, to, what: format!("information field of {} bytes, not text", info.len()), raw: hex_octets(info, info.len()) })
}

/// The station named by a position report (the sender, or the object /
/// item / third-party source) and its note: speed, altitude, weather and
/// the free comment.
pub fn aprs_station_note(source: &str, info: &[u8], symbol: char) -> (String, String) {
    let Some(&t) = info.first() else { return (source.to_string(), String::new()) };
    let body = |b: &[u8]| -> Option<usize> {
        // Uncompressed: 19 bytes; compressed: 13.
        let c = *b.first()?;
        Some(if c.is_ascii_digit() || c == b' ' { 19 } else { 13 })
    };
    let (station, comment_at, uncompressed) = match t {
        b'!' | b'=' => (source.to_string(), body(&info[1..]).map(|n| 1 + n), info.get(1).is_some_and(|c| c.is_ascii_digit() || *c == b' ')),
        b'/' | b'@' => (source.to_string(), info.get(8..).and_then(body).map(|n| 8 + n), info.get(8).is_some_and(|c| c.is_ascii_digit() || *c == b' ')),
        b';' => (
            info.get(1..10).map(printable).filter(|s| !s.is_empty()).unwrap_or_else(|| source.to_string()),
            info.get(18..).and_then(body).map(|n| 18 + n),
            info.get(18).is_some_and(|c| c.is_ascii_digit() || *c == b' '),
        ),
        b')' => {
            let end = info.iter().skip(4).position(|&c| c == b'!' || c == b'_').map(|p| p + 4);
            match end {
                Some(e) => (
                    printable(&info[1..e]),
                    info.get(e + 1..).and_then(body).map(|n| e + 1 + n),
                    info.get(e + 1).is_some_and(|c| c.is_ascii_digit() || *c == b' '),
                ),
                None => (source.to_string(), None, false),
            }
        }
        b'}' => {
            let Some(colon) = info.iter().position(|&c| c == b':') else { return (source.to_string(), String::new()) };
            let hdr = printable(&info[1..colon]);
            let src = hdr.split('>').next().unwrap_or(source).to_string();
            return aprs_station_note(&src, &info[colon + 1..], symbol);
        }
        b'\'' | b'`' | 0x1C | 0x1D => {
            let mut parts = Vec::new();
            if info.len() >= 9 {
                let (a, b, c) = (info[4] as i32 - 28, info[5] as i32 - 28, info[6] as i32 - 28);
                let mut knots = a * 10 + b / 10;
                if knots >= 800 {
                    knots -= 800;
                }
                let _course = (b % 10) * 100 + c;
                if (1..600).contains(&knots) {
                    parts.push(format!("{:.0} km/h", knots as f64 * 1.852));
                }
            }
            let comment = info.get(9..).map(printable).unwrap_or_default();
            return (source.to_string(), join_note(parts, &comment));
        }
        _ => (source.to_string(), None, false),
    };
    let comment = comment_at.and_then(|i| info.get(i..)).map(|c| c.to_vec()).unwrap_or_default();
    (station, comment_note(&comment, symbol, uncompressed))
}

fn join_note(mut parts: Vec<String>, rest: &str) -> String {
    let rest = rest.trim();
    if !rest.is_empty() {
        let short: String = rest.chars().take(60).collect();
        parts.push(if rest.chars().count() > 60 { format!("{short}…") } else { short });
    }
    parts.join(", ")
}

fn digits(b: &[u8]) -> Option<i64> {
    if b.is_empty() || !b.iter().all(|c| c.is_ascii_digit()) {
        return None;
    }
    std::str::from_utf8(b).ok()?.parse().ok()
}

/// The comment after an uncompressed position: course/speed or weather
/// at its start, "/A=" altitude anywhere, the rest as text.
pub fn comment_note(c: &[u8], symbol: char, uncompressed: bool) -> String {
    let mut c = c.to_vec();
    let mut parts = Vec::new();
    if symbol == '_' {
        // Weather: "ddd/sss" wind, then gNNN, tNNN (F), rNNN, ...
        let mut w = Vec::new();
        let mut rest = 0;
        if c.len() >= 7 && c[3] == b'/' {
            if let Some(s) = digits(&c[4..7]) {
                w.push(format!("wind {:.0} km/h", s as f64 * 1.609));
            }
            rest = 7;
        }
        let mut temp = None;
        let mut i = rest;
        while i < c.len() && b"gtrpPhbcsL".contains(&c[i]) {
            let len = match c[i] {
                b'h' => 2,
                b'b' => 5,
                _ => 3,
            };
            if c[i] == b't' {
                temp = c.get(i + 1..i + 1 + len).and_then(|v| std::str::from_utf8(v).ok()?.trim().parse::<i64>().ok());
            }
            i += 1 + len;
        }
        if let Some(f) = temp {
            w.insert(0, format!("{:.0} °C", (f as f64 - 32.0) * 5.0 / 9.0));
        }
        if !w.is_empty() {
            parts.push(format!("weather: {}", w.join(", ")));
        }
        c.drain(..i.min(c.len()));
    } else if uncompressed && c.len() >= 7 && c[3] == b'/' {
        if let (Some(_course), Some(knots)) = (digits(&c[0..3]), digits(&c[4..7])) {
            if knots > 0 {
                parts.push(format!("{:.0} km/h", knots as f64 * 1.852));
            }
            c.drain(..7);
        }
    }
    let s = String::from_utf8_lossy(&c).to_string();
    let mut text = s.clone();
    if let Some(i) = s.find("/A=") {
        if let Some(ft) = s.get(i + 3..i + 9).and_then(|v| v.parse::<i64>().ok()) {
            parts.push(format!("{:.0} m", ft as f64 * 0.3048));
            text = format!("{}{}", &s[..i], &s[i + 9..]);
        }
    }
    join_note(parts, &printable(text.as_bytes()))
}

#[cfg(test)]
mod tests {
    use super::*;
    use etere_dsp::data::{Check, DataSystem};

    fn addr(call: &str, ssid: u8, last: bool) -> [u8; 7] {
        let mut a = [b' ' << 1; 7];
        for (i, c) in call.bytes().enumerate() {
            a[i] = c << 1;
        }
        a[6] = 0x60 | (ssid << 1) | last as u8;
        a
    }

    fn frame(src: &str, info: &[u8]) -> ax25::Frame {
        let mut raw = Vec::new();
        raw.extend(addr("APRS", 0, false));
        raw.extend(addr(src, 9, true));
        raw.extend([0x03, 0xF0]);
        raw.extend_from_slice(info);
        ax25::Frame::parse(&raw).expect("frame")
    }

    fn ev(f: ax25::Frame) -> DataEvent {
        DataEvent { time: 0.0, system: DataSystem::Aprs, check: Check::Valid { corrected: 0 }, message: DataMessage::Ax25(f), text: String::new() }
    }

    #[test]
    fn flex_pages_and_what_is_only_an_event() {
        use etere_dsp::flex::{Body, FlexMessage};
        let item = |body: Body, incomplete| {
            let message = DataMessage::Flex(FlexMessage::Page { number: 1_234_567, body, incomplete, rate: 6400 });
            from_data(&DataEvent { time: 0.0, system: DataSystem::Flex, check: Check::Valid { corrected: 0 }, message, text: String::new() })
        };
        assert_eq!(item(Body::Text("HELLO".into()), false), Some(msg("", "pager 1234567", "HELLO", "")));
        assert_eq!(item(Body::Text("HEL".into()), true), Some(msg("", "pager 1234567", "HEL", "incomplete")));
        assert_eq!(item(Body::Numeric("0123 ".into()), false), Some(msg("", "pager 1234567", "0123", "")));
        assert_eq!(item(Body::Secure { words: 12 }, false), Some(msg("", "pager 1234567", "encrypted message", "")));
        assert_eq!(item(Body::Tone { source: 3, number: None }, false), None);
        assert_eq!(item(Body::Instruction { kind: 0, value: 5 }, false), None);
    }

    #[test]
    fn dsc_call_and_its_place() {
        use etere_dsp::dsc::{synth, Call};
        let ev = |s: &[u8]| {
            let c = Call::new(6_312_000.0, s, 0.0, 0.0).unwrap();
            DataEvent { time: 0.0, system: DataSystem::Dsc, check: Check::Valid { corrected: 0 }, text: c.text(), message: DataMessage::Dsc(Box::new(c)) }
        };
        let s = synth::samples();
        // A distress call: the row, and the ship on the map.
        let e = ev(&s[0]);
        let text = "6312 kHz: DISTRESS: grounding, 43°30' N 9°15' W at 13:42 UTC, wants radiotelephony".to_string();
        assert_eq!(from_data(&e), Some(ItemKind::Message { from: "ship 235000111 (United Kingdom)".into(), to: String::new(), text, note: "" }));
        assert_eq!(dsc_place(&e), Some(ItemKind::Position { station: "ship 235000111".into(), lat: 43.5, lon: -9.25, note: "DISTRESS, grounding, 13:42 UTC".into() }));
        // Its acknowledgement by a coast station: still the ship's place.
        assert!(matches!(dsc_place(&ev(&s[1])), Some(ItemKind::Position { station, .. }) if station == "ship 235000111"));
        // A test: only the row.
        let e = ev(&s[3]);
        assert_eq!(from_data(&e), Some(ItemKind::Message { from: "ship 636000333 (Liberia)".into(), to: "ship 235000111 (United Kingdom)".into(), text: "6312 kHz: safety, test".into(), note: "" }));
        assert_eq!(dsc_place(&e), None);
    }

    #[test]
    fn ais_position_static_and_unread() {
        use etere_dsp::ais::{msg::AisMessage, synth};
        let ais = |b: Vec<u8>| DataEvent {
            time: 0.0,
            system: DataSystem::Ais,
            check: Check::Valid { corrected: 0 },
            message: DataMessage::Ais(AisMessage::parse(&b).unwrap()),
            text: String::new(),
        };
        // Invented identifiers.
        let k = from_data(&ais(synth::type1(999_000_001, 44.5, 9.25, 12.3, 51.0, 50, 5))).unwrap();
        assert_eq!(
            k,
            ItemKind::Position {
                station: "ship 999000001".into(),
                lat: 44.5,
                lon: 9.25,
                note: "course 51° · heading 50° · 12.3 knots (23 km/h) · moored".into()
            }
        );
        let k = from_data(&ais(synth::type4(999_000_002, 44.5, 9.25, (2026, 12, 15, 10, 0, 0)))).unwrap();
        let ItemKind::Position { note, .. } = k else { panic!() };
        assert_eq!(note, "2026-12-15 10:00:00 UTC");
        let k = from_data(&ais(synth::type24a(999_000_003, "BARCA"))).unwrap();
        assert_eq!(k, msg("class B ship 999000003", "", "static data, part A · \"BARCA\"", ""));
        let mut w = synth::BitWriter::default();
        w.put(8, 6).put(0, 2).put(999_000_004, 30).put(0, 2).put(0, 32);
        let k = from_data(&ais(w.bytes())).unwrap();
        assert!(matches!(k, ItemKind::Data { ref what, .. } if what == "AIS message of type 8, not read"), "{k:?}");
    }

    #[test]
    fn aprs_message_status_and_ack() {
        let k = from_data(&ev(frame("IQ2XX", b":IZ2YY    :ci sentiamo stasera{12"))).unwrap();
        assert_eq!(k, msg("IQ2XX-9", "IZ2YY", "ci sentiamo stasera", ""));
        assert_eq!(from_data(&ev(frame("IQ2XX", b":IZ2YY    :ack12"))), None);
        let k = from_data(&ev(frame("IQ2XX", b">In servizio"))).unwrap();
        assert_eq!(k, msg("IQ2XX-9", "", "In servizio", "status"));
        // A failed burst carries nothing.
        let mut e = ev(frame("IQ2XX", b">x"));
        e.check = Check::Failed;
        assert_eq!(from_data(&e), None);
    }

    #[test]
    fn aprs_position_with_speed_altitude_and_weather() {
        let k = from_data(&ev(frame("IQ2XX", b"!4528.27N/00911.24E>090/034/A=000328in auto"))).unwrap();
        let ItemKind::Position { station, lat, lon, note } = k else { panic!() };
        assert_eq!(station, "IQ2XX-9");
        assert!((lat - 45.4712).abs() < 1e-3 && (lon - 9.1873).abs() < 1e-3, "{lat} {lon}");
        assert_eq!(note, "63 km/h, 100 m, in auto");
        // Weather station: wind 5 mph, 39 F.
        let k = from_data(&ev(frame("IR2ZZ", b"=4530.00N/00910.00E_180/005g010t039r000"))).unwrap();
        let ItemKind::Position { note, .. } = k else { panic!() };
        assert_eq!(note, "weather: 4 °C, wind 8 km/h");
        // Object: the object's name is the station.
        let (st, _) = aprs_station_note("IQ2XX-9", b";PONTE    *111111z4530.00N/00910.00Er", 'r');
        assert_eq!(st, "PONTE");
    }
}
