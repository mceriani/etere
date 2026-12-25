//! What LoRa packets become for the window: amateur stations (one row each,
//! updated in place), their messages, and the other packets in the order
//! they came. Also the lines of the test runs and the exported file.
//!
//! Of a device only the last octet of its address is kept.

use std::collections::VecDeque;

use etere_dsp::lora::content::{self, octets_text, Content};
use etere_dsp::lora::{Channel, Packet};

use super::items::{self, ItemKind};

/// Rows kept, all kinds together.
pub const ROWS_KEEP: usize = 500;
/// The same message again within this, s, is not a new row (a repeater).
const REPEAT_S: f64 = 60.0;

/// How a packet was received.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Link {
    pub channel: Channel,
    pub sf: u8,
    pub cr: u8,
    pub snr_db: f64,
    pub offset_hz: f64,
}

impl Link {
    pub fn of(p: &Packet) -> Link {
        Link { channel: p.channel, sf: p.sf, cr: p.cr, snr_db: p.snr_db, offset_hz: p.offset_hz }
    }

    /// "433.775 MHz · SF12, 125 kHz, rate 4/5".
    pub fn text(&self) -> String {
        format!("{} MHz · SF{}, {:.0} kHz, rate 4/{}", self.channel_text(), self.sf, self.channel.bw / 1e3, 4 + self.cr)
    }

    /// "433.775"; a dial between the channels keeps its digits.
    pub fn channel_text(&self) -> String {
        let s = format!("{:.4}", self.channel.hz / 1e6);
        s.strip_suffix('0').map_or(s.clone(), |t| t.to_string())
    }
}

/// An amateur station.
#[derive(Clone, Debug, PartialEq)]
pub struct Station {
    pub id: u64,
    pub name: String,
    /// Its last packet.
    pub unix: f64,
    pub link: Link,
    pub position: Option<(f64, f64)>,
    pub note: String,
    /// The station the last packet was heard through.
    pub via: Option<String>,
    pub count: u64,
}

/// A message, or the status text of a station (`to` empty).
#[derive(Clone, Debug, PartialEq)]
pub struct Message {
    pub id: u64,
    pub unix: f64,
    pub from: String,
    pub to: String,
    pub text: String,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum OtherKind {
    Lorawan,
    Text,
    Data,
}

/// A packet that is not an amateur's.
#[derive(Clone, Debug, PartialEq)]
pub struct Other {
    pub id: u64,
    pub unix: f64,
    pub link: Link,
    pub kind: OtherKind,
    /// Last octet of the device's address.
    pub device: Option<u8>,
    /// What it is, and what is said of it in grey ("encrypted").
    pub what: String,
    pub aside: &'static str,
}

impl Other {
    pub fn network(&self) -> &'static str {
        match self.kind {
            OtherKind::Lorawan => "LoRaWAN",
            _ => "Private",
        }
    }

    /// "…3F".
    pub fn device_text(&self) -> String {
        self.device.map_or_else(|| "—".into(), |d| format!("…{d:02X}"))
    }

    pub fn text(&self) -> String {
        if self.aside.is_empty() {
            self.what.clone()
        } else {
            format!("{}, {}", self.what, self.aside)
        }
    }
}

/// Everything shown, oldest first.
#[derive(Clone, Debug, Default)]
pub struct Rows {
    pub stations: Vec<Station>,
    pub messages: VecDeque<Message>,
    pub others: VecDeque<Other>,
    /// Packets received (repeated ones too).
    pub packets: u64,
    next: u64,
}

impl Rows {
    pub fn is_empty(&self) -> bool {
        self.packets == 0
    }

    pub fn len(&self) -> usize {
        self.stations.len() + self.messages.len() + self.others.len()
    }

    /// The rows go; their numbers are never used again.
    pub fn clear(&mut self) {
        *self = Rows { next: self.next, ..Default::default() };
    }

    fn id(&mut self) -> u64 {
        self.next += 1;
        self.next
    }

    /// Takes a packet; who sent it and what it said, for the right-hand tab.
    pub fn add(&mut self, p: &Packet, unix: f64) -> (String, String) {
        self.packets += 1;
        let link = Link::of(p);
        let (kind, device, what, aside) = match content::read(&p.octets, p.sync) {
            Content::Aprs(f) => {
                let said = self.add_aprs(&f, link, unix);
                self.trim();
                return said;
            }
            Content::Lorawan(w) => {
                let t = w.text();
                match t.strip_suffix(", encrypted") {
                    Some(t) => (OtherKind::Lorawan, w.device, t.to_string(), "encrypted"),
                    None => (OtherKind::Lorawan, w.device, t, ""),
                }
            }
            Content::Text(t) => (OtherKind::Text, None, format!("Text: “{t}”"), ""),
            Content::Data(n) => (OtherKind::Data, None, format!("Data, {}", octets_text(n)), "format not known"),
        };
        let o = Other { id: self.id(), unix, link, kind, device, what, aside };
        let who = if o.device.is_some() { o.device_text() } else { "packets".into() };
        let said = (format!("LoRa {} {who}", o.network()), o.text());
        self.others.push_back(o);
        self.trim();
        said
    }

    /// No more than [`ROWS_KEEP`] rows: the oldest of all goes.
    fn trim(&mut self) {
        while self.len() > ROWS_KEEP {
            let old = |v: Option<f64>| v.unwrap_or(f64::INFINITY);
            let s = self.stations.iter().enumerate().min_by(|a, b| a.1.unix.total_cmp(&b.1.unix)).map(|(i, s)| (i, s.unix));
            let (ts, tm, to) = (old(s.map(|s| s.1)), old(self.messages.front().map(|m| m.unix)), old(self.others.front().map(|m| m.unix)));
            if tm <= ts && tm <= to {
                self.messages.pop_front();
            } else if to <= ts {
                self.others.pop_front();
            } else if let Some((i, _)) = s {
                self.stations.remove(i);
            }
        }
    }

    fn add_aprs(&mut self, f: &etere_dsp::ax25::Frame, link: Link, unix: f64) -> (String, String) {
        let item = items::aprs(f);
        let (name, position, note) = match &item {
            Some(ItemKind::Position { station, lat, lon, note }) => (station.clone(), Some((*lat, *lon)), Some(note.clone())),
            Some(ItemKind::Message { text, note: "status", .. }) => (f.source.text(), None, Some(text.clone())),
            _ => (f.source.text(), None, None),
        };
        let i = match self.stations.iter().position(|s| s.name == name) {
            Some(i) => i,
            None => {
                let id = self.id();
                self.stations.push(Station { id, name: name.clone(), unix, link, position: None, note: String::new(), via: None, count: 0 });
                self.stations.len() - 1
            }
        };
        let s = &mut self.stations[i];
        (s.unix, s.link, s.via) = (unix, link, content::heard_through(f));
        s.count += 1;
        // A status does not hide what the station's reports say.
        if let Some(n) = note.filter(|_| position.is_some() || s.position.is_none()) {
            s.note = n;
        }
        s.position = position.or(s.position);
        let mut what = s.note.clone();
        if let Some(ItemKind::Message { from, to, text, .. }) = item {
            what = if to.is_empty() { text.clone() } else { format!("to {to}: {text}") };
            let again = self.messages.iter().any(|m| m.from == from && m.to == to && m.text == text && unix - m.unix < REPEAT_S);
            if !again {
                let id = self.id();
                self.messages.push_back(Message { id, unix, from, to, text });
            }
        }
        if what.is_empty() {
            what = if position.is_some() { "position".into() } else { "packet".into() };
        }
        (format!("LoRa APRS {name}"), what)
    }
}

/// `#lorarow;<kind>;<station or device>;<lat>;<lon>;<via>;<text>`.
pub fn row_lines(rows: &Rows) -> Vec<String> {
    let f = |s: &str| s.replace(';', ",");
    let mut v = Vec::new();
    for s in &rows.stations {
        let (lat, lon) = s.position.map_or_else(Default::default, |(a, o)| (format!("{a:.4}"), format!("{o:.4}")));
        v.push(format!("#lorarow;aprs;{};{lat};{lon};{};{}", f(&s.name), f(s.via.as_deref().unwrap_or("")), f(&s.note)));
    }
    for m in &rows.messages {
        let (kind, text) = if m.to.is_empty() { ("status", m.text.clone()) } else { ("message", format!("to {}: {}", m.to, m.text)) };
        v.push(format!("#lorarow;{kind};{};;;;{}", f(&m.from), f(&text)));
    }
    for o in &rows.others {
        let kind = match o.kind {
            OtherKind::Lorawan => "lorawan",
            OtherKind::Text => "text",
            OtherKind::Data => "data",
        };
        v.push(format!("#lorarow;{kind};{};;;;{}", o.device_text(), f(&o.text())));
    }
    v
}

/// `#lora;<start, s>;<channel, MHz>;<SF>;<kHz>;<rate>;<sync word>;<S/N>;<offset, Hz>;<octets>[;<hex>]`.
pub fn packet_line(p: &Packet, time_s: f64, full: bool) -> String {
    let mut s = format!("#lora;{time_s:.3};{:.4};{};{:.0};{};{:02x};{:.1};{:.0};{}", p.channel.hz / 1e6, p.sf, p.channel.bw / 1e3, p.cr, p.sync, p.snr_db, p.offset_hz, p.octets.len());
    if full {
        s.push(';');
        s.extend(p.octets.iter().map(|o| format!("{o:02x}")));
    }
    s
}

/// "Export": one line per row, newest first within its kind (`;`, decimal
/// comma, UTF-8 with BOM).
pub fn csv(rows: &Rows, rx: Option<(f64, f64)>) -> String {
    use super::hfdigi::{csv_field, utc_clock};
    use super::sonde::num_csv;
    let mut out = String::from("\u{feff}time_utc;kind;station_or_device;to;content;latitude;longitude;distance_km;heard_through;channel_MHz;SF;bandwidth_kHz;SNR_dB;offset_Hz;times_heard\r\n");
    let clock = |u: f64| utc_clock(u.floor() as i64);
    let link = |l: &Link| format!("{};{};{:.0};{};{:.0}", num_csv(l.channel.hz / 1e6, 4), l.sf, l.channel.bw / 1e3, num_csv(l.snr_db, 1), l.offset_hz);
    let mut stations: Vec<&Station> = rows.stations.iter().collect();
    stations.sort_by(|a, b| b.unix.total_cmp(&a.unix));
    for s in stations {
        let deg = |v: Option<f64>| v.map_or_else(String::new, |v| num_csv(v, 5));
        let km = rx.zip(s.position).map(|(a, b)| crate::ui::geo::distance_km(a.0, a.1, b.0, b.1));
        out.push_str(&format!(
            "{};APRS station;{};;{};{};{};{};{};{};{}\r\n",
            clock(s.unix),
            csv_field(&s.name),
            csv_field(&s.note),
            deg(s.position.map(|p| p.0)),
            deg(s.position.map(|p| p.1)),
            km.map_or_else(String::new, |k| num_csv(k, 1)),
            csv_field(s.via.as_deref().unwrap_or("")),
            link(&s.link),
            s.count
        ));
    }
    for m in rows.messages.iter().rev() {
        let kind = if m.to.is_empty() { "APRS status" } else { "APRS message" };
        out.push_str(&format!("{};{kind};{};{};{};;;;;;;;;;\r\n", clock(m.unix), csv_field(&m.from), csv_field(&m.to), csv_field(&m.text)));
    }
    for o in rows.others.iter().rev() {
        let device = o.device.map_or_else(String::new, |_| o.device_text());
        out.push_str(&format!("{};{};{device};;{};;;;;{};1\r\n", clock(o.unix), o.network(), csv_field(&o.text()), link(&o.link)));
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn packet(octets: &[u8], sync: u8) -> Packet {
        Packet { channel: super::super::lora::KNOWN[0], time_s: 1.0, end_s: 3.0, sf: 12, cr: 1, sync, snr_db: -14.2, offset_hz: 1800.0, octets: octets.to_vec() }
    }

    fn aprs(t: &str) -> Packet {
        packet(&[b"<\xff\x01", t.as_bytes()].concat(), 0x12)
    }

    #[test]
    fn stations_messages_and_packets() {
        let mut r = Rows::default();
        r.add(&aprs("IZ2YY-7>APLRT1,WIDE1-1:!4518.00N/00857.00E>088/036 Bat=4.10V"), 100.0);
        let said = r.add(&aprs("IZ2YY-7>APLRT1,IR2ZZ-13*::IW2QQ-9  :ci sentiamo stasera{01"), 110.0);
        assert_eq!(said, ("LoRa APRS IZ2YY-7".into(), "to IW2QQ-9: ci sentiamo stasera".into()));
        r.add(&aprs("IZ2YY-7>APLRT1,IR2ZZ-13*::IW2QQ-9  :ci sentiamo stasera{01"), 115.0);
        assert_eq!(r.stations[0].via.as_deref(), Some("IR2ZZ-13"));
        r.add(&aprs("IZ2YY-7>APLRT1::IW2QQ-9  :ack01"), 118.0);
        r.add(&aprs("IR2ZZ-13>APLRG1:>testing"), 120.0);
        assert_eq!((r.stations.len(), r.messages.len(), r.others.len(), r.packets), (2, 2, 0, 5));
        // The message does not take the place of the report; the last packet
        // was heard directly.
        let s = &r.stations[0];
        assert_eq!((s.count, s.unix, s.note.as_str(), s.via.as_deref()), (4, 118.0, "67 km/h, Bat=4.10V", None));
        assert_eq!(r.stations[1].note, "testing");
        let mut wan = vec![0x40, 0x3F, 0x1B, 0x01, 0x26, 0x80, 1, 0, 1];
        wan.extend([7; 24 + 4]);
        r.add(&packet(&wan, 0x34), 130.0);
        r.add(&packet(b"TEMP 21.4", 0x12), 131.0);
        r.add(&packet(&[200; 32], 0x12), 132.0);
        let o: Vec<_> = r.others.iter().map(|o| (o.network(), o.device_text(), o.text())).collect();
        assert_eq!(o[0], ("LoRaWAN", "…3F".into(), "Data, 24 octets, encrypted".into()));
        assert_eq!(o[1], ("Private", "—".into(), "Text: “TEMP 21.4”".into()));
        assert_eq!(o[2], ("Private", "—".into(), "Data, 32 octets, format not known".into()));
        let l = row_lines(&r);
        assert_eq!(l[0], "#lorarow;aprs;IZ2YY-7;45.3000;8.9500;;67 km/h, Bat=4.10V");
        assert_eq!(l[2], "#lorarow;message;IZ2YY-7;;;;to IW2QQ-9: ci sentiamo stasera");
        assert_eq!(l[4], "#lorarow;lorawan;…3F;;;;Data, 24 octets, encrypted");
        let c = csv(&r, Some((45.0, 9.0)));
        let heads = c.lines().next().unwrap().matches(';').count();
        assert!(c.lines().all(|l| l.matches(';').count() == heads), "{c}");
        assert!(c.contains(";LoRaWAN;…3F;;Data, 24 octets, encrypted;;;;;433,7750;12;125;-14,2;1800;1"), "{c}");
    }

    #[test]
    fn packet_lines() {
        let p = packet(&[1, 255], 0x2B);
        assert_eq!(packet_line(&p, 2.0, true), "#lora;2.000;433.7750;12;125;1;2b;-14.2;1800;2;01ff");
        assert!(packet_line(&p, 2.0, false).ends_with(";1800;2"));
        assert_eq!(Link::of(&p).text(), "433.775 MHz · SF12, 125 kHz, rate 4/5");
    }

    #[test]
    fn at_most_500_rows() {
        let mut r = Rows::default();
        r.add(&aprs("IZ2YY-7>APLRT1:!4518.00N/00857.00E>"), 0.0);
        for i in 0..700 {
            r.add(&packet(&[200; 32], 0x12), 1.0 + i as f64);
        }
        assert_eq!((r.len(), r.stations.len(), r.packets), (ROWS_KEEP, 0, 701));
        let last = r.others.back().unwrap().id;
        r.clear();
        assert!(r.is_empty() && r.id() > last);
    }
}
