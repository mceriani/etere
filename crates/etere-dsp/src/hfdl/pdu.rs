//! What the octets of a burst say (ICAO AMCP/5, 1998, appendix C,
//! attachments 1 and 2). Octets here are numbered from 0.

use super::codec::fcs_ok;
use crate::acars::AcarsMessage;

/// Octets of a squitter, frame check included.
pub const SPDU_LEN: usize = 66;

/// How much of a decoded burst holds.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Check {
    /// The squitter, or the header of the frame, is right.
    pub header: bool,
    /// Every link unit too.
    pub complete: bool,
    /// Octets of the whole frame, checks included (no flush field).
    pub len: usize,
    /// 0: nothing; otherwise more is better.
    pub score: usize,
}

/// One aircraft's part of a header: id and sizes of its units.
struct Part {
    aircraft: u8,
    /// Data rate field: usable uplink rate (from an aircraft), downlink
    /// rate (from the ground).
    rate: u8,
    sizes: std::ops::Range<usize>,
}

/// Splits a frame's header; octets of the header without its check.
fn header(o: &[u8]) -> Option<(Vec<Part>, usize)> {
    let mut parts = Vec::new();
    let end = if *o.first()? & 1 == 1 {
        let n = (o[0] >> 2 & 15) as usize;
        parts.push(Part { aircraft: *o.get(2)?, rate: *o.get(4)? & 7, sizes: 6..6 + n });
        6 + n
    } else {
        let mut p = 2;
        for _ in 0..(o[0] >> 4 & 7) + 1 {
            let n = (*o.get(p + 1)? >> 4) as usize;
            parts.push(Part { aircraft: o[p], rate: o[p + 1] >> 1 & 7, sizes: p + 2..p + 2 + n });
            p += 2 + n;
        }
        p
    };
    (o.len() >= end + 2 && fcs_ok(&o[..end + 2])).then_some((parts, end))
}

/// Checks the octets of a burst (longer than the frame: fill bits follow).
pub fn check(o: &[u8]) -> Check {
    if o.len() >= SPDU_LEN && o[0] & 1 == 0 && fcs_ok(&o[..SPDU_LEN]) {
        return Check { header: true, complete: true, len: SPDU_LEN, score: 1000 };
    }
    let Some((parts, end)) = header(o) else { return Check::default() };
    let mut at = end + 2;
    let (mut good, mut all) = (0, 0);
    for s in parts.into_iter().flat_map(|p| p.sizes) {
        let n = o[s] as usize + 1;
        if at + n > o.len() {
            // More than a burst holds: a header right by chance.
            return Check::default();
        }
        all += 1;
        good += fcs_ok(&o[at..at + n]) as usize;
        at += n;
    }
    Check { header: true, complete: good == all, len: at, score: 1 + good }
}

/// Ground station's broadcast at the start of every 32 s frame.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Squitter {
    pub station: u8,
    pub utc_sync: bool,
    /// 0: no change; 1 channel going down, 2 frequency about to change,
    /// 3 station going down.
    pub change: u8,
    /// Reliable link service; ISO 8208 packets.
    pub rls: bool,
    pub iso8208: bool,
    pub version: u8,
    /// Frame of the day (32 s each) and its offset in slots.
    pub frame: u16,
    pub offset: u8,
    /// Slots (of the 12 assigned here) free for any aircraft.
    pub free_slots: u8,
    /// Lowest priority accepted.
    pub priority: u8,
    pub table: u16,
    /// Frequencies on the air (bit 0: the highest of the station's list).
    pub freqs: u32,
    /// Two other stations: number, synchronised, frequencies.
    pub others: [(u8, bool, u32); 2],
}

impl Squitter {
    fn parse(o: &[u8]) -> Squitter {
        let mut v = 0u128;
        for (i, &b) in o[53..64].iter().enumerate() {
            v |= (b as u128) << (8 * i);
        }
        let f = |at: u32, n: u32| (v >> at) as u32 & ((1 << n) - 1);
        let gs = |at: u32| (f(at, 7) as u8, f(at + 7, 1) == 1, f(at + 8, 20));
        Squitter {
            station: o[1] & 127,
            utc_sync: o[1] >> 7 == 1,
            change: o[0] >> 6,
            rls: o[0] >> 1 & 1 == 1,
            iso8208: o[0] >> 5 & 1 == 1,
            version: o[0] >> 2 & 3,
            frame: o[2] as u16 | (o[3] as u16 & 15) << 8,
            offset: o[3] >> 4,
            free_slots: o[40..52].iter().filter(|&&c| c == 0xFE).count() as u8,
            priority: o[52] & 15,
            table: f(0, 12) as u16,
            freqs: f(12, 20),
            others: [gs(32), gs(60)],
        }
    }
}

/// Where and when an aircraft said it was.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Fix {
    /// Degrees, north and east positive.
    pub lat: f64,
    pub lon: f64,
    /// UTC, seconds of the day (steps of 2 s).
    pub utc_s: u32,
}

/// Position of 5 octets and time of 2.
fn fix(b: &[u8]) -> Fix {
    let (lat, lon) = position(b);
    Fix { lat, lon, utc_s: u16::from_le_bytes([b[5], b[6]]) as u32 * 2 }
}

fn position(b: &[u8]) -> (f64, f64) {
    let v = b[..5].iter().rev().fold(0u64, |a, &o| a << 8 | o as u64);
    let deg = |x: u64| {
        let x = (x & 0xF_FFFF) as i64;
        (if x >> 19 == 1 { x - (1 << 20) } else { x }) as f64 * 180.0 / 0x7_FFFF as f64
    };
    (deg(v), deg(v >> 20))
}

impl Fix {
    /// A place on the Earth and a time of the day; an aircraft that does
    /// not know where it is sends something else.
    pub fn valid(&self) -> bool {
        self.lat.abs() <= 90.0 && self.lon.abs() <= 180.0 && (self.lat != 0.0 || self.lon != 0.0)
    }
}

/// Performance data (figure 9).
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Performance {
    pub flight: String,
    pub fix: Fix,
    pub version: u8,
    pub leg: u8,
    pub station: u8,
    /// 1: the highest frequency of the station's list.
    pub freq_id: u8,
    /// Frequency searches and seconds with data disabled, previous leg and
    /// this one.
    pub searches: [u16; 2],
    pub disabled_s: [u16; 2],
    /// At 1800, 1200, 600, 300 bit/s: received, with errors.
    pub received: [u8; 4],
    pub errors: [u8; 4],
    pub squitters: u16,
    pub squitters_lost: u8,
    /// Likewise: sent, delivered at the first try.
    pub sent: [u8; 4],
    pub delivered: [u8; 4],
    pub change: u8,
}

/// Frequency data (figures 10 and 11): what the aircraft hears.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Frequencies {
    pub flight: String,
    pub fix: Fix,
    /// Station, frequencies heard, frequencies tried (bit 0: the highest).
    pub stations: Vec<(u8, u32, u32)>,
}

/// A station in a system table part (figure 5).
#[derive(Clone, Debug, Default, PartialEq)]
pub struct TableStation {
    pub station: u8,
    pub utc_sync: bool,
    pub lat: f64,
    pub lon: f64,
    pub version: u8,
    /// Frequency (Hz) and slot of its squitter, from the highest down.
    pub freqs: Vec<(u32, u8)>,
}

/// Network unit carried by a link unit.
#[derive(Clone, Debug, PartialEq)]
pub enum Net {
    SystemTable { part: u8, parts: u8, version: u16, stations: Vec<TableStation> },
    /// One bit per part wanted.
    TableRequest(u16),
    Performance(Performance),
    Frequencies(Frequencies),
    Echo(Vec<u8>),
    Acars(AcarsMessage),
    /// Enveloped data that is not an ACARS block.
    Enveloped(Vec<u8>),
    /// ISO 8208 packet: its name and octets.
    Packet(&'static str, Vec<u8>),
    /// Reserved types and units cut short.
    Other(Vec<u8>),
}

/// Six characters of flight number, padding off.
fn flight(b: &[u8]) -> String {
    let s: String = b.iter().map(|&c| (c & 127) as char).filter(|c| c.is_ascii_graphic()).collect();
    if s.chars().all(|c| c.is_ascii_alphanumeric()) && s.chars().any(|c| c != '0') {
        s
    } else {
        String::new()
    }
}

/// An ACARS block as VDL2 carries it, when it is one and can be read.
fn acars(b: &[u8]) -> Option<AcarsMessage> {
    let r = b.strip_prefix(&[1])?;
    let end = r.iter().position(|&c| matches!(c & 0x7F, 0x03 | 0x17))?;
    // The block check, when it is there, decides.
    if let [lo, hi, ..] = r[end + 1..] {
        if crate::acars::bcs(&r[..=end]) != u16::from_le_bytes([lo, hi]) {
            return None;
        }
    }
    // A text that is not text is shown as data.
    let odd = r[..end].iter().skip(13).filter(|&&c| !matches!(c & 0x7F, 0x20..=0x7E | 0x09 | 0x0A | 0x0D)).count();
    if odd * 10 > end {
        return None;
    }
    AcarsMessage::parse_avlc(r).filter(|m| m.registration.chars().all(|c| c.is_ascii_alphanumeric() || matches!(c, '.' | '-' | ' ')))
}

impl Net {
    pub fn parse(b: &[u8]) -> Net {
        let other = || Net::Other(b.to_vec());
        if b.len() < 2 {
            return other();
        }
        if b[0] != 0xFF {
            return packet_name(b[0]).map_or_else(other, |n| Net::Packet(n, b.to_vec()));
        }
        let d = &b[2..];
        match b[1] {
            0xD0 => system_table(d).unwrap_or_else(other),
            0xD1 if d.len() >= 45 => {
                let four = |i: usize| [d[i], d[i + 1], d[i + 2], d[i + 3]];
                let two = |i: usize| u16::from_le_bytes([d[i], d[i + 1]]);
                Net::Performance(Performance {
                    flight: flight(&d[..6]),
                    fix: fix(&d[6..13]),
                    version: d[13],
                    leg: d[14],
                    station: d[15] & 127,
                    freq_id: d[16],
                    searches: [two(17), two(19)],
                    disabled_s: [two(21), two(23)],
                    received: four(25),
                    errors: four(29),
                    squitters: two(33),
                    squitters_lost: d[35],
                    sent: four(36),
                    delivered: four(40),
                    change: d[44] & 15,
                })
            }
            0xD2 if d.len() >= 2 => Net::TableRequest(u16::from_le_bytes([d[0], d[1]])),
            0xD5 if d.len() >= 13 => {
                let stations = d[13..]
                    .as_chunks::<6>()
                    .0
                    .iter()
                    .take(6)
                    .filter(|s| s[0] & 127 != 0)
                    .map(|s| {
                        let v = s[1..].iter().rev().fold(0u64, |a, &o| a << 8 | o as u64);
                        (s[0] & 127, (v & 0xF_FFFF) as u32, (v >> 20 & 0xF_FFFF) as u32)
                    })
                    .collect();
                Net::Frequencies(Frequencies { flight: flight(&d[..6]), fix: fix(&d[6..13]), stations })
            }
            0xDE => Net::Echo(d.to_vec()),
            0xFF => acars(d).map_or_else(|| Net::Enveloped(d.to_vec()), Net::Acars),
            _ => other(),
        }
    }
}

/// Figure 5 from the octet after the type: part and number of parts,
/// version, then the stations, as many as there are.
fn system_table(d: &[u8]) -> Option<Net> {
    let (&n, d) = d.split_first()?;
    let (v, mut d) = d.split_at_checked(2)?;
    let version = v[0] as u16 >> 4 | (v[1] as u16) << 4;
    let mut stations = Vec::new();
    while d.len() >= 7 {
        let (lat, lon) = position(&d[1..6]);
        let count = (d[6] >> 3) as usize;
        let (head, rest) = d.split_at(7);
        let (f, rest) = rest.split_at_checked(4 * count)?;
        let mut freqs = Vec::with_capacity(count);
        for f in f.as_chunks::<4>().0 {
            // Six decimal digits, the hundreds of Hz first.
            let mut hz = 0u32;
            for i in (0..6).rev() {
                let digit = f[i / 2] >> (4 * (i % 2)) & 15;
                if digit > 9 {
                    return None;
                }
                hz = hz * 10 + digit as u32;
            }
            freqs.push((hz * 100, f[3] & 15));
        }
        stations.push(TableStation { station: head[0] & 127, utc_sync: head[0] >> 7 == 1, lat, lon, version: head[6] & 7, freqs });
        d = rest;
    }
    Some(Net::SystemTable { part: (n & 15) + 1, parts: (n >> 4) + 1, version, stations })
}

/// Names of the ISO 8208 packets (technical manual, table 4-15): the type
/// is in bits 1-6 of the first octet.
fn packet_name(o: u8) -> Option<&'static str> {
    Some(match o & 63 {
        0..=7 | 32..=39 => "connection request",
        8..=11 => "connection confirm",
        16 | 18 => "connection released",
        24 => "connection release complete",
        49 => "data",
        51 => "interrupt",
        52 => "reset",
        58 => "flow control",
        _ => return None,
    })
}

/// Segment of a numbered unit.
#[derive(Clone, Debug, PartialEq)]
pub struct Segment {
    /// Link sequence number, reference number of the message, place of the
    /// segment, more follow, priority.
    pub seq: u8,
    pub rn: u8,
    pub place: u8,
    pub more: bool,
    pub priority: u8,
    pub data: Vec<u8>,
}

/// Link unit.
#[derive(Clone, Debug, PartialEq)]
pub enum Link {
    /// `dls`: without the reliable link service; `resume`: of an earlier
    /// session.
    LogOn { address: u32, dls: bool, resume: bool, net: Option<Net> },
    Confirm { address: u32, aircraft: u8, window: u8, resume: bool },
    Denied { address: u32, reason: u8 },
    LogOff { address: u32, reason: u8 },
    Data { acknowledged: bool, net: Option<Net> },
    Segment(Segment),
    Other(Vec<u8>),
}

impl Link {
    /// `b`: the unit without its check.
    fn parse(b: &[u8]) -> Link {
        let address = || b.get(1..4).map(|a| a.iter().fold(0u32, |v, &o| v << 8 | o.reverse_bits() as u32));
        let net = |from: usize| b.get(from..).filter(|n| !n.is_empty()).map(Net::parse);
        let unit = match b[0] {
            t if t & 1 == 0 => b.get(1).map(|&h| Link::Segment(Segment { seq: t >> 3, rn: t >> 1 & 3, place: h >> 5, more: h >> 4 & 1 == 1, priority: h & 15, data: b[2..].to_vec() })),
            t @ (0x0D | 0x1D) => Some(Link::Data { acknowledged: t == 0x1D, net: net(1) }),
            t @ (0x8F | 0xBF | 0x4F) => address().map(|address| Link::LogOn { address, dls: t == 0xBF, resume: t == 0x4F, net: net(4) }),
            t @ (0x9F | 0x5F) => address().zip(b.get(4)).map(|(address, &aircraft)| Link::Confirm { address, aircraft, window: b.get(5).map_or(0, |k| k & 15), resume: t == 0x5F }),
            0x2F => address().zip(b.get(4)).map(|(address, &reason)| Link::Denied { address, reason }),
            0x3F => address().zip(b.get(4)).map(|(address, &reason)| Link::LogOff { address, reason }),
            _ => None,
        };
        unit.unwrap_or_else(|| Link::Other(b.to_vec()))
    }
}

/// Why a station denied a log-on.
pub fn denied_reason(r: u8) -> &'static str {
    match r {
        1 => "aircraft number not available",
        2 => "the station has no reliable link service",
        _ => "reason not given",
    }
}

/// Why an aircraft logs off.
pub fn log_off_reason(r: u8) -> &'static str {
    match r {
        1 => "not within the slot boundaries",
        2 => "aircraft transmission in a ground slot",
        3 => "link protocol error",
        4 => "aircraft number not valid",
        5 => "the station has no reliable link service",
        6 => "other reason",
        _ => "reason not given",
    }
}

/// Why the aircraft last changed frequency.
pub fn change_reason(r: u8) -> &'static str {
    match r {
        0 => "first search of the flight",
        1 => "too many messages not acknowledged",
        2 => "station no longer heard",
        3 => "data on HF disabled",
        4 => "station changing frequency",
        5 => "station or channel going down",
        6 => "poor reception",
        7 => "no change since the last report",
        _ => "reason not given",
    }
}

/// The units for one aircraft (from the ground), or from it.
#[derive(Clone, Debug, PartialEq)]
pub struct Group {
    /// 0: every aircraft; 255: not logged on.
    pub aircraft: u8,
    /// Highest rate usable in the other direction, bit/s (0: not given).
    pub rate: u16,
    pub links: Vec<Link>,
    /// Units whose check failed.
    pub damaged: usize,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Frame {
    /// From an aircraft.
    pub down: bool,
    pub station: u8,
    pub utc_sync: bool,
    pub groups: Vec<Group>,
}

#[derive(Clone, Debug, PartialEq)]
pub enum Pdu {
    Squitter(Squitter),
    Frame(Frame),
}

impl Pdu {
    /// The content of a burst whose [`check`] was right.
    pub fn parse(o: &[u8]) -> Option<Pdu> {
        let c = check(o);
        if !c.header {
            return None;
        }
        if c.score == 1000 {
            return Some(Pdu::Squitter(Squitter::parse(o)));
        }
        let (parts, end) = header(o)?;
        let mut at = end + 2;
        let groups = parts
            .into_iter()
            .map(|p| {
                let mut g = Group { aircraft: p.aircraft, rate: [0, 300, 600, 1200, 1800, 0, 0, 0][p.rate as usize], links: Vec::new(), damaged: 0 };
                for s in p.sizes {
                    let n = o[s] as usize + 1;
                    let u = &o[at..at + n];
                    at += n;
                    if fcs_ok(u) {
                        g.links.push(Link::parse(&u[..n - 2]));
                    } else {
                        g.damaged += 1;
                    }
                }
                g
            })
            .collect();
        Some(Pdu::Frame(Frame { down: o[0] & 1 == 1, station: o[1] & 127, utc_sync: o[1] >> 7 == 1, groups }))
    }
}
