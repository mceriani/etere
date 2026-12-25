//! The Fast Information Channel's contents (EN 300 401 clauses 5.2, 6, 8):
//! FIB check, FIGs 0/0, 0/1, 0/2, 0/3, 0/17, 1/0, 1/1, 1/5, and the
//! multiplex they describe.

use super::coding::crc16_ok;
use super::text::decode_label;
use std::collections::BTreeMap;

/// Entries not refreshed by their FIG for this long (s of stream) leave the
/// multiplex (a reconfiguration).
pub const STALE_S: f64 = 6.0;

/// Sub-channel size, protection level and bit rate of the short form
/// (table 8), by table index: (CUs, level, kbit/s).
pub const UEP_TABLE: [(u16, u8, u16); 64] = [
    (16, 5, 32), (21, 4, 32), (24, 3, 32), (29, 2, 32), (35, 1, 32),
    (24, 5, 48), (29, 4, 48), (35, 3, 48), (42, 2, 48), (52, 1, 48),
    (29, 5, 56), (35, 4, 56), (42, 3, 56), (52, 2, 56),
    (32, 5, 64), (42, 4, 64), (48, 3, 64), (58, 2, 64), (70, 1, 64),
    (40, 5, 80), (52, 4, 80), (58, 3, 80), (70, 2, 80), (84, 1, 80),
    (48, 5, 96), (58, 4, 96), (70, 3, 96), (84, 2, 96), (104, 1, 96),
    (58, 5, 112), (70, 4, 112), (84, 3, 112), (104, 2, 112),
    (64, 5, 128), (84, 4, 128), (96, 3, 128), (116, 2, 128), (140, 1, 128),
    (80, 5, 160), (104, 4, 160), (116, 3, 160), (140, 2, 160), (168, 1, 160),
    (96, 5, 192), (116, 4, 192), (140, 3, 192), (168, 2, 192), (208, 1, 192),
    (116, 5, 224), (140, 4, 224), (168, 3, 224), (208, 2, 224), (232, 1, 224),
    (128, 5, 256), (168, 4, 256), (192, 3, 256), (232, 2, 256), (280, 1, 256),
    (160, 5, 320), (208, 4, 320), (280, 2, 320),
    (192, 5, 384), (280, 3, 384), (416, 1, 384),
];

/// Protection of a sub-channel.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Protection {
    /// Unequal (short form): table index and level.
    Uep { index: u8, level: u8 },
    /// Equal, set A (`b` false) or B, level 1..4.
    Eep { b: bool, level: u8 },
}

impl Protection {
    /// "EEP 3A", "UEP 3".
    pub fn label(&self) -> String {
        match *self {
            Protection::Uep { level, .. } => format!("UEP {level}"),
            Protection::Eep { b, level } => format!("EEP {level}{}", if b { 'B' } else { 'A' }),
        }
    }

    /// "3A" as in the panel's detail ("UEP 3" for unequal protection).
    pub fn short(&self) -> String {
        match *self {
            Protection::Uep { level, .. } => format!("UEP {level}"),
            Protection::Eep { b, level } => format!("{level}{}", if b { 'B' } else { 'A' }),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SubChannel {
    pub id: u8,
    pub start: u16,
    pub size: u16,
    pub prot: Protection,
    /// Bit rate, kbit/s (None: a size the formula does not give).
    pub kbps: Option<u16>,
}

impl SubChannel {
    /// The protection profile of an equally protected sub-channel.
    pub fn profile(&self) -> Option<super::coding::Profile> {
        let kbps = self.kbps? as usize;
        match self.prot {
            Protection::Eep { b: false, level } => super::coding::Profile::eep_a(level, kbps / 8),
            Protection::Eep { b: true, level } => super::coding::Profile::eep_b(level, kbps / 32),
            Protection::Uep { .. } => None,
        }
    }
}

/// Bit rate of an equally protected sub-channel from its size (table 9 and
/// the profiles of tables 18 and 20).
pub fn eep_kbps(b: bool, level: u8, size: u16) -> Option<u16> {
    let per = match (b, level) {
        (false, 1) => 12,
        (false, 2) => 8,
        (false, 3) => 6,
        (false, 4) => 4,
        (true, 1) => 27,
        (true, 2) => 21,
        (true, 3) => 18,
        (true, 4) => 15,
        _ => return None,
    };
    if size == 0 || !size.is_multiple_of(per) {
        return None;
    }
    Some(size / per * if b { 32 } else { 8 })
}

/// The primary component of a service.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Component {
    /// Stream audio: ASCTy (63 = DAB+, 0 = DAB) and sub-channel.
    Audio { ascty: u8, subch: u8 },
    /// Stream data: DSCTy and sub-channel.
    Data { dscty: u8, subch: u8 },
    /// Packet data: service component id (sub-channel from FIG 0/3).
    Packet { scid: u16 },
}

#[derive(Clone, Debug, PartialEq)]
pub struct Service {
    pub sid: u32,
    /// 32-bit identifier (data service).
    pub long: bool,
    pub primary: Option<Component>,
    pub label: Option<String>,
    pub pty: Option<u8>,
    /// Stream time FIG 0/2 last described it.
    seen: f64,
}

/// What kind of row a service makes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    DabPlus,
    Dab,
    Data,
}

impl Kind {
    pub fn word(self) -> &'static str {
        match self {
            Kind::DabPlus => "dab+",
            Kind::Dab => "dab",
            Kind::Data => "data",
        }
    }
}

/// One row of the station list: a service with its primary component.
#[derive(Clone, Debug, PartialEq)]
pub struct Row {
    pub sid: u32,
    pub long: bool,
    pub label: Option<String>,
    pub kind: Kind,
    pub pty: Option<u8>,
    pub subch: Option<SubChannel>,
    /// Sub-channel id (known before FIG 0/1 for stream components).
    pub subch_id: Option<u8>,
}

impl Row {
    /// "E001" / "E0000006".
    pub fn sid_hex(&self) -> String {
        if self.long {
            format!("{:08X}", self.sid)
        } else {
            format!("{:04X}", self.sid)
        }
    }
}

/// The multiplex as the FIC describes it.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Ensemble {
    pub eid: Option<u16>,
    pub label: Option<String>,
    pub cif_count: Option<u16>,
    pub subchannels: BTreeMap<u8, (SubChannel, f64)>,
    pub services: BTreeMap<u32, Service>,
    /// Packet components: SCId -> (sub-channel, stream time).
    pub packet: BTreeMap<u16, (u8, f64)>,
    /// Labels and programme types that arrived before FIG 0/2 (sid -> ...).
    pending_labels: BTreeMap<u32, String>,
    pending_pty: BTreeMap<u32, u8>,
}

/// Programme type in words (EN 300 401 / TS 101 756 table 12); "—" for 0,
/// 30, 31 and none.
pub fn pty_name(p: Option<u8>) -> &'static str {
    const N: [&str; 30] = [
        "—",
        "News",
        "Current Affairs",
        "Information",
        "Sport",
        "Education",
        "Drama",
        "Arts",
        "Science",
        "Talk",
        "Pop Music",
        "Rock Music",
        "Easy Listening",
        "Light Classical",
        "Classical Music",
        "Other Music",
        "Weather",
        "Finance",
        "Children's",
        "Factual",
        "Religion",
        "Phone In",
        "Travel",
        "Leisure",
        "Jazz and Blues",
        "Country Music",
        "National Music",
        "Oldies Music",
        "Folk Music",
        "Documentary",
    ];
    p.and_then(|v| N.get(v as usize).copied()).unwrap_or("—")
}

impl Ensemble {
    /// Parses one FIB (32 bytes); returns whether its CRC was right.
    pub fn fib(&mut self, fib: &[u8], now: f64) -> bool {
        if fib.len() != 32 || !crc16_ok(fib) {
            return false;
        }
        let data = &fib[..30];
        let mut p = 0;
        while p < data.len() {
            let h = data[p];
            if h == 0xFF {
                break;
            }
            let ty = h >> 5;
            let len = (h & 0x1F) as usize;
            p += 1;
            if len == 0 || p + len > data.len() {
                break;
            }
            let body = &data[p..p + len];
            match ty {
                0 => self.fig0(body, now),
                1 => self.fig1(body),
                _ => {}
            }
            p += len;
        }
        true
    }

    fn fig0(&mut self, d: &[u8], now: f64) {
        let cn = d[0] >> 7 & 1;
        let pd = d[0] >> 5 & 1;
        let ext = d[0] & 0x1F;
        let f = &d[1..];
        match ext {
            0 => {
                if f.len() >= 4 {
                    self.eid = Some(u16::from_be_bytes([f[0], f[1]]));
                    let hi = (f[2] & 0x1F) as u16;
                    self.cif_count = Some(hi * 250 + f[3] as u16);
                }
            }
            1 if cn == 0 => self.fig0_1(f, now),
            2 if cn == 0 => self.fig0_2(f, pd == 1, now),
            3 if cn == 0 => self.fig0_3(f, now),
            17 => self.fig0_17(f),
            _ => {}
        }
    }

    fn fig0_1(&mut self, f: &[u8], now: f64) {
        let mut p = 0;
        while p + 3 <= f.len() {
            let id = f[p] >> 2;
            let start = ((f[p] as u16 & 3) << 8) | f[p + 1] as u16;
            let long = f[p + 2] & 0x80 != 0;
            let sc = if !long {
                if f[p + 2] & 0x40 != 0 {
                    p += 3;
                    continue;
                }
                let index = f[p + 2] & 0x3F;
                let (size, level, kbps) = UEP_TABLE[index as usize];
                p += 3;
                SubChannel { id, start, size, prot: Protection::Uep { index, level }, kbps: Some(kbps) }
            } else {
                if p + 4 > f.len() {
                    break;
                }
                let option = (f[p + 2] >> 4) & 7;
                let level = ((f[p + 2] >> 2) & 3) + 1;
                let size = ((f[p + 2] as u16 & 3) << 8) | f[p + 3] as u16;
                p += 4;
                if option > 1 {
                    continue;
                }
                let b = option == 1;
                SubChannel { id, start, size, prot: Protection::Eep { b, level }, kbps: eep_kbps(b, level, size) }
            };
            self.subchannels.insert(id, (sc, now));
        }
    }

    fn fig0_2(&mut self, f: &[u8], long: bool, now: f64) {
        let mut p = 0;
        let idlen = if long { 4 } else { 2 };
        while p + idlen < f.len() {
            let sid = f[p..p + idlen].iter().fold(0u32, |a, &b| (a << 8) | b as u32);
            p += idlen;
            let n = (f[p] & 0x0F) as usize;
            p += 1;
            if p + 2 * n > f.len() {
                break;
            }
            let mut primary = None;
            for c in 0..n {
                let w = u16::from_be_bytes([f[p + 2 * c], f[p + 2 * c + 1]]);
                if w & 2 == 0 {
                    continue;
                }
                let tmid = w >> 14;
                primary = match tmid {
                    0 => Some(Component::Audio { ascty: ((w >> 8) & 0x3F) as u8, subch: ((w >> 2) & 0x3F) as u8 }),
                    1 => Some(Component::Data { dscty: ((w >> 8) & 0x3F) as u8, subch: ((w >> 2) & 0x3F) as u8 }),
                    3 => Some(Component::Packet { scid: (w >> 2) & 0x0FFF }),
                    _ => None,
                };
            }
            p += 2 * n;
            let e = self.services.entry(sid).or_insert_with(|| Service { sid, long, primary: None, label: None, pty: None, seen: now });
            e.long = long;
            e.seen = now;
            if primary.is_some() {
                e.primary = primary;
            }
            if let Some(l) = self.pending_labels.remove(&sid) {
                e.label = Some(l);
            }
            if let Some(t) = self.pending_pty.remove(&sid) {
                e.pty = Some(t);
            }
        }
    }

    fn fig0_3(&mut self, f: &[u8], now: f64) {
        let mut p = 0;
        while p + 5 <= f.len() {
            let scid = (f[p] as u16) << 4 | (f[p + 1] >> 4) as u16;
            let caorg = f[p + 1] & 1 != 0;
            let subch = f[p + 3] >> 2;
            self.packet.insert(scid, (subch, now));
            p += 5 + if caorg { 2 } else { 0 };
        }
    }

    fn fig0_17(&mut self, f: &[u8]) {
        for c in f.as_chunks::<4>().0 {
            let sid = u16::from_be_bytes([c[0], c[1]]) as u32;
            let pty = c[3] & 0x1F;
            match self.services.get_mut(&sid) {
                Some(s) => s.pty = Some(pty),
                None => {
                    self.pending_pty.insert(sid, pty);
                }
            }
        }
    }

    fn fig1(&mut self, d: &[u8]) {
        let charset = d[0] >> 4;
        let ext = d[0] & 7;
        let f = &d[1..];
        let (id, rest) = match ext {
            0 | 1 if f.len() >= 2 + 16 => (u16::from_be_bytes([f[0], f[1]]) as u32, &f[2..]),
            5 if f.len() >= 4 + 16 => (u32::from_be_bytes([f[0], f[1], f[2], f[3]]), &f[4..]),
            _ => return,
        };
        let label = decode_label(&rest[..16], charset);
        match ext {
            0 => {
                if self.eid.is_none_or(|e| e as u32 == id) {
                    self.label = Some(label);
                }
            }
            _ => match self.services.get_mut(&id) {
                Some(s) => s.label = Some(label),
                None => {
                    if self.pending_labels.len() < 64 {
                        self.pending_labels.insert(id, label);
                    }
                }
            },
        }
    }

    /// Drops what the FIC has stopped describing (a reconfiguration).
    pub fn expire(&mut self, now: f64) {
        self.subchannels.retain(|_, v| now - v.1 <= STALE_S);
        self.services.retain(|_, s| now - s.seen <= STALE_S);
        self.packet.retain(|_, v| now - v.1 <= STALE_S);
    }

    pub fn subchannel(&self, id: u8) -> Option<SubChannel> {
        self.subchannels.get(&id).map(|v| v.0)
    }

    /// One row per service with a known primary component, in order of
    /// sub-channel id (unknown sub-channels last).
    pub fn rows(&self) -> Vec<Row> {
        let mut rows: Vec<Row> = self
            .services
            .values()
            .filter_map(|s| {
                let (kind, subch_id) = match s.primary? {
                    Component::Audio { ascty: 63, subch } => (Kind::DabPlus, Some(subch)),
                    Component::Audio { subch, .. } => (Kind::Dab, Some(subch)),
                    Component::Data { subch, .. } => (Kind::Data, Some(subch)),
                    Component::Packet { scid } => (Kind::Data, self.packet.get(&scid).map(|v| v.0)),
                };
                Some(Row {
                    sid: s.sid,
                    long: s.long,
                    label: s.label.clone(),
                    kind,
                    pty: if s.long { None } else { s.pty },
                    subch: subch_id.and_then(|i| self.subchannel(i)),
                    subch_id,
                })
            })
            .collect();
        rows.sort_by_key(|r| (r.subch_id.unwrap_or(u8::MAX), r.sid));
        rows
    }
}
