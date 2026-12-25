//! The messages of a P25 control channel (twelve octets: last-block flag,
//! protected flag, number 6 bits, MFID 8, arguments 64, CRC-16) and what
//! they tell about the system ([`Control`]).
//!
//! Layouts from the published figures or the real recording; those of the
//! grant update (0x02) and of the call between two radios (0x04) rest on
//! published text only. A channel is a table number (4 bits) and a channel
//! number (12): its frequency is told only once that table was received.
//! The channels of a two-slot table (0x33) are named without a frequency:
//! nothing at hand says how their numbers count the slots.

/// A channel table.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Table {
    pub base_hz: u64,
    pub step_hz: u32,
    pub offset_hz: i64,
    /// Bandwidth, Hz (0: not told).
    pub width_hz: u32,
    /// Two-slot channels: their voice is phase 2 and is not read.
    pub two_slot: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Message {
    /// Voice channel granted to a group.
    GroupGrant { options: u8, channel: u16, group: u16, source: u32 },
    /// Groups talking now, and where.
    GrantUpdate([(u16, u16); 2]),
    /// Voice channel granted to a call between two radios.
    UnitGrant { channel: u16, target: u32, source: u32 },
    Affiliation { value: u8, group: u16, unit: u32 },
    Registration { value: u8, system: u16, unit: u32 },
    ChannelTable { id: u8, table: Table },
    Secondary { rfss: u8, site: u8, channels: [u16; 2] },
    Site { neighbour: bool, system: u16, rfss: u8, site: u8, channel: u16 },
    Network { wacn: u32, system: u16, channel: u16 },
    Protected,
    /// A manufacturer's own: number and MFID.
    Maker { op: u8, mfid: u8 },
    Other(u8),
}

/// `v` as offset: its top bit (of `n` + 1) says above.
fn signed(v: u64, n: u32) -> i64 {
    let m = (v & ((1 << n) - 1)) as i64;
    if v >> n & 1 == 1 { m } else { -m }
}

impl Message {
    /// A block whose CRC-16 is valid.
    pub fn parse(b: &[u8; 12]) -> Message {
        let (op, mfid) = (b[0] & 63, b[1]);
        if b[0] & 0x40 != 0 {
            return Message::Protected;
        }
        if mfid > 1 {
            return Message::Maker { op, mfid };
        }
        let a = b[2..10].iter().fold(0u64, |v, &x| v << 8 | x as u64);
        let ch = |s: u32| (a >> s) as u16;
        let unit = |s: u32| (a >> s) as u32 & 0xFF_FFFF;
        let id = (a >> 60) as u8;
        let table = |width_hz: u32, offset_hz: i64, two_slot: bool| Message::ChannelTable {
            id,
            table: Table { base_hz: (a & 0xFFFF_FFFF) * 5, step_hz: ((a >> 32) as u32 & 0x3FF) * 125, offset_hz, width_hz, two_slot },
        };
        let step = ((a >> 32) as i64 & 0x3FF) * 125;
        match op {
            0x00 => Message::GroupGrant { options: (a >> 56) as u8, channel: ch(40), group: ch(24), source: unit(0) },
            0x02 => Message::GrantUpdate([(ch(48), ch(32)), (ch(16), ch(0))]),
            0x04 => Message::UnitGrant { channel: ch(48), target: unit(24), source: unit(0) },
            0x28 => Message::Affiliation { value: (a >> 56) as u8 & 3, group: ch(24), unit: unit(0) },
            0x2C => Message::Registration { value: (a >> 60) as u8 & 3, system: ch(48) & 0xFFF, unit: unit(0) },
            0x33 => table(0, signed(a >> 42 & 0x3FFF, 13) * step, true),
            0x34 => table(
                match a >> 56 & 15 {
                    4 => 6_250,
                    5 => 12_500,
                    _ => 0,
                },
                signed(a >> 42 & 0x3FFF, 13) * step,
                false,
            ),
            0x3D => table((a >> 51) as u32 % 512 * 125, signed(a >> 42 & 0x1FF, 8) * 250_000, false),
            0x39 => Message::Secondary { rfss: (a >> 56) as u8, site: (a >> 48) as u8, channels: [ch(32), ch(8)] },
            0x3A | 0x3C => Message::Site { neighbour: op == 0x3C, system: ch(40) & 0xFFF, rfss: (a >> 32) as u8, site: (a >> 24) as u8, channel: ch(8) },
            0x3B => Message::Network { wacn: (a >> 36) as u32 & 0xF_FFFF, system: ch(24) & 0xFFF, channel: ch(8) },
            n => Message::Other(n),
        }
    }
}

/// What a message is worth saying.
#[derive(Clone, Debug, PartialEq)]
pub enum Note {
    /// Something not known before about the system (its broadcasts repeat
    /// several times a second: said once, and again if it changes).
    System(String),
    /// Traffic of the radios.
    Traffic { from: String, to: String, text: String },
    /// Not read, only counted: what, and how many so far.
    Counted { what: String, n: u32 },
}

impl Note {
    /// The event line, without the count.
    pub fn line(&self) -> String {
        match self {
            Note::System(t) if t.starts_with(CONTROL_CHANNEL) => format!("P25 {t}"),
            Note::System(t) => format!("P25 · {t}"),
            Note::Traffic { from, to, text } => {
                let from = if from.is_empty() { String::new() } else { format!("from {from}") };
                let to = if to.is_empty() { String::new() } else { format!("to {to}") };
                let p: Vec<&str> = [from.as_str(), to.as_str()].into_iter().filter(|s| !s.is_empty()).collect();
                format!("P25 · {} · {text}", p.join(" "))
            }
            Note::Counted { what, .. } => format!("P25 · {what}"),
        }
    }
}

const CONTROL_CHANNEL: &str = "control channel";

/// "433.5500 MHz" (more decimals when it has them).
pub fn mhz(hz: u64) -> String {
    let s = format!("{:.6}", hz as f64 / 1e6);
    let keep = s.trim_end_matches('0').len().max(s.len() - 2);
    format!("{} MHz", &s[..keep])
}

/// Neighbour sites and uninterpreted kinds remembered, at most.
const KEEP: usize = 64;

/// What the control channel has told so far.
#[derive(Clone, Debug, Default)]
pub struct Control {
    tables: [Option<Table>; 16],
    wacn: Option<u32>,
    system: Option<u16>,
    /// RFSS, site and its control channel.
    site: Option<(u8, u8, u16)>,
    /// What was last said of the system, by subject.
    said: Vec<(u32, String)>,
    counted: Vec<(String, u32)>,
}

impl Control {
    /// The frequency of a channel, its table received (not for two-slot
    /// channels).
    pub fn frequency(&self, channel: u16) -> Option<u64> {
        let t = self.tables[channel as usize >> 12].filter(|t| !t.two_slot)?;
        Some(t.base_hz + (channel & 0xFFF) as u64 * t.step_hz as u64)
    }

    fn channel_text(&self, channel: u16) -> String {
        let (id, n) = (channel >> 12, channel & 0xFFF);
        match (self.frequency(channel), self.tables[id as usize]) {
            (Some(f), _) => mhz(f),
            (None, Some(_)) => format!("two-slot channel {id}-{n}, not read"),
            _ => format!("channel {id}-{n}"),
        }
    }

    /// A broadcast that only a control channel sends was read.
    pub fn is_control(&self) -> bool {
        self.wacn.is_some() || self.site.is_some()
    }

    /// "network ABCDE · system 321 · site 3-7 · 433.5500 MHz", the parts
    /// known; empty before any.
    pub fn identity(&self) -> String {
        let mut p = Vec::new();
        if let Some(w) = self.wacn {
            p.push(format!("network {w:05X}"));
        }
        if let Some(s) = self.system {
            p.push(format!("system {s:03X}"));
        }
        if let Some((r, s, ch)) = self.site {
            p.push(format!("site {r}-{s}"));
            p.push(self.channel_text(ch));
        }
        p.join(" · ")
    }

    /// `text` about `key`, unless it was the last thing said about it.
    fn say(&mut self, key: u32, text: String) -> Option<Note> {
        match self.said.iter().position(|s| s.0 == key) {
            Some(i) if self.said[i].1 == text => return None,
            Some(i) => self.said[i].1.clone_from(&text),
            None if self.said.len() >= 2 * KEEP => return None,
            None => self.said.push((key, text.clone())),
        }
        Some(Note::System(text))
    }

    fn count(&mut self, what: String) -> Option<Note> {
        let i = match self.counted.iter().position(|c| c.0 == what) {
            Some(i) => i,
            None if self.counted.len() >= KEEP => return None,
            None => {
                self.counted.push((what.clone(), 0));
                self.counted.len() - 1
            }
        };
        self.counted[i].1 += 1;
        Some(Note::Counted { what, n: self.counted[i].1 })
    }

    /// Takes in a message (CRC valid): what to say of it, if anything.
    pub fn apply(&mut self, block: &[u8; 12]) -> Vec<Note> {
        let answer = |v: u8| ["accepted", "failed", "denied", "refused"][v as usize & 3];
        let traffic = |from: u32, to: String, text: String| Note::Traffic { from: if from == 0 { String::new() } else { from.to_string() }, to, text };
        let one = match Message::parse(block) {
            Message::GroupGrant { options, channel, group, source } => {
                let mut t = format!("voice call on {}", self.channel_text(channel));
                if options & super::OPT_EMERGENCY != 0 {
                    t.push_str(" · emergency");
                }
                if options & super::OPT_PROTECTED != 0 {
                    t.push_str(" · encrypted");
                }
                Some(traffic(source, format!("group {group}"), t))
            }
            Message::GrantUpdate(pairs) => {
                let n = if pairs[0] == pairs[1] { 1 } else { 2 };
                return pairs[..n].iter().map(|&(ch, g)| traffic(0, format!("group {g}"), format!("voice call in progress on {}", self.channel_text(ch)))).collect();
            }
            Message::UnitGrant { channel, target, source } => Some(traffic(source, target.to_string(), format!("voice call on {}", self.channel_text(channel)))),
            Message::Affiliation { value, group, unit } => Some(traffic(0, unit.to_string(), format!("affiliation to group {group} {}", answer(value)))),
            Message::Registration { value, unit, .. } => Some(traffic(0, unit.to_string(), format!("registration {}", answer(value)))),
            Message::ChannelTable { id, table: t } => {
                self.tables[id as usize] = Some(t);
                let offset = match t.offset_hz {
                    0 => String::new(),
                    o => format!(" · transmit {:+} MHz", o as f64 / 1e6),
                };
                let mut text = format!("channel table {id} · from {} in steps of {} kHz{offset}", mhz(t.base_hz), t.step_hz as f64 / 1e3);
                if t.two_slot {
                    text.push_str(" · two-slot channels (phase 2), voice not read");
                }
                let mut out: Vec<Note> = self.say(0x100 + id as u32, text).into_iter().collect();
                // The site's channel may have its frequency now.
                out.extend(self.say_identity());
                return out;
            }
            Message::Secondary { rfss, site, channels } => {
                let mut t = format!("site {rfss}-{site} · secondary control channel {}", self.channel_text(channels[0]));
                if channels[1] != channels[0] {
                    t.push_str(&format!(" and {}", self.channel_text(channels[1])));
                }
                self.say(0x200, t)
            }
            Message::Site { neighbour: true, rfss, site, channel, system } => {
                let sys = if self.system.is_some_and(|s| s != system) { format!(" · system {system:03X}") } else { String::new() };
                let t = format!("neighbour site {rfss}-{site}{sys} · {}", self.channel_text(channel));
                self.say(0x1_0000 | (rfss as u32) << 8 | site as u32, t)
            }
            Message::Site { system, rfss, site, channel, .. } => {
                self.system = Some(system);
                self.site = Some((rfss, site, channel));
                self.say_identity()
            }
            Message::Network { wacn, system, .. } => {
                self.wacn = Some(wacn);
                self.system = Some(system);
                self.say_identity()
            }
            Message::Protected => self.count("protected message".into()),
            Message::Maker { op, mfid } => self.count(format!("manufacturer's message 0x{op:02X} (MFID 0x{mfid:02X})")),
            Message::Other(op) => self.count(format!("message type 0x{op:02X}, not interpreted")),
        };
        one.into_iter().collect()
    }

    fn say_identity(&mut self) -> Option<Note> {
        let id = self.identity();
        if id.is_empty() {
            return None;
        }
        self.say(0, format!("control channel · {id}"))
    }
}
