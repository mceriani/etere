//! Wireless M-Bus (EN 13757-4): the link layer shared by modes T1, C1 and N,
//! header only, and the decoder of modes T1 and C1 on the generic burst
//! analysis (mode N, 169 MHz, has a narrow receiver of its own:
//! [`crate::ism::nmode`]).
//!
//! Sources (read to learn the facts; no code taken): EN 13757-4 as
//! summarised in the comments of the rtl_433 m_bus decoder
//! (`src/devices/m_bus.c`: sync words of C1 / T1, block layout, CRC, short
//! and long transport header CIs, device types 0x31-0x37); the CI-field
//! list and the security modes of wmbusmeters (`src/wmbus.cc`,
//! `src/wmbus.h`: DLMS/COSEM CIs, 0x80 / 0x8A / 0x8B, extended link layers
//! 0x8C-0x8F, security mode in 5 bits of the configuration field).
//!
//! T1 and C1 send at 100 kchip/s (T1: 3-out-of-6 code, C1: NRZ) at
//! 868.95 MHz; preamble 0101..., then the pattern 0x543D; C1 continues with
//! 0x54CD (frame format A) or 0x543D (format B), T1 with the 3-out-of-6
//! coded frame (two 6-chip codes per byte, high nibble first).
//!
//! Format A: block 1 = L, C, manufacturer (2 bytes, little endian, three
//! 5-bit letters), identifier (4 BCD bytes, little endian), version, device
//! type, CRC; then blocks of up to 16 bytes + CRC; the CI field opens block
//! 2. Format B: one CRC over the first 128 bytes (or the whole frame when
//! shorter), with the CI field after the device type; a longer frame has a
//! third block with its own CRC. CRC-16: polynomial 0x3D65, initial value
//! 0, complemented, MSB first.
//!
//! Shown: who speaks (the C field in words), the device type, manufacturer,
//! version, CI, L and a content label read from the transport header
//! (security mode of the configuration field). The identifier is a
//! household's meter: only its last two digits are ever kept ("…78"); the
//! second address of long headers and extended link layers are never read.
//!
//! The content, in three cases only:
//! - DLMS frames that declare general-glo-ciphering (tag 0xDB) with a
//!   consistent length and the encryption bit of the security control byte:
//!   labelled `encrypted (DLMS ciphering)`; the system title and everything
//!   after the security byte are never read.
//! - The status byte of the transport header of frames from the meter (CI
//!   0x7A, 0x72), in words (EN 13757-3; the bit table as in wmbusmeters
//!   `src/wmbus.h`, `LIST_OF_TPL_STATUS_BITS`; rtl_433 reads the byte at
//!   the same place for 0x7A / 0x72).
//! - Frames declared in clear (0x7A / 0x72 with security mode 0, 0x78 with
//!   no transport header) with every block valid: the data records of
//!   EN 13757-3 in a subset (DIF/DIFE/VIF as summarised in the comments of
//!   rtl_433 `m_bus.c`; the DIFE limit, the plain-text VIF length byte and
//!   the date fields as read by wmbusmeters `src/dvparser.cc`). Identifier
//!   records (fabrication number, enhanced identification, bus address),
//!   plain text, variable-length and manufacturer data are never shown.

use super::{bytes_from, crc16, find_all, Input, Outcome};

pub const NAME_T1: &str = "Wireless M-Bus mode T1";
pub const NAME_C1: &str = "Wireless M-Bus mode C1";
pub const NAME_N: &str = "Wireless M-Bus mode N";

/// The Wireless M-Bus protocols (their identifiers are always masked).
pub fn is_wmbus(protocol: &str) -> bool {
    protocol == NAME_T1 || protocol == NAME_C1 || protocol == NAME_N
}

/// 3-out-of-6 codes of the nibbles 0..F.
pub const CODES: [u8; 16] = [0x16, 0x0D, 0x0E, 0x0B, 0x1C, 0x19, 0x1A, 0x13, 0x2C, 0x25, 0x26, 0x23, 0x34, 0x31, 0x32, 0x29];

/// CRC-16 of EN 13757-4 (polynomial 0x3D65, complemented).
pub fn crc(d: &[u8]) -> u16 {
    crc16(d, 0x3D65, 0) ^ 0xFFFF
}

fn crc_ok(block: &[u8]) -> bool {
    let n = block.len();
    n >= 3 && crc(&block[..n - 2]) == u16::from_be_bytes([block[n - 2], block[n - 1]])
}

/// Bytes of a 3-out-of-6 chip stream from bit `start`, up to the first invalid code.
pub fn three_of_six(bits: &super::Bits, start: usize) -> Vec<u8> {
    let mut out = Vec::new();
    let mut p = start;
    while let (Some(h), Some(l)) = (bits.value(p, 6), bits.value(p + 6, 6)) {
        let (Some(h), Some(l)) = (CODES.iter().position(|&c| c as u64 == h), CODES.iter().position(|&c| c as u64 == l)) else { break };
        out.push((h << 4 | l) as u8);
        p += 12;
    }
    out
}

/// Bytes on air of a whole frame (from L, CRCs included) with this L field.
pub fn frame_len(l: u8, format_b: bool) -> usize {
    let l = l as usize;
    if format_b {
        l + 1
    } else {
        let rest = l.saturating_sub(9);
        12 + rest + 2 * rest.div_ceil(16)
    }
}

/// A link-layer header read with valid CRCs.
#[derive(Clone, Debug, PartialEq)]
pub struct Link {
    pub l: u8,
    pub c: u8,
    pub manufacturer: String,
    /// The last two digits of the identifier, as shown ("78").
    pub id_tail: String,
    pub version: u8,
    pub device: u8,
    pub ci: u8,
    pub content: String,
    /// The transport header's status in words (frames from the meter, only
    /// when one of bits 0-4 is set).
    pub status: Option<String>,
    /// Readings of a frame in clear (at most [`MAX_READINGS`]; never an identifier).
    pub readings: Vec<(&'static str, String)>,
    /// Readings beyond [`MAX_READINGS`].
    pub more: usize,
    /// Records skipped (outside the subset, identifiers, manufacturer data).
    pub not_interpreted: usize,
    pub format_b: bool,
    /// Blocks with a valid CRC, and blocks of the frame.
    pub blocks_ok: usize,
    pub blocks: usize,
}

/// Readings shown per message at most.
pub const MAX_READINGS: usize = 8;

/// "1 reading", "3 readings".
fn count(n: usize, what: &str) -> String {
    if n == 1 {
        format!("1 {what}")
    } else {
        format!("{n} {what}s")
    }
}

impl Link {
    /// The identifier as shown: "…78".
    pub fn short_id(&self) -> String {
        format!("…{}", self.id_tail)
    }

    /// The fields of the message, in the order they are shown.
    pub fn fields(&self) -> Vec<(&'static str, String)> {
        let mut f = vec![("device", device_words(self.device))];
        if let Some(s) = &self.status {
            f.push(("status", s.clone()));
        }
        f.extend([
            ("manufacturer", self.manufacturer.clone()),
            ("version", self.version.to_string()),
            ("function", c_words(self.c).to_string()),
            ("C", format!("{:02X}", self.c)),
            ("CI", format!("{:02X}", self.ci)),
            ("L", self.l.to_string()),
            ("content", self.content.clone()),
        ]);
        f.extend(self.readings.iter().cloned());
        if self.more > 0 {
            f.push(("more", count(self.more, "reading")));
        }
        if !self.readings.is_empty() && self.not_interpreted > 0 {
            f.push(("not interpreted", count(self.not_interpreted, "record")));
        }
        f
    }

    /// "block CRC-16 (format B), 1 of 1 blocks".
    pub fn validation(&self) -> String {
        format!("block CRC-16 (format {}), {} of {} blocks", if self.format_b { 'B' } else { 'A' }, self.blocks_ok, self.blocks)
    }
}

/// The device type in words; unknown types as "type 5E".
pub fn device_words(t: u8) -> String {
    let w = match t {
        0x00 => "other",
        0x02 => "electricity",
        0x03 => "gas",
        0x04 => "heat",
        0x06 => "warm water",
        0x07 => "water",
        0x08 => "heat cost allocator",
        0x0A => "cooling",
        0x0C => "heat (inlet)",
        0x0D => "heat/cooling",
        0x15 => "hot water",
        0x16 => "cold water",
        0x1A => "smoke detector",
        0x1B => "room sensor",
        0x1D => "door/window sensor",
        0x31 => "communication controller",
        0x32 => "unidirectional repeater",
        0x33 => "bidirectional repeater",
        0x36 => "RF converter (system side)",
        0x37 => "RF converter (meter side)",
        _ => return format!("type {t:02X}"),
    };
    w.to_string()
}

/// Who speaks, from the C field (EN 13757-4 link functions).
pub fn c_words(c: u8) -> &'static str {
    match c {
        0x40 => "link reset",
        0x43 | 0x53 | 0x73 => "command to the meter",
        0x5A | 0x7A | 0x5B | 0x7B => "request to the meter",
        0x44 => "data from the meter",
        0x46 => "installation request",
        0x47 => "access request",
        0x48 => "access demand",
        0x00 | 0x10 | 0x20 | 0x30 => "acknowledgement",
        0x01 => "negative acknowledgement",
        0x06 => "installation confirmed",
        0x08 | 0x18 | 0x28 | 0x38 => "reply from the meter",
        _ => "unknown function",
    }
}

/// The transport header a CI field announces.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Tpl {
    None,
    /// CI, access number, status, configuration field (2 bytes).
    Short,
    /// CI, identifier (4), manufacturer (2), version, type (the second
    /// address), access number, status, configuration field (2 bytes).
    Long,
}

pub fn tpl(ci: u8) -> Tpl {
    match ci {
        0x5A | 0x61 | 0x65 | 0x7A | 0x7D | 0x7F | 0x8A => Tpl::Short,
        0x5B | 0x60 | 0x64 | 0x6C | 0x6D | 0x72 | 0x7C | 0x7E | 0x80 | 0x8B => Tpl::Long,
        _ => Tpl::None,
    }
}

/// A DLMS/COSEM application layer (to the meter: 0x60 / 0x61; from it:
/// 0x7C / 0x7D).
pub fn is_dlms(ci: u8) -> bool {
    matches!(ci, 0x60 | 0x61 | 0x7C | 0x7D)
}

/// Security mode (bits 8-12 of the configuration field, little endian) of
/// the transport header after the CI (`after`: the bytes from the CI on).
pub fn security_mode(after: &[u8]) -> Option<u8> {
    let at = match tpl(*after.first()?) {
        Tpl::Short => 3,
        Tpl::Long => 11,
        Tpl::None => return None,
    };
    after.get(at + 1).map(|b| b & 0x1F)
}

/// The content label (`after`: the bytes from the CI on, as far as read,
/// all of them under a valid CRC).
pub fn content(after: &[u8]) -> String {
    read_content(after, &vec![true; after.len()]).label
}

/// What the content of a frame shows.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Content {
    pub label: String,
    pub status: Option<String>,
    pub readings: Vec<(&'static str, String)>,
    pub more: usize,
    pub not_interpreted: usize,
}

/// The content (`data`: the bytes from the CI to the end of the frame as
/// L announces it, CRC bytes removed; `ok`: for each byte, whether it was
/// received and its block's CRC is valid).
pub fn read_content(data: &[u8], ok: &[bool]) -> Content {
    let mut c = Content { label: "not decoded".into(), ..Content::default() };
    let Some(&ci) = data.first() else { return c };
    let valid = |a: usize, b: usize| b <= data.len() && b <= ok.len() && ok[a..b].iter().all(|&x| x);
    // The status byte of frames from the meter.
    let st_at = match ci {
        0x7A => Some(2),
        0x72 => Some(10),
        _ => None,
    };
    if let Some(at) = st_at.filter(|&at| valid(at, at + 1)) {
        c.status = status_words(data[at]);
    }
    // The transport header is read only under a valid CRC.
    let hdr = match tpl(ci) {
        Tpl::Short => 5,
        Tpl::Long => 13,
        Tpl::None => 1,
    };
    if is_dlms(ci) {
        c.label = if valid(0, hdr.min(data.len())) && dlms_ciphered(data, ok, hdr) { "encrypted (DLMS ciphering)" } else { "DLMS/COSEM (not decoded)" }.into();
        return c;
    }
    match ci {
        0x7A | 0x72 => {
            if !valid(0, hdr) {
                return c;
            }
            match security_mode(data) {
                Some(0) => {}
                Some(m) => {
                    c.label = format!("encrypted (mode {m})");
                    return c;
                }
                None => return c,
            }
        }
        0x78 => {}
        _ => {
            if valid(0, hdr) {
                if let Some(m) = security_mode(data).filter(|&m| m != 0) {
                    c.label = format!("encrypted (mode {m})");
                }
            }
            return c;
        }
    }
    c.label = "clear (not interpreted)".into();
    // Readings only when every byte of the frame arrived under a valid CRC.
    if data.len() <= hdr || !valid(0, data.len()) {
        return c;
    }
    let r = records(&data[hdr..]);
    if r.readings.is_empty() {
        return c;
    }
    c.label = "clear".into();
    c.more = r.readings.len().saturating_sub(MAX_READINGS);
    c.readings = r.readings.into_iter().take(MAX_READINGS).collect();
    c.not_interpreted = r.skipped;
    c
}

/// The status byte in words (bits 0-4, EN 13757-3); None when none is set.
pub fn status_words(s: u8) -> Option<String> {
    let mut w: Vec<&str> = Vec::new();
    match s & 3 {
        1 => w.push("application busy"),
        2 => w.push("application error"),
        3 => w.push("alarm"),
        _ => {}
    }
    if s & 0x04 != 0 {
        w.push("power low");
    }
    if s & 0x08 != 0 {
        w.push("permanent error");
    }
    if s & 0x10 != 0 {
        w.push("temporary error");
    }
    (!w.is_empty()).then(|| w.join(", "))
}

/// A DLMS frame that declares general-glo-ciphering: after the transport
/// header (`hdr` bytes) `01 01`, the tag 0xDB, a system title of 0 or 8
/// bytes (skipped, never read), a length below 0x80 equal to the bytes left
/// after it, a security control byte with the encryption bit (0x20); every
/// byte used under a valid CRC. Nothing after the security byte is read.
fn dlms_ciphered(data: &[u8], ok: &[bool], hdr: usize) -> bool {
    let at = |i: usize| -> Option<u8> { (i < data.len() && ok.get(i) == Some(&true)).then(|| data[i]) };
    if at(hdr) != Some(0x01) || at(hdr + 1) != Some(0x01) || at(hdr + 2) != Some(0xDB) {
        return false;
    }
    let title = match at(hdr + 3) {
        Some(t @ (0 | 8)) => t as usize,
        _ => return false,
    };
    // The title's bytes must have arrived under a valid CRC too (they place the length).
    if !(hdr + 4..hdr + 4 + title).all(|i| at(i).is_some()) {
        return false;
    }
    let p = hdr + 4 + title;
    let Some(len) = at(p) else { return false };
    if len >= 0x80 || len as usize != data.len().saturating_sub(p + 1) {
        return false;
    }
    at(p + 1).is_some_and(|sc| sc & 0x20 != 0)
}

/// Data records read: readings in order, records skipped.
#[derive(Debug, Default)]
struct Records {
    readings: Vec<(&'static str, String)>,
    skipped: usize,
}

/// The value of a data field.
enum Num {
    Int(i128),
    Real(f64),
}

/// The names of the readings (the keys of their fields).
pub const READINGS: [&str; 15] = [
    "energy",
    "volume",
    "mass",
    "on time",
    "operating time",
    "power",
    "volume flow",
    "mass flow",
    "flow temperature",
    "return temperature",
    "temperature difference",
    "external temperature",
    "pressure",
    "date",
    "date and time",
];

/// Whether a field of a meter's message is a reading.
pub fn is_reading(key: &str) -> bool {
    READINGS.contains(&key)
}

/// Bytes of the data field from the DIF's low nibble (None: variable or special).
fn data_len(dif: u8) -> Option<usize> {
    Some(match dif & 0x0F {
        0 | 8 => 0,
        1 | 9 => 1,
        2 | 0xA => 2,
        3 | 0xB => 3,
        4 | 5 | 0xC => 4,
        6 | 0xE => 6,
        7 => 8,
        _ => return None,
    })
}

/// Bytes after the LVAR byte of a variable-length field (rtl_433
/// `m_bus.c`: 00-BF text, C0-DF BCD, E0-EF binary, F0-FA real; FB-FF
/// reserved: None).
fn lvar_len(lvar: u8) -> Option<usize> {
    Some(match lvar {
        0x00..=0xBF => lvar as usize,
        0xC0..=0xCF => (lvar - 0xC0) as usize,
        0xD0..=0xDF => (lvar - 0xD0) as usize,
        0xE0..=0xEF => (lvar - 0xE0) as usize,
        0xF0..=0xFA => (lvar - 0xF0) as usize,
        _ => return None,
    })
}

/// The value of a fixed-length data field (None: no value, or a BCD digit
/// that is not decimal).
fn value(dif: u8, d: &[u8]) -> Option<Num> {
    let le = |d: &[u8]| d.iter().rev().fold(0u64, |a, &b| (a << 8) | b as u64);
    match dif & 0x0F {
        1 | 2 | 3 | 4 | 6 | 7 => {
            let bits = 8 * d.len() as u32;
            let v = le(d);
            let s = if bits < 64 { ((v << (64 - bits)) as i64) >> (64 - bits) } else { v as i64 };
            Some(Num::Int(s as i128))
        }
        5 => Some(Num::Real(f32::from_le_bytes([d[0], d[1], d[2], d[3]]) as f64)),
        9 | 0xA | 0xB | 0xC | 0xE => {
            let mut v: i128 = 0;
            for &b in d.iter().rev() {
                for nib in [b >> 4, b & 15] {
                    if nib > 9 {
                        return None;
                    }
                    v = v * 10 + nib as i128;
                }
            }
            Some(Num::Int(v))
        }
        _ => None,
    }
}

/// `v` times 10^`e` with the decimals the exponent carries.
fn decimal(v: &Num, e: i32) -> Option<String> {
    match *v {
        Num::Int(v) => {
            if e >= 0 {
                return Some((v * 10i128.pow(e as u32)).to_string());
            }
            let p = 10i128.pow((-e) as u32);
            let (sign, a) = (if v < 0 { "-" } else { "" }, v.unsigned_abs());
            let p = p as u128;
            Some(format!("{sign}{}.{:0w$}", a / p, a % p, w = (-e) as usize))
        }
        Num::Real(x) => {
            let y = x * 10f64.powi(e);
            y.is_finite().then(|| format!("{y:.*}", (-e).max(0) as usize))
        }
    }
}

/// Days in a month (2000-2127).
fn month_days(year: u32, month: u32) -> u32 {
    match month {
        2 if year.is_multiple_of(4) => 29,
        2 => 28,
        4 | 6 | 9 | 11 => 30,
        _ => 31,
    }
}

/// Date type G (two bytes, little endian): None when impossible.
fn date_g(lo: u8, hi: u8) -> Option<(u32, u32, u32)> {
    let day = (lo & 0x1F) as u32;
    let month = (hi & 0x0F) as u32;
    let year = 2000 + (((lo >> 5) as u32) | (((hi >> 4) as u32) << 3));
    ((1..=12).contains(&month) && day >= 1 && day <= month_days(year, month)).then_some((year, month, day))
}

/// What a record's reading is: None = stop (impossible date); Some(None) =
/// not interpreted; Some(Some((name, value))) = a reading.
type Interp = Option<Option<(&'static str, String)>>;

fn interpret(dif: u8, vif: u8, d: &[u8]) -> Interp {
    let n = (vif & 7) as i32;
    let n2 = (vif & 3) as i32;
    let (name, e, unit): (&'static str, i32, &str) = match vif {
        0x00..=0x07 => ("energy", n - 6, "kWh"),
        0x08..=0x0F => ("energy", n - 6, "MJ"),
        0x10..=0x17 => ("volume", n - 6, "m³"),
        0x18..=0x1F => ("mass", n - 3, "kg"),
        0x20..=0x27 => {
            let name = if vif < 0x24 { "on time" } else { "operating time" };
            let Some(Num::Int(v)) = value(dif, d) else { return Some(None) };
            let unit = ["second", "minute", "hour", "day"][n2 as usize];
            let s = if v == 1 || v == -1 { "" } else { "s" };
            return Some(Some((name, format!("{v} {unit}{s}"))));
        }
        0x28..=0x2F => ("power", n - 6, "kW"),
        0x30..=0x37 => ("power", n - 6, "MJ/h"),
        0x38..=0x3F => ("volume flow", n - 6, "m³/h"),
        0x40..=0x47 => ("volume flow", n - 7, "m³/min"),
        0x48..=0x4F => ("volume flow", n - 9, "m³/s"),
        0x50..=0x57 => ("mass flow", n - 3, "kg/h"),
        0x58..=0x5B => ("flow temperature", n2 - 3, "°C"),
        0x5C..=0x5F => ("return temperature", n2 - 3, "°C"),
        0x60..=0x63 => ("temperature difference", n2 - 3, "K"),
        0x64..=0x67 => ("external temperature", n2 - 3, "°C"),
        0x68..=0x6B => ("pressure", n2 - 3, "bar"),
        0x6C => {
            if dif & 0x0F != 2 {
                return Some(None);
            }
            let (y, m, dd) = date_g(d[0], d[1])?;
            return Some(Some(("date", format!("{y:04}-{m:02}-{dd:02}"))));
        }
        0x6D => {
            if dif & 0x0F != 4 {
                return Some(None);
            }
            // Type F: minute bits 0-5 (bit 7: invalid), hour bits 8-12, then type G.
            let (min, hour) = ((d[0] & 0x3F) as u32, (d[1] & 0x1F) as u32);
            if d[0] & 0x80 != 0 || min > 59 || hour > 23 {
                return None;
            }
            let (y, m, dd) = date_g(d[2], d[3])?;
            return Some(Some(("date and time", format!("{y:04}-{m:02}-{dd:02} {hour:02}:{min:02}"))));
        }
        // Identifiers (0x78-0x7A) and everything else: not interpreted.
        _ => return Some(None),
    };
    let Some(v) = value(dif, d) else { return Some(None) };
    Some(decimal(&v, e).map(|s| (name, format!("{s} {unit}"))))
}

/// The data records (EN 13757-3) of `d` (the application data after the
/// transport header). Stops where a length cannot be known or a record runs
/// past the end; what was read before stays.
fn records(d: &[u8]) -> Records {
    const MAX_EXT: usize = 10;
    let mut r = Records::default();
    let mut i = 0;
    while i < d.len() {
        let dif = d[i];
        i += 1;
        if dif == 0x2F {
            continue; // filler
        }
        if dif & 0x0F == 0x0F {
            // 0F / 1F: manufacturer data to the end; the rest: length unknown.
            if dif == 0x0F || dif == 0x1F {
                r.skipped += 1;
            }
            break;
        }
        let (mut storage, mut tariff, mut subunit) = (((dif >> 6) & 1) as u64, 0u32, 0u32);
        let mut more = dif & 0x80 != 0;
        let mut k = 0;
        while more {
            if k == MAX_EXT {
                return r;
            }
            let Some(&e) = d.get(i) else { return r };
            i += 1;
            storage |= ((e & 0x0F) as u64) << (1 + 4 * k);
            tariff |= (((e >> 4) & 3) as u32) << (2 * k);
            subunit |= (((e >> 6) & 1) as u32) << k;
            more = e & 0x80 != 0;
            k += 1;
        }
        let Some(&vif) = d.get(i) else { return r };
        i += 1;
        if vif & 0x7F == 0x7C {
            // Plain-text unit: a length byte and the text (never shown).
            let Some(&n) = d.get(i) else { return r };
            i += 1 + n as usize;
        }
        let mut vifes = 0;
        let mut more = vif & 0x80 != 0;
        while more {
            if vifes == MAX_EXT {
                return r;
            }
            let Some(&e) = d.get(i) else { return r };
            i += 1;
            vifes += 1;
            more = e & 0x80 != 0;
        }
        let n = match data_len(dif) {
            Some(n) => n,
            None => {
                // 0x?D: variable length, never interpreted.
                let Some(n) = d.get(i).and_then(|&l| lvar_len(l)) else { return r };
                i += 1;
                if i + n > d.len() {
                    return r;
                }
                i += n;
                r.skipped += 1;
                continue;
            }
        };
        if i + n > d.len() {
            return r;
        }
        let data = &d[i..i + n];
        i += n;
        if vifes > 0 || n == 0 {
            r.skipped += 1;
            continue;
        }
        match interpret(dif, vif, data) {
            None => return r,
            Some(None) => r.skipped += 1,
            Some(Some((name, v))) => {
                let mut q: Vec<String> = Vec::new();
                if storage > 0 {
                    q.push(format!("storage {storage}"));
                }
                if tariff > 0 {
                    q.push(format!("tariff {tariff}"));
                }
                if subunit > 0 {
                    q.push(format!("subunit {subunit}"));
                }
                match (dif >> 4) & 3 {
                    1 => q.push("maximum".into()),
                    2 => q.push("minimum".into()),
                    3 => q.push("during error".into()),
                    _ => {}
                }
                let v = if q.is_empty() { v } else { format!("({}) {v}", q.join(", ")) };
                r.readings.push((name, v));
            }
        }
    }
    r
}

/// The bytes from the CI to the end of the frame as L announces it, CRC
/// bytes removed, with whether each arrived under a valid CRC.
fn body(d: &[u8], format_b: bool) -> (Vec<u8>, Vec<bool>) {
    let l = d[0] as usize;
    let (mut data, mut ok) = (Vec::new(), Vec::new());
    let mut take = |a: usize, b: usize| {
        // Block [a, b) with its CRC after it.
        let good = d.get(a..b + 2).is_some_and(|_| crc_ok(&d[if a == 10 && format_b { 0 } else { a }..b + 2]));
        for i in a..b {
            data.push(d.get(i).copied().unwrap_or(0));
            ok.push(good && i < d.len());
        }
    };
    if format_b {
        let total = l + 1;
        let n = total.min(128);
        if n >= 12 {
            take(10, n - 2);
        }
        if total > 130 {
            take(128, total - 2);
        }
    } else {
        let mut at = 12;
        let mut left = l.saturating_sub(9);
        while left > 0 {
            let k = left.min(16);
            take(at, at + k);
            at += k + 2;
            left -= k;
        }
    }
    (data, ok)
}

/// The header of a frame (`d`: bytes from L, as far as read), format A or
/// B. Valid only with the CRCs that cover the shown fields: format A blocks
/// 1 and 2, format B the first block; the later blocks are only counted.
pub fn parse(d: &[u8], format_b: bool) -> Option<Link> {
    let l = *d.first()?;
    if l < 10 {
        return None;
    }
    let (after, blocks_ok, blocks): (Vec<u8>, usize, usize) = if format_b {
        let total = frame_len(l, true);
        // Header, CI, CRC at least.
        if total < 13 {
            return None;
        }
        let n = total.min(128);
        let b = d.get(..n)?;
        if !crc_ok(b) {
            return None;
        }
        let mut ok = 1;
        let mut blocks = 1;
        if total > 128 {
            blocks = 2;
            if d.get(128..total).is_some_and(crc_ok) {
                ok += 1;
            }
        }
        (b[10..n - 2].to_vec(), ok, blocks)
    } else {
        if !crc_ok(d.get(..12)?) {
            return None;
        }
        let rest = l as usize - 9;
        let n = rest.min(16);
        let b = d.get(12..12 + n + 2)?;
        if !crc_ok(b) {
            return None;
        }
        let blocks = 1 + rest.div_ceil(16);
        let mut ok = 2;
        let mut at = 12 + n + 2;
        let mut left = rest - n;
        while left > 0 {
            let k = left.min(16);
            if d.get(at..at + k + 2).is_some_and(crc_ok) {
                ok += 1;
            }
            at += k + 2;
            left -= k;
        }
        (b[..n].to_vec(), ok, blocks)
    };
    let ci = *after.first()?;
    let m = u16::from_le_bytes([d[2], d[3]]);
    let letter = |k: u16| char::from(((m >> k) & 0x1F) as u8 + 0x40);
    let manufacturer: String = [letter(10), letter(5), letter(0)].iter().collect();
    let (data, ok) = body(d, format_b);
    let mut ct = read_content(&data, &ok);
    if blocks_ok != blocks {
        // Readings only with every block valid (`ok` already says so; kept explicit).
        ct.readings.clear();
        ct.more = 0;
        ct.not_interpreted = 0;
        if ct.label == "clear" {
            ct.label = "clear (not interpreted)".into();
        }
    }
    Some(Link {
        l,
        c: d[1],
        manufacturer,
        id_tail: format!("{:02X}", d[4]),
        version: d[8],
        device: d[9],
        ci,
        content: ct.label,
        status: ct.status,
        readings: ct.readings,
        more: ct.more,
        not_interpreted: ct.not_interpreted,
        format_b,
        blocks_ok,
        blocks,
    })
}

pub fn decode(inp: &Input, o: &mut Outcome) {
    for row in &inp.a.rows {
        for bits in [row.bits.clone(), row.bits.inverted()] {
            for p in find_all(&bits, 0x543D, 16) {
                // A frame-shaped burst: its bits carry an identifier.
                o.remote = true;
                let next = bits.value(p + 16, 16);
                let (name, h) = match next {
                    Some(0x54CD) => (NAME_C1, parse(&bytes_from(&bits, p + 32), false)),
                    Some(0x543D) => (NAME_C1, parse(&bytes_from(&bits, p + 32), true)),
                    _ => (NAME_T1, parse(&three_of_six(&bits, p + 16), false)),
                };
                let Some(h) = h else { continue };
                o.messages.push(inp.message(name, true, h.short_id(), h.fields(), h.validation()));
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A frame with invented contents: `len` = L, CI and the bytes after it.
    fn frame(format_b: bool, l: u8, c: u8, device: u8, after: &[u8]) -> Vec<u8> {
        let m: u16 = (1 << 10) | (2 << 5) | 3; // "ABC"
        let mut body = vec![l, c, m as u8, (m >> 8) as u8, 0x78, 0x56, 0x34, 0x12, 33, device];
        let mut payload = after.to_vec();
        payload.resize(l as usize - 9, 0x5A);
        if format_b {
            let total = frame_len(l, true);
            let first = total.min(128) - 2;
            body.extend(&payload[..first - 10]);
            let c1 = crc(&body);
            body.extend(c1.to_be_bytes());
            if total > 128 {
                let n3 = total - 128 - 2;
                let mut b3 = payload[first - 10..first - 10 + n3].to_vec();
                let c3 = crc(&b3);
                b3.extend(c3.to_be_bytes());
                body.extend(b3);
            }
            assert_eq!(body.len(), total);
            body
        } else {
            let c1 = crc(&body);
            body.extend(c1.to_be_bytes());
            for chunk in payload.chunks(16) {
                body.extend(chunk);
                body.extend(crc(chunk).to_be_bytes());
            }
            assert_eq!(body.len(), frame_len(l, false));
            body
        }
    }

    #[test]
    fn round_trip_formats_a_and_b() {
        for format_b in [false, true] {
            for l in [10u8, 12, 24, 25, 26, 59, 80, 92, 127, 128, 200, 255] {
                // Format B: L 128 and 129 would leave a third block without room for its CRC.
                if format_b && (128..130).contains(&l) {
                    continue;
                }
                if format_b && l < 12 {
                    assert!(parse(&[l, 0x44, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14], true).is_none());
                    continue;
                }
                let f = frame(format_b, l, 0x44, 0x03, &[0x7A, 0x11, 0x00, 0x00, 0x05]);
                let h = parse(&f, format_b).unwrap_or_else(|| panic!("format_b {format_b} L {l}"));
                assert_eq!((h.l, h.c, h.manufacturer.as_str(), h.version, h.device, h.ci), (l, 0x44, "ABC", 33, 0x03, 0x7A));
                assert_eq!(h.short_id(), "…78");
                assert_eq!(h.blocks_ok, h.blocks);
                let want_blocks = if format_b { if l >= 128 { 2 } else { 1 } } else { 1 + (l as usize - 9).div_ceil(16) };
                assert_eq!(h.blocks, want_blocks, "format_b {format_b} L {l}");
                if l >= 15 {
                    assert_eq!(h.content, "encrypted (mode 5)");
                }
                assert!(h.validation().ends_with(&format!("{want_blocks} of {want_blocks} blocks")));
            }
        }
    }

    /// Every single-bit error in a checked block (format A: blocks 1 and 2,
    /// format B: the first block) is rejected; one in a later block only
    /// lowers the count of valid blocks.
    #[test]
    fn every_single_bit_error_is_rejected() {
        for format_b in [false, true] {
            for l in [59u8, 140] {
                let f = frame(format_b, l, 0x44, 0x03, &[0x7D, 0x11, 0x00, 0x00, 0x80, 0x01, 0x01, 0xDB]);
                let checked = if format_b { frame_len(l, true).min(128) } else { 12 + 18 };
                for bit in 0..f.len() * 8 {
                    let mut g = f.clone();
                    g[bit / 8] ^= 0x80 >> (bit % 8);
                    let h = parse(&g, format_b);
                    if bit / 8 < checked {
                        // The L byte changes the length: also then no message with the old fields.
                        assert!(h.is_none() || h.as_ref().is_some_and(|h| h.l != l), "format_b {format_b} L {l} bit {bit}");
                    } else {
                        let h = h.unwrap_or_else(|| panic!("format_b {format_b} L {l} bit {bit}"));
                        assert_eq!(h.blocks_ok + 1, h.blocks);
                    }
                }
            }
        }
    }

    #[test]
    fn identifier_never_in_full() {
        let f = frame(false, 59, 0x44, 0x07, &[0x72, 0x87, 0x65, 0x43, 0x21]);
        let h = parse(&f, false).expect("valid");
        let all = format!("{} {:?} {}", h.short_id(), h.fields(), h.validation());
        for full in ["12345678", "78563412", "345678", "5678"] {
            assert!(!all.contains(full), "{all}");
        }
        assert!(!format!("{h:?}").contains("5678"));
    }

    #[test]
    fn ci_and_security_mode_table() {
        let short = |ci: u8, cf_hi: u8| vec![ci, 0x11, 0x00, 0x00, cf_hi, 0x01, 0x01, 0xDB];
        let long = |ci: u8, cf_hi: u8| vec![ci, 1, 2, 3, 4, 5, 6, 7, 8, 0x11, 0x00, 0x00, cf_hi, 0x01];
        // 01 01 DB after the header: an energy record (DIF 01, VIF 01).
        assert_eq!(content(&short(0x7A, 0x00)), "clear");
        assert_eq!(content(&[0x7A, 0x11, 0x00, 0x00, 0x00]), "clear (not interpreted)");
        assert_eq!(content(&short(0x7A, 0x05)), "encrypted (mode 5)");
        assert_eq!(content(&short(0x7A, 0xC5)), "encrypted (mode 5)");
        assert_eq!(content(&long(0x72, 0x00)), "clear (not interpreted)");
        assert_eq!(content(&long(0x72, 0x07)), "encrypted (mode 7)");
        assert_eq!(content(&short(0x7D, 0x80)), "DLMS/COSEM (not decoded)");
        assert_eq!(content(&long(0x60, 0xC0)), "DLMS/COSEM (not decoded)");
        assert_eq!(content(&long(0x7C, 0x00)), "DLMS/COSEM (not decoded)");
        assert_eq!(content(&short(0x61, 0x00)), "DLMS/COSEM (not decoded)");
        // DLMS: never "encrypted" from the transport header alone (its ciphering is its own).
        assert_eq!(content(&short(0x7D, 0x05)), "DLMS/COSEM (not decoded)");
        assert_eq!(content(&long(0x60, 0x04)), "DLMS/COSEM (not decoded)");
        assert_eq!(content(&long(0x80, 0xC0)), "not decoded");
        assert_eq!(content(&long(0x80, 0x0A)), "encrypted (mode 10)");
        assert_eq!(content(&short(0x8A, 0x00)), "not decoded");
        assert_eq!(content(&[0x8E, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]), "not decoded");
        assert_eq!(content(&[0x8C, 0x20, 0x11, 0x7A]), "not decoded");
        assert_eq!(content(&[0x78, 0x00]), "clear (not interpreted)");
        assert_eq!(content(&[0x7A, 0x11]), "not decoded");
        for ci in [0x5A, 0x61, 0x65, 0x7A, 0x7D, 0x7F, 0x8A] {
            assert_eq!(tpl(ci), Tpl::Short);
        }
        for ci in [0x5B, 0x60, 0x64, 0x6C, 0x6D, 0x72, 0x7C, 0x7E, 0x80, 0x8B] {
            assert_eq!(tpl(ci), Tpl::Long);
        }
        for ci in [0x78, 0x8C, 0x8D, 0x8E, 0x8F, 0x86, 0x90] {
            assert_eq!(tpl(ci), Tpl::None);
        }
    }

    #[test]
    fn c_field_and_type_tables() {
        assert_eq!(c_words(0x44), "data from the meter");
        assert_eq!(c_words(0x43), "command to the meter");
        assert_eq!(c_words(0x53), "command to the meter");
        assert_eq!(c_words(0x40), "link reset");
        assert_eq!(c_words(0x06), "installation confirmed");
        assert_eq!(c_words(0x46), "installation request");
        assert_eq!(c_words(0x08), "reply from the meter");
        assert_eq!(c_words(0x00), "acknowledgement");
        assert_eq!(c_words(0xE3), "unknown function");
        assert_eq!(device_words(0x03), "gas");
        assert_eq!(device_words(0x07), "water");
        assert_eq!(device_words(0x31), "communication controller");
        assert_eq!(device_words(0x32), "unidirectional repeater");
        assert_eq!(device_words(0x33), "bidirectional repeater");
        assert_eq!(device_words(0x36), "RF converter (system side)");
        assert_eq!(device_words(0x37), "RF converter (meter side)");
        assert_eq!(device_words(0x5E), "type 5E");
        assert_eq!(frame_len(22, true), 23);
        assert_eq!(frame_len(25, false), 12 + 16 + 2);
        assert_eq!(frame_len(26, false), 12 + 17 + 4);
    }
}

#[cfg(test)]
mod content_tests {
    use super::*;

    fn all_ok(d: &[u8]) -> Content {
        read_content(d, &vec![true; d.len()])
    }

    /// Records after a short header in clear (CI 7A, status 0).
    fn rd(recs: &[u8]) -> Content {
        let mut d = vec![0x7A, 0x01, 0x00, 0x00, 0x00];
        d.extend(recs);
        all_ok(&d)
    }

    fn one(recs: &[u8]) -> (String, String) {
        let c = rd(recs);
        assert_eq!(c.readings.len(), 1, "{recs:02X?}: {c:?}");
        (c.readings[0].0.to_string(), c.readings[0].1.clone())
    }

    // ---- DLMS ciphering ----

    /// A DLMS content: header (short 7D or long 60), 01 01 DB, title,
    /// length of the rest, security byte, `rest` bytes after it.
    fn dlms(long: bool, title: usize, sc: u8, rest: usize) -> Vec<u8> {
        let mut d = if long { vec![0x60, 1, 2, 3, 4, 5, 6, 7, 8, 0x22, 0x00, 0x00, 0xC0] } else { vec![0x7D, 0x22, 0x00, 0x00, 0x80] };
        d.extend([0x01, 0x01, 0xDB, title as u8]);
        d.extend((0..title).map(|i| 0x40 + i as u8));
        d.push((rest + 1) as u8);
        d.push(sc);
        d.extend((0..rest).map(|i| (i * 37) as u8));
        d
    }

    const ENC: &str = "encrypted (DLMS ciphering)";
    const NOT: &str = "DLMS/COSEM (not decoded)";

    #[test]
    fn dlms_declared_ciphering() {
        for long in [false, true] {
            for title in [0, 8] {
                for sc in [0x30u8, 0x20, 0x21, 0x35] {
                    assert_eq!(all_ok(&dlms(long, title, sc, 29)).label, ENC, "long {long} title {title} sc {sc:02X}");
                }
                // Security byte without the encryption bit: never "encrypted", never "clear".
                for sc in [0x10u8, 0x00, 0x1F, 0xD0] {
                    assert_eq!(all_ok(&dlms(long, title, sc, 29)).label, NOT);
                }
            }
        }
        // Nothing after the security byte matters (it is never read).
        let mut d = dlms(false, 0, 0x30, 29);
        let n = d.len();
        let mut ok = vec![true; n];
        for b in &mut d[11..] {
            *b = 0xFF;
        }
        for o in &mut ok[11..] {
            *o = false;
        }
        assert_eq!(read_content(&d, &ok).label, ENC);
    }

    #[test]
    fn dlms_each_condition_failing_alone() {
        let base = dlms(false, 0, 0x30, 29);
        let at = 5; // after the short header
        let check = |d: &[u8], why: &str| assert_eq!(all_ok(d).label, NOT, "{why}");
        for (i, v) in [(at, 0x02u8), (at, 0x00), (at + 1, 0x00), (at + 1, 0x02), (at + 2, 0xDA), (at + 2, 0xD0), (at + 3, 4), (at + 3, 1), (at + 3, 9)] {
            let mut d = base.clone();
            d[i] = v;
            check(&d, &format!("byte {i} = {v:02X}"));
        }
        // Length one more, one less, three more than the bytes left.
        for delta in [1i32, -1, 3] {
            let mut d = base.clone();
            d[at + 4] = (d[at + 4] as i32 + delta) as u8;
            check(&d, &format!("length {delta:+}"));
        }
        // A length of 0x80 or more, even when it equals the bytes left.
        let d = dlms(false, 0, 0x30, 0x7F);
        assert_eq!(d[at + 4], 0x80);
        check(&d, "length 0x80");
        let d = dlms(false, 0, 0x30, 0x7E);
        assert_eq!(all_ok(&d).label, ENC);
        // A frame cut before the security byte.
        let mut d = base[..at + 4].to_vec();
        d.push(0);
        check(&d, "no security byte");
        // Not a DLMS CI: the same bytes say nothing.
        let mut d = base.clone();
        d[0] = 0x7A;
        assert_ne!(all_ok(&d).label, ENC);
        // Each byte used under an invalid CRC (title of 8: its bytes too).
        for title in [0, 8] {
            let d = dlms(false, title, 0x30, 29);
            for i in 0..at + 6 + title {
                let mut ok = vec![true; d.len()];
                ok[i] = false;
                assert_eq!(read_content(&d, &ok).label, NOT, "title {title} byte {i} invalid");
            }
        }
    }

    /// Format A: the declaration spread over blocks 2 and 3; block 3
    /// invalid: not "encrypted"; block 2 invalid: no message at all; a
    /// later block invalid: still "encrypted".
    #[test]
    fn dlms_over_blocks_two_and_three() {
        // Long header (13 bytes) + 01 01 DB: block 2 ends at the title length.
        let after = dlms(true, 0, 0x30, 40);
        let f = super::tests_frame(false, (9 + after.len()) as u8, 0x43, 0x31, &after);
        assert_eq!(parse(&f, false).expect("valid").content, ENC);
        // Block 3 starts at byte 12 + 16 + 2 of the frame.
        let b3 = 12 + 18;
        let mut g = f.clone();
        g[b3 + 3] ^= 0x01;
        let h = parse(&g, false).expect("blocks 1-2 valid");
        assert_eq!(h.content, NOT);
        let mut g = f.clone();
        g[12 + 5] ^= 0x01;
        assert!(parse(&g, false).is_none());
        let b4 = b3 + 18;
        let mut g = f.clone();
        g[b4 + 2] ^= 0x01;
        let h = parse(&g, false).expect("valid");
        assert_eq!((h.content.as_str(), h.blocks_ok + 1), (ENC, h.blocks));
    }

    // ---- Status byte ----

    #[test]
    fn status_table_all_values() {
        for s in 0u8..32 {
            let mut want: Vec<&str> = Vec::new();
            if s & 3 == 1 {
                want.push("application busy");
            }
            if s & 3 == 2 {
                want.push("application error");
            }
            if s & 3 == 3 {
                want.push("alarm");
            }
            if s & 4 != 0 {
                want.push("power low");
            }
            if s & 8 != 0 {
                want.push("permanent error");
            }
            if s & 16 != 0 {
                want.push("temporary error");
            }
            let want = (!want.is_empty()).then(|| want.join(", "));
            for hi in [0u8, 0x20, 0xE0] {
                assert_eq!(status_words(s | hi), want, "status {:02X}", s | hi);
                // Short header 7A and long header 72, any security mode.
                assert_eq!(all_ok(&[0x7A, 0x01, s | hi, 0x00, 0x05]).status, want);
                assert_eq!(all_ok(&[0x72, 1, 2, 3, 4, 5, 6, 7, 8, 0x01, s | hi, 0x00, 0x00]).status, want);
            }
        }
        // Frames to the meter (and DLMS, ELL, no header): never a status.
        for ci in [0x5A, 0x5B, 0x60, 0x61, 0x64, 0x65, 0x6C, 0x6D, 0x7C, 0x7D, 0x7E, 0x7F, 0x80, 0x8A, 0x8B, 0x8C, 0x8E, 0x78] {
            let mut d = vec![ci];
            d.extend([0x1F; 14]);
            assert_eq!(all_ok(&d).status, None, "CI {ci:02X}");
        }
        // The status byte under an invalid CRC: not shown.
        let d = [0x7A, 0x01, 0x04, 0x00, 0x05];
        assert_eq!(read_content(&d, &[true, true, false, true, true]).status, None);
    }

    // ---- Data records ----

    #[test]
    fn data_types() {
        // Integers 8/16/24/32/48/64 bits, signed, VIF 13 (10^-3 m³).
        assert_eq!(one(&[0x01, 0x13, 0x7B]).1, "0.123 m³");
        assert_eq!(one(&[0x01, 0x13, 0xFF]).1, "-0.001 m³");
        assert_eq!(one(&[0x02, 0x13, 0x39, 0x30]).1, "12.345 m³");
        assert_eq!(one(&[0x03, 0x13, 0x4E, 0x61, 0xBC]).1, "-4431.538 m³");
        assert_eq!(one(&[0x04, 0x13, 0x4E, 0x61, 0xBC, 0x00]).1, "12345.678 m³");
        assert_eq!(one(&[0x06, 0x13, 1, 0, 0, 0, 0, 1]).1, "1099511627.777 m³");
        assert_eq!(one(&[0x07, 0x13, 0xFE, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF]).1, "-0.002 m³");
        // 32-bit real.
        let x = 1234.0f32.to_le_bytes();
        assert_eq!(one(&[0x05, 0x13, x[0], x[1], x[2], x[3]]).1, "1.234 m³");
        // BCD 2/4/6/8/12 digits.
        assert_eq!(one(&[0x09, 0x13, 0x42]).1, "0.042 m³");
        assert_eq!(one(&[0x0A, 0x13, 0x78, 0x56]).1, "5.678 m³");
        assert_eq!(one(&[0x0B, 0x13, 0x78, 0x56, 0x34]).1, "345.678 m³");
        assert_eq!(one(&[0x0C, 0x13, 0x78, 0x56, 0x34, 0x12]).1, "12345.678 m³");
        assert_eq!(one(&[0x0E, 0x13, 0x90, 0x78, 0x56, 0x34, 0x12, 0x00]).1, "1234567.890 m³");
        // A non-decimal BCD digit: not interpreted (counted), the next record read.
        let c = rd(&[0x0A, 0x13, 0x7A, 0x56, 0x02, 0x65, 0xE6, 0x08]);
        assert_eq!((c.readings.len(), c.not_interpreted), (1, 1));
        assert_eq!(c.readings[0], ("external temperature", "22.78 °C".to_string()));
        // No data (DIF 0) and selection for readout (DIF 8): counted.
        let c = rd(&[0x00, 0x13, 0x08, 0x13, 0x01, 0x13, 0x05]);
        assert_eq!((c.readings.len(), c.not_interpreted), (1, 2));
        // Variable length: skipped by its length (text, BCD, binary), counted.
        let c = rd(&[0x0D, 0x13, 0x03, b'a', b'b', b'c', 0x0D, 0x13, 0xE2, 1, 2, 0x01, 0x13, 0x05]);
        assert_eq!((c.readings.len(), c.not_interpreted), (1, 2));
        assert_eq!(c.readings[0].1, "0.005 m³");
        // A reserved LVAR: the length is unknown, stop.
        let c = rd(&[0x01, 0x13, 0x05, 0x0D, 0x13, 0xFC, 0x01, 0x13, 0x05]);
        assert_eq!((c.readings.len(), c.not_interpreted), (1, 0));
    }

    #[test]
    fn vif_families() {
        let cases: &[(&[u8], &str, &str)] = &[
            (&[0x04, 0x03, 0x40, 0xE2, 0x01, 0x00], "energy", "123.456 kWh"),
            (&[0x04, 0x06, 0x40, 0xE2, 0x01, 0x00], "energy", "123456 kWh"),
            (&[0x04, 0x07, 0x40, 0xE2, 0x01, 0x00], "energy", "1234560 kWh"),
            (&[0x04, 0x0E, 0x40, 0xE2, 0x01, 0x00], "energy", "123456 MJ"),
            (&[0x04, 0x0B, 0x40, 0xE2, 0x01, 0x00], "energy", "123.456 MJ"),
            (&[0x04, 0x13, 0x40, 0xE2, 0x01, 0x00], "volume", "123.456 m³"),
            (&[0x04, 0x16, 0x40, 0xE2, 0x01, 0x00], "volume", "123456 m³"),
            (&[0x04, 0x10, 0x40, 0xE2, 0x01, 0x00], "volume", "0.123456 m³"),
            (&[0x04, 0x1B, 0x40, 0xE2, 0x01, 0x00], "mass", "123456 kg"),
            (&[0x02, 0x18, 0x39, 0x30], "mass", "12.345 kg"),
            (&[0x02, 0x20, 0x39, 0x30], "on time", "12345 seconds"),
            (&[0x02, 0x22, 0x01, 0x00], "on time", "1 hour"),
            (&[0x02, 0x25, 0x39, 0x30], "operating time", "12345 minutes"),
            (&[0x02, 0x27, 0x39, 0x30], "operating time", "12345 days"),
            (&[0x02, 0x2B, 0x39, 0x30], "power", "12.345 kW"),
            (&[0x02, 0x2E, 0x39, 0x30], "power", "12345 kW"),
            (&[0x02, 0x33, 0x39, 0x30], "power", "12.345 MJ/h"),
            (&[0x02, 0x3B, 0x7B, 0x00], "volume flow", "0.123 m³/h"),
            (&[0x02, 0x43, 0x7B, 0x00], "volume flow", "0.0123 m³/min"),
            (&[0x02, 0x4B, 0x7B, 0x00], "volume flow", "0.000123 m³/s"),
            (&[0x02, 0x50, 0x7B, 0x00], "mass flow", "0.123 kg/h"),
            (&[0x02, 0x59, 0xE6, 0x08], "flow temperature", "22.78 °C"),
            (&[0x02, 0x5E, 0xE6, 0x08], "return temperature", "227.8 °C"),
            (&[0x02, 0x61, 0x1A, 0xFF], "temperature difference", "-2.30 K"),
            (&[0x02, 0x64, 0xE6, 0x08], "external temperature", "2.278 °C"),
            (&[0x02, 0x65, 0x32, 0x00], "external temperature", "0.50 °C"),
            (&[0x02, 0x65, 0xCE, 0xFF], "external temperature", "-0.50 °C"),
            (&[0x02, 0x69, 0x1A, 0x04], "pressure", "10.50 bar"),
            // 2026-12-17: day 17, month 12, year 26 = 0b0011_010.
            (&[0x02, 0x6C, 0x51, 0x3C], "date", "2026-12-17"),
            (&[0x04, 0x6D, 0x23, 0x0E, 0x51, 0x3C], "date and time", "2026-12-17 14:35"),
            (&[0x02, 0x6C, 0x21, 0x01], "date", "2001-01-01"),
        ];
        for (b, name, v) in cases {
            assert_eq!(one(b), (name.to_string(), v.to_string()), "{b:02X?}");
        }
        // Not interpreted: HCA units, reserved, averaging/actuality, any VIF, manufacturer VIF.
        for vif in [0x6E, 0x6F, 0x70, 0x73, 0x77, 0x7B, 0x7E, 0x7F] {
            let c = rd(&[0x02, vif, 0x01, 0x00, 0x01, 0x13, 0x05]);
            assert_eq!((c.readings.len(), c.not_interpreted), (1, 1), "VIF {vif:02X}");
        }
        // Extension tables and VIFEs: skipped by their length.
        for vif in [&[0xFB, 0x1A][..], &[0xFD, 0x17], &[0xFF, 0x01], &[0x93, 0x3C], &[0x93, 0xFF, 0x00]] {
            let mut b = vec![0x02];
            b.extend(vif);
            b.extend([0x01, 0x00, 0x01, 0x13, 0x05]);
            let c = rd(&b);
            assert_eq!((c.readings.len(), c.not_interpreted), (1, 1), "VIF {vif:02X?}");
        }
        // Date fields with another data type: not interpreted.
        let c = rd(&[0x04, 0x6C, 0x51, 0x3C, 0, 0, 0x01, 0x13, 0x05]);
        assert_eq!((c.readings.len(), c.not_interpreted), (1, 1));
    }

    #[test]
    fn impossible_dates_stop() {
        for b in [
            &[0x02u8, 0x6C, 0x40, 0x3C][..], // day 0
            &[0x02, 0x6C, 0x51, 0x3D],       // month 13
            &[0x02, 0x6C, 0x5F, 0x32],       // 31 February
            &[0x04, 0x6D, 0x3C, 0x0E, 0x51, 0x3C], // minute 60
            &[0x04, 0x6D, 0x23, 0x18, 0x51, 0x3C], // hour 24
            &[0x04, 0x6D, 0xA3, 0x0E, 0x51, 0x3C], // marked invalid
        ] {
            let mut d = vec![0x01, 0x13, 0x05];
            d.extend(b);
            d.extend([0x01, 0x13, 0x06]);
            let c = rd(&d);
            assert_eq!((c.readings.len(), c.not_interpreted), (1, 0), "{b:02X?}");
            assert_eq!(c.readings[0].1, "0.005 m³");
        }
        // 29 February of a leap year is a date.
        assert_eq!(one(&[0x02, 0x6C, 0x9D, 0x32]).1, "2028-02-29");
    }

    #[test]
    fn qualifiers() {
        assert_eq!(one(&[0x42, 0x13, 0x01, 0x00]).1, "(storage 1) 0.001 m³");
        assert_eq!(one(&[0x84, 0x10, 0x13, 0x01, 0, 0, 0]).1, "(tariff 1) 0.001 m³");
        assert_eq!(one(&[0x84, 0x01, 0x13, 0x01, 0, 0, 0]).1, "(storage 2) 0.001 m³");
        assert_eq!(one(&[0xC4, 0x01, 0x13, 0x01, 0, 0, 0]).1, "(storage 3) 0.001 m³");
        assert_eq!(one(&[0x84, 0x40, 0x13, 0x01, 0, 0, 0]).1, "(subunit 1) 0.001 m³");
        // Two DIFEs: storage bits 5-8, tariff bits 2-3, subunit bit 1.
        assert_eq!(one(&[0xC4, 0x82, 0x71, 0x13, 0x01, 0, 0, 0]).1, "(storage 37, tariff 12, subunit 2) 0.001 m³");
        assert_eq!(one(&[0x12, 0x3B, 0xE8, 0x03]).1, "(maximum) 1.000 m³/h");
        assert_eq!(one(&[0x22, 0x3B, 0x05, 0x00]).1, "(minimum) 0.005 m³/h");
        assert_eq!(one(&[0x32, 0x3B, 0x05, 0x00]).1, "(during error) 0.005 m³/h");
        assert_eq!(one(&[0xD2, 0x10, 0x3B, 0x05, 0x00]).1, "(storage 1, tariff 1, maximum) 0.005 m³/h");
        // Ten DIFEs are allowed, an eleventh stops the reading.
        let mut ten = vec![0x01, 0x13, 0x05, 0x82];
        ten.extend([0x80; 9]);
        ten.extend([0x00, 0x13, 0x06, 0x00]);
        let c = rd(&ten);
        assert_eq!(c.readings.len(), 2, "{c:?}");
        let mut eleven = vec![0x01, 0x13, 0x05, 0x82];
        eleven.extend([0x80; 10]);
        eleven.extend([0x00, 0x13, 0x06, 0x00]);
        let c = rd(&eleven);
        assert_eq!((c.readings.len(), c.not_interpreted), (1, 0));
    }

    #[test]
    fn fillers_manufacturer_plain_text() {
        let c = rd(&[0x2F, 0x2F, 0x01, 0x13, 0x05, 0x2F, 0x02, 0x65, 0xE6, 0x08, 0x2F, 0x2F]);
        assert_eq!((c.readings.len(), c.not_interpreted), (2, 0));
        // Manufacturer data: to the end, counted once, nothing after it read.
        for m in [0x0F, 0x1F] {
            let c = rd(&[0x01, 0x13, 0x05, m, 0x01, 0x13, 0x06, 0x01, 0x13, 0x07]);
            assert_eq!((c.readings.len(), c.not_interpreted), (1, 1));
        }
        // Reserved special DIFs and the global readout request: stop, not counted.
        for m in [0x3F, 0x6F, 0x7F, 0x8F] {
            let c = rd(&[0x01, 0x13, 0x05, m, 0x01, 0x13, 0x06]);
            assert_eq!((c.readings.len(), c.not_interpreted), (1, 0), "{m:02X}");
        }
        // Plain-text VIF: its length byte and text skipped, the data too, the next record read.
        let c = rd(&[0x02, 0x7C, 0x03, b'x', b'y', b'z', 0x34, 0x12, 0x01, 0x13, 0x05]);
        assert_eq!((c.readings.len(), c.not_interpreted), (1, 1));
        assert_eq!(c.readings[0].1, "0.005 m³");
        let c = rd(&[0x02, 0xFC, 0x02, b'x', b'y', 0x74, 0x34, 0x12, 0x01, 0x13, 0x05]);
        assert_eq!((c.readings.len(), c.not_interpreted), (1, 1));
    }

    #[test]
    fn truncated_records_stop() {
        // The second record runs past the end: nothing for it.
        let c = rd(&[0x02, 0x65, 0xE6, 0x08, 0x04, 0x13, 0x01, 0x02]);
        assert_eq!(c.readings, vec![("external temperature", "22.78 °C".to_string())]);
        assert_eq!(c.not_interpreted, 0);
        // Cut in the DIFE, the VIF, the VIFE, the plain text, the LVAR.
        for tail in [&[0x84u8][..], &[0x04], &[0x04, 0x93], &[0x02, 0x7C, 0x05, b'a'], &[0x0D, 0x13], &[0x0D, 0x13, 0x05, 1]] {
            let mut d = vec![0x01, 0x13, 0x05];
            d.extend(tail);
            let c = rd(&d);
            assert_eq!((c.readings.len(), c.not_interpreted), (1, 0), "{tail:02X?}");
        }
        // Nothing read at all: the label stays "clear (not interpreted)".
        let c = rd(&[0x04, 0x13, 0x01]);
        assert_eq!((c.label.as_str(), c.readings.len()), ("clear (not interpreted)", 0));
        assert_eq!(rd(&[0x01, 0x13, 0x05]).label, "clear");
    }

    #[test]
    fn identifiers_never_shown() {
        // Fabrication number, enhanced identification, bus address (and with a VIFE).
        let recs = [
            0x0C, 0x78, 0x44, 0x33, 0x22, 0x11, // 11223344
            0x0C, 0x79, 0x88, 0x77, 0x66, 0x55, // 55667788
            0x01, 0x7A, 0x99, //
            0x0C, 0xF8, 0x00, 0x55, 0x33, 0x22, 0x11, // 11223355
            0x04, 0x78, 0x44, 0x33, 0x22, 0x11, // binary
            0x01, 0x13, 0x05,
        ];
        let c = rd(&recs);
        assert_eq!((c.readings.len(), c.not_interpreted), (1, 5));
        let all = format!("{c:?}");
        for s in ["11223344", "11223355", "55667788", "1122", "2233", "3344", "5566", "6677", "7788", "287454020"] {
            assert!(!all.contains(s), "{s} in {all}");
        }
    }

    #[test]
    fn more_than_eight_readings() {
        let mut recs = Vec::new();
        for k in 0..11u8 {
            recs.extend([0x01, 0x13, k]);
        }
        let c = rd(&recs);
        assert_eq!((c.readings.len(), c.more), (8, 3));
        let mut l = Link {
            l: 30,
            c: 0x44,
            manufacturer: "ABC".into(),
            id_tail: "78".into(),
            version: 1,
            device: 7,
            ci: 0x7A,
            content: c.label.clone(),
            status: Some("power low".into()),
            readings: c.readings.clone(),
            more: c.more,
            not_interpreted: 2,
            format_b: true,
            blocks_ok: 1,
            blocks: 1,
        };
        let f = l.fields();
        let keys: Vec<&str> = f.iter().map(|(k, _)| *k).collect();
        assert_eq!(&keys[..3], &["device", "status", "manufacturer"]);
        assert_eq!(f[f.len() - 2], ("more", "3 readings".to_string()));
        assert_eq!(f[f.len() - 1], ("not interpreted", "2 records".to_string()));
        l.not_interpreted = 1;
        l.more = 1;
        let f = l.fields();
        assert_eq!(f[f.len() - 2], ("more", "1 reading".to_string()));
        assert_eq!(f[f.len() - 1], ("not interpreted", "1 record".to_string()));
    }

    /// Readings only when every block of the frame is valid; 0x72 and 0x78 too.
    #[test]
    fn readings_only_with_every_block_valid() {
        let mut after = vec![0x7A, 0x01, 0x04, 0x00, 0x00];
        for k in 0..12u8 {
            after.extend([0x01, 0x13, k]);
        }
        for format_b in [false, true] {
            let f = super::tests_frame(format_b, (9 + after.len() + if format_b { 2 } else { 0 }) as u8, 0x44, 0x07, &after);
            let h = parse(&f, format_b).expect("valid");
            assert_eq!((h.content.as_str(), h.readings.len(), h.more, h.status.as_deref()), ("clear", 8, 4, Some("power low")));
            if !format_b {
                // The last block damaged: header and status, no readings.
                let mut g = f.clone();
                let n = g.len();
                g[n - 3] ^= 0x10;
                let h = parse(&g, false).expect("blocks 1-2 valid");
                assert_eq!((h.content.as_str(), h.readings.len(), h.more, h.status.as_deref()), ("clear (not interpreted)", 0, 0, Some("power low")));
                assert!(!h.fields().iter().any(|(k, _)| is_reading(k) || *k == "more" || *k == "not interpreted"));
            }
        }
        // Long header in clear, and no header (0x78).
        let mut d = vec![0x72, 1, 2, 3, 4, 5, 6, 7, 8, 0x01, 0x00, 0x00, 0x00];
        d.extend([0x01, 0x13, 0x05]);
        assert_eq!(all_ok(&d).readings.len(), 1);
        assert_eq!(all_ok(&[0x78, 0x01, 0x13, 0x05]).readings.len(), 1);
        assert_eq!(all_ok(&[0x78, 0x01, 0x13, 0x05]).label, "clear");
        // Encrypted: never read.
        assert!(all_ok(&[0x7A, 0x01, 0x00, 0x00, 0x05, 0x01, 0x13, 0x05]).readings.is_empty());
        assert!(all_ok(&[0x72, 1, 2, 3, 4, 5, 6, 7, 8, 0x01, 0x00, 0x00, 0x07, 0x01, 0x13, 0x05]).readings.is_empty());
    }

    /// 100 000 random contents (and random validity): no panic, no reading
    /// without every byte valid, never more than eight readings.
    #[test]
    fn random_bytes_never_panic() {
        let mut s: u64 = 0x1234_5678_9ABC_DEF1;
        let mut next = || {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            s
        };
        let cis = [0x7A, 0x72, 0x78, 0x7D, 0x7C, 0x60, 0x61, 0x80, 0x8C];
        for _ in 0..100_000 {
            let n = (next() % 140) as usize;
            let mut d: Vec<u8> = (0..n).map(|_| next() as u8).collect();
            if n > 0 && next() % 4 != 0 {
                d[0] = cis[(next() % cis.len() as u64) as usize];
            }
            if n > 4 && d[0] == 0x7A && next() & 1 == 0 {
                d[4] = 0;
            }
            let ok: Vec<bool> = if next() % 3 == 0 { (0..n).map(|_| next() % 50 != 0).collect() } else { vec![true; n] };
            let c = read_content(&d, &ok);
            assert!(c.readings.len() <= MAX_READINGS);
            if !ok.iter().all(|&x| x) {
                assert!(c.readings.is_empty());
            }
            let _ = records(&d);
        }
        // And whole frames through parse, any length, any format.
        for _ in 0..20_000 {
            let n = (next() % 300) as usize;
            let d: Vec<u8> = (0..n).map(|_| next() as u8).collect();
            let _ = parse(&d, next() & 1 == 0);
        }
    }
}

/// The frame builder of the link-layer tests, for the content tests.
#[cfg(test)]
fn tests_frame(format_b: bool, l: u8, c: u8, device: u8, after: &[u8]) -> Vec<u8> {
    let m: u16 = (1 << 10) | (2 << 5) | 3; // "ABC"
    let mut body = vec![l, c, m as u8, (m >> 8) as u8, 0x78, 0x56, 0x34, 0x12, 33, device];
    let mut payload = after.to_vec();
    if format_b {
        let total = frame_len(l, true);
        payload.resize(total - 12 - if total > 128 { 2 } else { 0 }, 0x2F);
        let first = total.min(128) - 2;
        body.extend(&payload[..first - 10]);
        let c1 = crc(&body);
        body.extend(c1.to_be_bytes());
        if total > 128 {
            let mut b3 = payload[first - 10..].to_vec();
            let c3 = crc(&b3);
            b3.extend(c3.to_be_bytes());
            body.extend(b3);
        }
        body
    } else {
        payload.resize(l as usize - 9, 0x2F);
        let c1 = crc(&body);
        body.extend(c1.to_be_bytes());
        for chunk in payload.chunks(16) {
            body.extend(chunk);
            body.extend(crc(chunk).to_be_bytes());
        }
        body
    }
}
