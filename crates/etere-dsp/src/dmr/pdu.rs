//! DMR protocol data units: link control, CSBK, PI header, data header and
//! data packets (ETSI TS 102 361-2 clause 7, TS 102 361-3 clause 9).
//!
//! Only fields received with a valid checksum reach these parsers.

/// Full link control (9 octets): TS 102 361-2 clause 7.1.1 (group voice
/// FLCO 0, unit-to-unit FLCO 3), service options clause 7.2.1.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Lc {
    pub protect: bool,
    pub flco: u8,
    pub fid: u8,
    pub service_options: u8,
    pub target: u32,
    pub source: u32,
}

impl Lc {
    pub fn parse(b: &[u8; 9]) -> Lc {
        Lc {
            protect: b[0] & 0x80 != 0,
            flco: b[0] & 0x3F,
            fid: b[1],
            service_options: b[2],
            target: u24(&b[3..6]),
            source: u24(&b[6..9]),
        }
    }

    pub fn bytes(&self) -> [u8; 9] {
        let mut b = [0u8; 9];
        b[0] = (self.protect as u8) << 7 | (self.flco & 0x3F);
        b[1] = self.fid;
        b[2] = self.service_options;
        b[3..6].copy_from_slice(&self.target.to_be_bytes()[1..]);
        b[6..9].copy_from_slice(&self.source.to_be_bytes()[1..]);
        b
    }

    /// Voice call LC: group (0) or unit to unit (3).
    pub fn is_voice(&self) -> bool {
        !self.protect && matches!(self.flco, 0 | 3)
    }

    pub fn is_group(&self) -> bool {
        self.flco == 0
    }

    pub fn emergency(&self) -> bool {
        self.service_options & 0x80 != 0
    }

    /// The privacy service option (bit 6).
    pub fn privacy(&self) -> bool {
        self.service_options & 0x40 != 0
    }

    pub fn broadcast(&self) -> bool {
        self.service_options & 0x08 != 0
    }

    pub fn priority(&self) -> u8 {
        self.service_options & 0x03
    }
}

pub fn u24(b: &[u8]) -> u32 {
    (b[0] as u32) << 16 | (b[1] as u32) << 8 | b[2] as u32
}

/// Privacy Indicator header (12 octets, CRC mask 0x6969). Field layout as
/// used on air by the common privacy schemes and published by the open
/// decoders: algorithm octet 0, key id octet 2, message indicator octets
/// 3..6, destination octets 7..9.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PiHeader {
    pub algorithm: u8,
    pub key_id: u8,
    pub destination: u32,
}

impl PiHeader {
    pub fn parse(b: &[u8; 12]) -> PiHeader {
        PiHeader { algorithm: b[0], key_id: b[2], destination: u24(&b[7..10]) }
    }
}

/// Control signalling block (12 octets, CRC mask 0xA5A5): TS 102 361-2
/// clause 7.1.2 (standard opcodes, FID 0).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Csbk {
    pub last_block: bool,
    pub opcode: u8,
    pub fid: u8,
    pub data: [u8; 8],
}

/// What a standard CSBK says (FID 0 only; others are left as numbers).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CsbkKind {
    /// Opcode 61: data or CSBK follows; `group` addressing; blocks to follow.
    Preamble { data: bool, group: bool, blocks: u8, target: u32, source: u32 },
    /// Opcode 4: unit-to-unit voice service request.
    UnitVoiceRequest { target: u32, source: u32 },
    /// Opcode 5: unit-to-unit voice answer response.
    UnitVoiceAnswer { target: u32, source: u32 },
    /// Opcode 38: negative acknowledge, reason code.
    Nack { reason: u8, target: u32, source: u32 },
    /// Opcode 56: BS outbound activation.
    BsActivation { bs: u32, source: u32 },
    /// Opcode 7: channel timing.
    ChannelTiming,
    Other,
}

impl Csbk {
    pub fn parse(b: &[u8; 12]) -> Csbk {
        let mut data = [0u8; 8];
        data.copy_from_slice(&b[2..10]);
        Csbk { last_block: b[0] & 0x80 != 0, opcode: b[0] & 0x3F, fid: b[1], data }
    }

    pub fn kind(&self) -> CsbkKind {
        if self.fid != 0 {
            return CsbkKind::Other;
        }
        let d = &self.data;
        let (a, b) = (u24(&d[2..5]), u24(&d[5..8]));
        match self.opcode {
            61 => CsbkKind::Preamble { data: d[0] & 0x80 != 0, group: d[0] & 0x40 != 0, blocks: d[1], target: a, source: b },
            4 => CsbkKind::UnitVoiceRequest { target: a, source: b },
            5 => CsbkKind::UnitVoiceAnswer { target: a, source: b },
            38 => CsbkKind::Nack { reason: d[1], target: a, source: b },
            56 => CsbkKind::BsActivation { bs: a, source: b },
            7 => CsbkKind::ChannelTiming,
            _ => CsbkKind::Other,
        }
    }
}

/// Data packet format of a data header (TS 102 361-1 clause 9.3.17).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Dpf {
    Udt,
    Response,
    Unconfirmed,
    Confirmed,
    ShortDefined,
    ShortRaw,
    Proprietary,
    Other(u8),
}

/// Data header (12 octets, CRC mask 0xCCCC): TS 102 361-1 clause 9.2.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DataHeader {
    pub group: bool,
    pub response_requested: bool,
    pub dpf: Dpf,
    pub sap: u8,
    pub destination: u32,
    pub source: u32,
    /// Data blocks that follow the header.
    pub blocks: u8,
    /// Pad octets (unconfirmed/confirmed) at the end of the user data.
    pub pad_octets: u8,
    /// Bit padding (short data) at the end of the user data.
    pub pad_bits: u8,
    /// Defined data format (short data defined).
    pub dd_format: Option<u8>,
    /// Full message flag / last fragment.
    pub full: bool,
}

impl DataHeader {
    pub fn parse(b: &[u8; 12]) -> DataHeader {
        let dpf = match b[0] & 0x0F {
            0 => Dpf::Udt,
            1 => Dpf::Response,
            2 => Dpf::Unconfirmed,
            3 => Dpf::Confirmed,
            13 => Dpf::ShortDefined,
            14 => Dpf::ShortRaw,
            15 => Dpf::Proprietary,
            n => Dpf::Other(n),
        };
        let mut h = DataHeader {
            group: b[0] & 0x80 != 0,
            response_requested: b[0] & 0x40 != 0,
            dpf,
            sap: b[1] >> 4,
            destination: u24(&b[2..5]),
            source: u24(&b[5..8]),
            blocks: 0,
            pad_octets: 0,
            pad_bits: 0,
            dd_format: None,
            full: true,
        };
        match dpf {
            Dpf::Unconfirmed | Dpf::Confirmed => {
                h.pad_octets = (b[0] & 0x10) | (b[1] & 0x0F);
                h.blocks = b[8] & 0x7F;
                h.full = b[8] & 0x80 != 0;
            }
            Dpf::ShortDefined | Dpf::ShortRaw => {
                h.blocks = (b[0] & 0x30) | (b[1] & 0x0F);
                h.pad_bits = b[9];
                h.full = b[8] & 0x01 != 0;
                if dpf == Dpf::ShortDefined {
                    h.dd_format = Some(b[8] >> 2);
                }
            }
            Dpf::Response => {
                h.blocks = b[8] & 0x7F;
            }
            _ => {}
        }
        h
    }
}

/// Text of a short data message in a defined text format (TS 102 361-3
/// clause 9.2.?: 2 = 7-bit, 3 = ISO 8-bit, 0x10 UTF-8, 0x11..0x13 UTF-16
/// (BE assumed for 0x11, LE for 0x13)). Returns `None` for binary and BCD
/// or when the decoded text is not printable.
pub fn defined_text(format: u8, d: &[u8]) -> Option<String> {
    let s: String = match format {
        2 => {
            let mut bits = Vec::new();
            super::fec::bytes_to_bits(d, &mut bits);
            bits.as_chunks::<7>().0.iter().map(|c| super::fec::bits_value(c) as u8 as char).collect()
        }
        3..=0x0F => d.iter().map(|&c| c as char).collect(),
        0x10 => String::from_utf8(d.to_vec()).ok()?,
        0x11 | 0x12 => utf16(d, false)?,
        0x13 => utf16(d, true)?,
        _ => return None,
    };
    printable(s)
}

fn utf16(d: &[u8], le: bool) -> Option<String> {
    let units: Vec<u16> = d.as_chunks::<2>().0.iter().map(|&c| if le { u16::from_le_bytes(c) } else { u16::from_be_bytes(c) }).collect();
    String::from_utf16(&units).ok()
}

fn printable(s: String) -> Option<String> {
    let s = s.trim_end_matches('\0').to_string();
    (!s.is_empty() && s.chars().all(|c| !c.is_control() || c == '\n' || c == '\r')).then_some(s)
}

/// Text of an IPv4/UDP packet to the text messaging port 4007 (the common
/// text messaging service: a 2-octet length, a header of 3 octets plus the
/// address-length-dependent part, then UTF-16LE). Conservative: only a fully
/// printable result is returned.
pub fn ip_text(d: &[u8]) -> Option<String> {
    if d.len() < 28 || d[0] >> 4 != 4 || d[9] != 17 {
        return None;
    }
    let ihl = (d[0] & 0x0F) as usize * 4;
    let udp = d.get(ihl..)?;
    if udp.len() < 8 || u16::from_be_bytes([udp[2], udp[3]]) != 4007 {
        return None;
    }
    let p = &udp[8..];
    // Length (2), then header octet; the text starts after the header,
    // whose length depends on its flags: try the usual offsets.
    for off in [5usize, 6, 7, 8, 9, 10] {
        if p.len() > off + 2 {
            if let Some(s) = utf16(&p[off..p.len() - (p.len() - off) % 2], true).and_then(printable) {
                if s.chars().count() >= 2 {
                    return Some(s);
                }
            }
        }
    }
    None
}

/// Talker alias assembly (FLCO 4 header, 5..7 blocks): TS 102 361-2 clause
/// 7.2.18. Format 0 = 7-bit, 1 = ISO 8-bit, 2 = UTF-8, 3 = UTF-16BE; length
/// in characters.
#[derive(Clone, Debug, Default)]
pub struct TalkerAlias {
    header: Option<[u8; 7]>,
    blocks: [Option<[u8; 7]>; 3],
}

impl TalkerAlias {
    /// Takes an LC with FLCO 4..7; returns the alias when complete.
    pub fn push(&mut self, lc: &[u8; 9]) -> Option<String> {
        let flco = lc[0] & 0x3F;
        let mut p = [0u8; 7];
        p.copy_from_slice(&lc[2..9]);
        match flco {
            4 => {
                self.header = Some(p);
                self.blocks = [None; 3];
            }
            5..=7 => self.blocks[(flco - 5) as usize] = Some(p),
            _ => return None,
        }
        let h = self.header?;
        let format = h[0] >> 6;
        let len = ((h[0] >> 1) & 0x1F) as usize;
        let need_bits = match format {
            0 => len * 7,
            3 => len * 16,
            _ => len * 8,
        };
        let mut bits = Vec::new();
        if format == 0 {
            bits.push(h[0] & 1);
        }
        super::fec::bytes_to_bits(&h[1..], &mut bits);
        for b in &self.blocks {
            if bits.len() >= need_bits {
                break;
            }
            super::fec::bytes_to_bits(b.as_ref()?, &mut bits);
        }
        if bits.len() < need_bits || len == 0 {
            return None;
        }
        let bits = &bits[..need_bits];
        let s = match format {
            0 => bits.as_chunks::<7>().0.iter().map(|c| super::fec::bits_value(c) as u8 as char).collect(),
            1 => super::fec::bits_to_bytes(bits).iter().map(|&c| c as char).collect(),
            2 => String::from_utf8_lossy(&super::fec::bits_to_bytes(bits)).into_owned(),
            _ => utf16(&super::fec::bits_to_bytes(bits), false)?,
        };
        self.header = None;
        printable(s)
    }
}

/// GPS information LC (FLCO 8): TS 102 361-2 clause 7.2.16: position error
/// (3 bits), longitude (25 bits, 360/2^25 degrees), latitude (24 bits,
/// 180/2^24 degrees), two's complement.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Gps {
    pub position_error: u8,
    pub latitude: f64,
    pub longitude: f64,
}

impl Gps {
    pub fn parse(lc: &[u8; 9]) -> Option<Gps> {
        if lc[0] & 0x3F != 8 {
            return None;
        }
        let v = lc[2..9].iter().fold(0u64, |a, &b| a << 8 | b as u64); // 56 bits
        let err = ((v >> 49) & 7) as u8;
        let lon = ((v >> 24) & 0x1FF_FFFF) as i64;
        let lat = (v & 0xFF_FFFF) as i64;
        let lon = if lon & 0x100_0000 != 0 { lon - (1 << 25) } else { lon };
        let lat = if lat & 0x80_0000 != 0 { lat - (1 << 24) } else { lat };
        let g = Gps { position_error: err, longitude: lon as f64 * 360.0 / (1u64 << 25) as f64, latitude: lat as f64 * 180.0 / (1u64 << 24) as f64 };
        (g.latitude.abs() <= 90.0 && g.longitude.abs() <= 180.0).then_some(g)
    }
}
