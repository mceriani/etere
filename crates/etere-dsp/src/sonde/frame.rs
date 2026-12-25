//! RS41 frame: de-whitening, Reed-Solomon correction, blocks and their CRC,
//! decoded content. Layout facts: see the module documentation in
//! `sonde/mod.rs`.

use super::rs;

/// Bytes of a regular frame and of an extended one (frame type 0xF0).
pub const FRAME_LEN: usize = 320;
pub const FRAME_LEN_EXT: usize = 518;
/// Header bytes after de-whitening.
pub const HEADER: [u8; 8] = [0x86, 0x35, 0xF4, 0x40, 0x93, 0xDF, 0x1A, 0x60];
/// Offset of the 48 parity bytes, of the frame type byte, of the first block.
pub const PARITY_POS: usize = 8;
pub const TYPE_POS: usize = 0x38;
pub const BLOCKS_POS: usize = 0x39;
/// Message bytes per codeword in a regular / extended frame.
const MSG_REG: usize = (FRAME_LEN - TYPE_POS) / 2;
const MSG_EXT: usize = (FRAME_LEN_EXT - TYPE_POS) / 2;

/// 64-byte whitening mask (XOR, repeated over the frame).
pub const MASK: [u8; 64] = [
    0x96, 0x83, 0x3E, 0x51, 0xB1, 0x49, 0x08, 0x98, 0x32, 0x05, 0x59, 0x0E, 0xF9, 0x44, 0xC6, 0x26, 0x21, 0x60, 0xC2, 0xEA, 0x79, 0x5D, 0x6D, 0xA1, 0x54, 0x69, 0x47,
    0x0C, 0xDC, 0xE8, 0x5C, 0xF1, 0xF7, 0x76, 0x82, 0x7F, 0x07, 0x99, 0xA2, 0x2C, 0x93, 0x7C, 0x30, 0x63, 0xF5, 0x10, 0x2E, 0x61, 0xD0, 0xBC, 0xB4, 0xB6, 0x06, 0xAA,
    0xF4, 0x23, 0x78, 0x6E, 0x3B, 0xAE, 0xBF, 0x7B, 0x4C, 0xC1,
];

/// Block identifiers.
pub const ID_STATUS: u8 = 0x79;
pub const ID_MEAS: u8 = 0x7A;
pub const ID_GPSPOS: u8 = 0x7B;
pub const ID_GPSINFO: u8 = 0x7C;
pub const ID_GPSRAW: u8 = 0x7D;
pub const ID_EMPTY: u8 = 0x76;
pub const ID_XDATA: u8 = 0x7E;
pub const ID_MEASSHORT: u8 = 0x7F;
pub const ID_CRYPT: u8 = 0x80;

/// Data length of the blocks whose length is fixed (None: variable).
pub fn block_len(id: u8) -> Option<Option<usize>> {
    match id {
        ID_STATUS => Some(Some(0x28)),
        ID_MEAS => Some(Some(0x2A)),
        ID_GPSPOS => Some(Some(0x15)),
        ID_GPSINFO => Some(Some(0x1E)),
        ID_GPSRAW => Some(Some(0x59)),
        ID_MEASSHORT => Some(Some(0x1B)),
        ID_CRYPT => Some(Some(0xA7)),
        ID_EMPTY | ID_XDATA => Some(None),
        _ => None,
    }
}

/// Italian name of a block.
pub fn block_name(id: u8) -> &'static str {
    match id {
        ID_STATUS => "status",
        ID_MEAS => "measurements",
        ID_GPSPOS => "position",
        ID_GPSINFO => "GPS info",
        ID_GPSRAW => "GPS raw",
        ID_EMPTY => "padding",
        ID_XDATA => "extra data",
        ID_MEASSHORT => "short measurements",
        ID_CRYPT => "encrypted",
        _ => "unknown",
    }
}

/// CRC-16/CCITT-FALSE (poly 0x1021, init 0xFFFF, no reflection).
pub fn crc16(data: &[u8]) -> u16 {
    let mut c: u16 = 0xFFFF;
    for &b in data {
        c ^= (b as u16) << 8;
        for _ in 0..8 {
            c = if c & 0x8000 != 0 { (c << 1) ^ 0x1021 } else { c << 1 };
        }
    }
    c
}

/// XOR with the whitening mask (its own inverse).
pub fn whiten(frame: &mut [u8]) {
    for (i, b) in frame.iter_mut().enumerate() {
        *b ^= MASK[i % 64];
    }
}

/// How a block was verified.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Check {
    /// CRC valid on the received bytes.
    Crc,
    /// CRC valid after Reed-Solomon changed this many bytes of the block.
    Corrected(u32),
}

impl Check {
    pub fn text(self) -> String {
        match self {
            Check::Crc => "valid CRC".into(),
            Check::Corrected(n) => format!("corrected by Reed-Solomon, {n} bytes"),
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct Block {
    pub id: u8,
    /// Offset of the data in the frame.
    pub pos: usize,
    pub len: usize,
    /// None: CRC wrong (content not used).
    pub check: Option<Check>,
}

/// Outcome of the Reed-Solomon decoding of one codeword.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RsOutcome {
    Clean,
    Corrected(u32),
    Failed,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Status {
    pub frame_no: u16,
    pub serial: String,
    pub battery_v: f32,
    pub flags: u16,
    pub crypto_mode: u8,
    pub calib_index: u8,
    pub calib_max: u8,
    pub calib_bytes: [u8; 16],
}

#[derive(Clone, Debug, PartialEq)]
pub struct Position {
    pub lat_deg: f64,
    pub lon_deg: f64,
    pub alt_m: f64,
    /// Vertical speed (m/s, positive up).
    pub climb_ms: f64,
    /// Horizontal speed (km/h) and direction (degrees from north, clockwise).
    pub speed_kmh: f64,
    pub heading_deg: f64,
    pub sats: u8,
}

/// Raw PTU measurements of block 0x7A (24-bit counts) and the pressure
/// sensor temperature (°C).
#[derive(Clone, Debug, PartialEq)]
pub struct Meas {
    pub values: [u32; 12],
    pub pressure_temp_c: f32,
}

/// One frame, decoded as far as the checks allow.
#[derive(Clone, Debug, PartialEq)]
pub struct Decoded {
    pub bytes: Vec<u8>,
    pub len: usize,
    pub header_bit_errors: u32,
    pub rs: [RsOutcome; 2],
    pub blocks: Vec<Block>,
    /// Every block from the first to the end of the frame read in sequence
    /// with a valid CRC.
    pub all_valid: bool,
    /// Same on the received bytes, before Reed-Solomon.
    pub all_valid_raw: bool,
    /// Blocks with a valid CRC on the received bytes (no correction).
    pub valid_raw: u32,
    pub status: Option<Status>,
    pub position: Option<Position>,
    pub meas: Option<Meas>,
    /// A block declared encrypted (0x80) with a valid CRC: label only.
    pub encrypted: bool,
}

impl Decoded {
    pub fn valid_blocks(&self) -> usize {
        self.blocks.iter().filter(|b| b.check.is_some()).count()
    }
    pub fn corrected(&self) -> bool {
        self.rs.iter().any(|r| matches!(r, RsOutcome::Corrected(_)))
    }
}

/// Blocks read in sequence from `BLOCKS_POS` to `len`. An unknown id or a
/// length that does not match the id ends the walk (the rest is unknown).
fn walk(f: &[u8], len: usize, out: &mut Vec<(u8, usize, usize, bool)>) -> bool {
    out.clear();
    let mut i = BLOCKS_POS;
    while i + 4 <= len {
        let (id, n) = (f[i], f[i + 1] as usize);
        match block_len(id) {
            Some(Some(l)) if l == n => {}
            Some(None) if n > 0 => {}
            _ => return false,
        }
        if i + 2 + n + 2 > len {
            return false;
        }
        let d = &f[i + 2..i + 2 + n];
        let ok = crc16(d) == u16::from_le_bytes([f[i + 2 + n], f[i + 3 + n]]);
        out.push((id, i + 2, n, ok));
        i += 4 + n;
    }
    i == len
}

/// Codeword `k` (0 or 1) of a frame of `len` bytes, by degree.
fn codeword(f: &[u8], len: usize, k: usize, cw: &mut Vec<u8>) {
    let msg = if len == FRAME_LEN { MSG_REG } else { MSG_EXT };
    cw.clear();
    cw.extend_from_slice(&f[PARITY_POS + rs::NROOTS * k..PARITY_POS + rs::NROOTS * (k + 1)]);
    for i in 0..msg {
        let p = TYPE_POS + 2 * i + k;
        cw.push(if p < len { f[p] } else { 0 });
    }
}

/// Frame byte of codeword `k` at degree `d`.
fn frame_pos(k: usize, d: usize) -> usize {
    if d < rs::NROOTS {
        PARITY_POS + rs::NROOTS * k + d
    } else {
        TYPE_POS + 2 * (d - rs::NROOTS) + k
    }
}

/// Whether the frame type byte asks for an extended frame (nearer 0xF0
/// than 0x0F).
pub fn looks_extended(type_byte: u8) -> bool {
    (type_byte ^ 0xF0).count_ones() < (type_byte ^ 0x0F).count_ones()
}

/// Decodes de-whitened frame bytes (`raw.len()` >= `len`). `len` is
/// FRAME_LEN or FRAME_LEN_EXT.
pub fn decode(raw: &[u8], len: usize) -> Decoded {
    decode_with_erasures(raw, len, &[], &[])
}

/// As [`decode`]; a codeword that plain decoding cannot correct is tried
/// again with the `e` least reliable bytes erased, for each `e` in
/// `erasures` (`rel`: reliability per frame byte, larger = surer).
pub fn decode_with_erasures(raw: &[u8], len: usize, rel: &[f32], erasures: &[usize]) -> Decoded {
    let mut f = raw[..len].to_vec();
    let header_bit_errors = f[..8].iter().zip(HEADER).map(|(a, b)| (a ^ b).count_ones()).sum();
    let mut walked = Vec::new();
    let all_valid_raw = walk(&f, len, &mut walked) && walked.iter().all(|b| b.3);
    let raw_ok: Vec<(u8, usize, usize)> = walked.iter().filter(|b| b.3).map(|b| (b.0, b.1, b.2)).collect();
    // Reed-Solomon on both codewords.
    let mut cw = Vec::with_capacity(255);
    let mut fixed = Vec::new();
    let mut changed = vec![false; len];
    let mut out = [RsOutcome::Failed; 2];
    for (k, o) in out.iter_mut().enumerate() {
        codeword(&f, len, k, &mut cw);
        let mut res = rs::decode(&mut cw, &[], &mut fixed);
        if res.is_none() && rel.len() >= len {
            // Degrees ordered from the least reliable byte.
            let mut order: Vec<usize> = (0..cw.len()).filter(|&d| frame_pos(k, d) < len).collect();
            order.sort_by(|&a, &b| rel[frame_pos(k, a)].total_cmp(&rel[frame_pos(k, b)]));
            for &e in erasures {
                if e > order.len() {
                    break;
                }
                res = rs::decode(&mut cw, &order[..e], &mut fixed);
                if res.is_some() {
                    break;
                }
            }
        }
        *o = match res {
            Some(0) => RsOutcome::Clean,
            Some(n) => {
                for &d in &fixed {
                    let p = frame_pos(k, d);
                    if p < len {
                        f[p] = cw[d];
                        changed[p] = true;
                    }
                }
                RsOutcome::Corrected(n as u32)
            }
            None => RsOutcome::Failed,
        };
    }
    let complete = walk(&f, len, &mut walked);
    let all_valid = complete && walked.iter().all(|b| b.3);
    let mut blocks = Vec::new();
    for &(id, pos, n, ok) in &walked {
        let check = if ok {
            let c = changed[pos - 2..pos + n + 2].iter().filter(|&&c| c).count() as u32;
            Some(if c == 0 { Check::Crc } else { Check::Corrected(c) })
        } else {
            None
        };
        blocks.push(Block { id, pos, len: n, check });
    }
    // A block valid on the received bytes but lost after the correction
    // (or beyond a walk broken by a wrong correction) is kept as received.
    for &(id, pos, n) in &raw_ok {
        if !blocks.iter().any(|b| b.pos == pos && b.check.is_some()) {
            f[pos - 2..pos + n + 2].copy_from_slice(&raw[pos - 2..pos + n + 2]);
            blocks.retain(|b| b.pos != pos);
            blocks.push(Block { id, pos, len: n, check: Some(Check::Crc) });
        }
    }
    blocks.sort_by_key(|b| b.pos);
    let mut d = Decoded {
        bytes: f,
        len,
        header_bit_errors,
        rs: out,
        blocks,
        all_valid,
        all_valid_raw,
        valid_raw: raw_ok.len() as u32,
        status: None,
        position: None,
        meas: None,
        encrypted: false,
    };
    parse_content(&mut d);
    d
}

fn u16le(b: &[u8]) -> u16 {
    u16::from_le_bytes([b[0], b[1]])
}
fn i16le(b: &[u8]) -> i16 {
    i16::from_le_bytes([b[0], b[1]])
}
fn i32le(b: &[u8]) -> i32 {
    i32::from_le_bytes([b[0], b[1], b[2], b[3]])
}
fn u24le(b: &[u8]) -> u32 {
    b[0] as u32 | (b[1] as u32) << 8 | (b[2] as u32) << 16
}

fn parse_content(d: &mut Decoded) {
    for b in d.blocks.clone() {
        if b.check.is_none() {
            continue;
        }
        let x = &d.bytes[b.pos..b.pos + b.len];
        match b.id {
            ID_STATUS => {
                let serial: String = x[2..10].iter().map(|&c| if c.is_ascii_graphic() { c as char } else { '?' }).collect();
                let mut cal = [0u8; 16];
                cal.copy_from_slice(&x[0x18..0x28]);
                d.status = Some(Status {
                    frame_no: u16le(&x[0..2]),
                    serial,
                    battery_v: x[10] as f32 / 10.0,
                    flags: u16le(&x[0x0D..0x0F]),
                    crypto_mode: x[0x0F],
                    calib_max: x[0x16],
                    calib_index: x[0x17],
                    calib_bytes: cal,
                });
            }
            ID_GPSPOS => {
                let (px, py, pz) = (i32le(&x[0..4]) as f64 / 100.0, i32le(&x[4..8]) as f64 / 100.0, i32le(&x[8..12]) as f64 / 100.0);
                let (vx, vy, vz) = (i16le(&x[12..14]) as f64 / 100.0, i16le(&x[14..16]) as f64 / 100.0, i16le(&x[16..18]) as f64 / 100.0);
                let (lat, lon, alt) = ecef_to_geodetic(px, py, pz);
                let (la, lo) = (lat.to_radians(), lon.to_radians());
                let up = la.cos() * lo.cos() * vx + la.cos() * lo.sin() * vy + la.sin() * vz;
                let east = -lo.sin() * vx + lo.cos() * vy;
                let north = -la.sin() * lo.cos() * vx - la.sin() * lo.sin() * vy + la.cos() * vz;
                let heading = east.atan2(north).to_degrees().rem_euclid(360.0);
                d.position = Some(Position {
                    lat_deg: lat,
                    lon_deg: lon,
                    alt_m: alt,
                    climb_ms: up,
                    speed_kmh: east.hypot(north) * 3.6,
                    heading_deg: heading,
                    sats: x[18],
                });
            }
            ID_MEAS => {
                let mut values = [0u32; 12];
                for (i, v) in values.iter_mut().enumerate() {
                    *v = u24le(&x[3 * i..3 * i + 3]);
                }
                d.meas = Some(Meas { values, pressure_temp_c: i16le(&x[0x26..0x28]) as f32 / 100.0 });
            }
            ID_CRYPT => d.encrypted = true,
            _ => {}
        }
    }
}

/// WGS-84 ECEF (m) to latitude, longitude (degrees) and ellipsoidal height (m).
pub fn ecef_to_geodetic(x: f64, y: f64, z: f64) -> (f64, f64, f64) {
    const A: f64 = 6_378_137.0;
    const F: f64 = 1.0 / 298.257_223_563;
    let e2 = F * (2.0 - F);
    let lon = y.atan2(x);
    let p = x.hypot(y);
    let mut lat = z.atan2(p * (1.0 - e2));
    let mut h = 0.0;
    for _ in 0..10 {
        let n = A / (1.0 - e2 * lat.sin().powi(2)).sqrt();
        h = p / lat.cos() - n;
        lat = z.atan2(p * (1.0 - e2 * n / (n + h)));
    }
    (lat.to_degrees(), lon.to_degrees(), h)
}

/// Geodetic (degrees, m) to ECEF (m): used by the synthetic frames.
pub fn geodetic_to_ecef(lat: f64, lon: f64, h: f64) -> (f64, f64, f64) {
    const A: f64 = 6_378_137.0;
    const F: f64 = 1.0 / 298.257_223_563;
    let e2 = F * (2.0 - F);
    let (la, lo) = (lat.to_radians(), lon.to_radians());
    let n = A / (1.0 - e2 * la.sin().powi(2)).sqrt();
    ((n + h) * la.cos() * lo.cos(), (n + h) * la.cos() * lo.sin(), (n * (1.0 - e2) + h) * la.sin())
}

/// Builds a whitened-free frame (de-whitened content) from blocks: fills
/// the header, the frame type, the blocks with their CRC, the padding up to
/// `len` and the Reed-Solomon parity. Used by the synthetic generator.
pub fn build(len: usize, blocks: &[(u8, Vec<u8>)]) -> Vec<u8> {
    let mut f = vec![0u8; len];
    f[..8].copy_from_slice(&HEADER);
    f[TYPE_POS] = if len == FRAME_LEN { 0x0F } else { 0xF0 };
    let mut i = BLOCKS_POS;
    for (id, data) in blocks {
        f[i] = *id;
        f[i + 1] = data.len() as u8;
        f[i + 2..i + 2 + data.len()].copy_from_slice(data);
        let c = crc16(data);
        f[i + 2 + data.len()..i + 4 + data.len()].copy_from_slice(&c.to_le_bytes());
        i += 4 + data.len();
    }
    // Padding block up to the end.
    let n = len - i - 4;
    f[i] = ID_EMPTY;
    f[i + 1] = n as u8;
    let c = crc16(&f[i + 2..i + 2 + n]);
    f[len - 2..len].copy_from_slice(&c.to_le_bytes());
    add_parity(&mut f, len);
    f
}

/// Writes the parity bytes of a de-whitened frame.
pub fn add_parity(f: &mut [u8], len: usize) {
    let mut cw = Vec::with_capacity(255);
    for k in 0..2 {
        codeword(f, len, k, &mut cw);
        rs::encode(&mut cw);
        f[PARITY_POS + rs::NROOTS * k..PARITY_POS + rs::NROOTS * (k + 1)].copy_from_slice(&cw[..rs::NROOTS]);
    }
}

/// Frame positions covered by codeword `k` (for tests injecting errors).
pub fn codeword_positions(len: usize, k: usize) -> Vec<usize> {
    let msg = if len == FRAME_LEN { MSG_REG } else { MSG_EXT };
    (0..rs::NROOTS + msg).map(|d| frame_pos(k, d)).filter(|&p| p < len).collect()
}
