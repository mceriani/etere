//! LoRa coding: whitening, Hamming code words, diagonal interleaver, Gray
//! mapping, explicit header, payload CRC.

/// The whitening sequence: an 8-bit register from all ones.
const fn whitening() -> [u8; 255] {
    let mut w = [0u8; 255];
    let mut r = 0xFFu8;
    let mut i = 0;
    while i < 255 {
        w[i] = r;
        r = (r << 1) | (((r >> 7) ^ (r >> 5) ^ (r >> 4) ^ (r >> 3)) & 1);
        i += 1;
    }
    w
}

pub const WHITE: [u8; 255] = whitening();

/// Code word of a nibble at rate 4/(4 + `cr`): bit `i` is the `i`-th one
/// sent (the nibble's own four, lowest first, then the parities).
pub fn codeword(n: u8, cr: usize) -> u8 {
    let b = |i: u8| (n >> i) & 1;
    if cr == 1 {
        return n | ((b(0) ^ b(1) ^ b(2) ^ b(3)) << 4);
    }
    let p = (b(0) ^ b(1) ^ b(2)) | ((b(1) ^ b(2) ^ b(3)) << 1) | ((b(0) ^ b(1) ^ b(3)) << 2) | ((b(0) ^ b(2) ^ b(3)) << 3);
    (n | (p << 4)) & (0xFF >> (4 - cr))
}

/// Decodes one block: `soft[i][j]` is the evidence for bit `j` (highest
/// first) of the `i`-th symbol being 1, minus that for 0; the nibbles are
/// appended to `out`.
pub fn block(soft: &[[f32; 12]], rows: usize, cr: usize, out: &mut Vec<u8>) {
    let cols = 4 + cr;
    for row in 0..rows {
        // Row (i - j - 1) mod rows, column i.
        let mut e = [0f32; 8];
        for (i, e) in e.iter_mut().enumerate().take(cols) {
            *e = soft[i][(i + 2 * rows - 1 - row) % rows];
        }
        let mut best = (f32::MIN, 0u8);
        for n in 0..16u8 {
            let c = codeword(n, cr);
            let s: f32 = (0..cols).map(|i| if (c >> i) & 1 == 1 { e[i] } else { -e[i] }).sum();
            if s > best.0 {
                best = (s, n);
            }
        }
        out.push(best.1);
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Header {
    pub len: usize,
    /// 1-4: rate 4/5-4/8.
    pub cr: usize,
    pub crc: bool,
}

/// The five header nibbles' checksum.
pub fn header_sum(a: u8, b: u8, c: u8) -> u8 {
    let t = |v: u8, i: u8| (v >> i) & 1;
    let c4 = t(a, 3) ^ t(a, 2) ^ t(a, 1) ^ t(a, 0);
    let c3 = t(a, 3) ^ t(b, 3) ^ t(b, 2) ^ t(b, 1) ^ t(c, 0);
    let c2 = t(a, 2) ^ t(b, 3) ^ t(b, 0) ^ t(c, 3) ^ t(c, 1);
    let c1 = t(a, 1) ^ t(b, 2) ^ t(b, 0) ^ t(c, 2) ^ t(c, 1) ^ t(c, 0);
    let c0 = t(a, 0) ^ t(b, 1) ^ t(c, 3) ^ t(c, 2) ^ t(c, 1) ^ t(c, 0);
    c4 << 4 | c3 << 3 | c2 << 2 | c1 << 1 | c0
}

/// The header, when its checksum and its values are valid.
pub fn header(n: &[u8]) -> Option<Header> {
    let ok = n[3] <= 1 && header_sum(n[0], n[1], n[2]) == n[3] << 4 | n[4];
    let h = Header { len: (n[0] << 4 | n[1]) as usize, cr: (n[2] >> 1) as usize, crc: n[2] & 1 == 1 };
    (ok && h.len > 0 && (1..=4).contains(&h.cr)).then_some(h)
}

/// CRC of the payload as sent: 0x1021 from 0 over all but the last two
/// octets, XORed with those two.
pub fn crc(p: &[u8]) -> u16 {
    if p.len() < 2 {
        return p.first().map_or(0, |&b| b as u16);
    }
    let (body, last) = p.split_at(p.len() - 2);
    let mut c = 0u16;
    for &x in body {
        c ^= (x as u16) << 8;
        for _ in 0..8 {
            c = if c & 0x8000 != 0 { (c << 1) ^ 0x1021 } else { c << 1 };
        }
    }
    c ^ last[1] as u16 ^ ((last[0] as u16) << 8)
}

/// Payload nibbles (low one first) into octets: the payload, when its CRC
/// is right.
pub fn payload(nibbles: &[u8], len: usize) -> Option<Vec<u8>> {
    let at = |i: usize| nibbles[2 * i] | nibbles[2 * i + 1] << 4;
    let p: Vec<u8> = (0..len).map(|i| at(i) ^ WHITE[i % 255]).collect();
    (crc(&p) == at(len) as u16 | (at(len + 1) as u16) << 8).then_some(p)
}

/// The symbol lasts 16 ms or more: two bits fewer in each.
pub fn reduced(sf: usize, bw: f64) -> bool {
    (1u32 << sf) as f64 / bw >= 0.016
}

/// Octets of the CRC, at the end of the payload.
pub const CRC_LEN: usize = 2;
