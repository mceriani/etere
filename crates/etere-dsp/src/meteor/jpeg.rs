//! The compressed picture data of one packet: 14 blocks of 8 x 8 points,
//! baseline JPEG without headers (standard luminance Huffman tables,
//! zig-zag, quantisation scaled by the packet's quality factor, DC
//! predicted from the block before starting from 0 in every packet).

use super::consts::{quant_table, AC_BITS, AC_VALS, DC_BITS, DC_VALS, MCUS_PER_PACKET, ZIGZAG};
use crate::picture::dct::Dct8;

/// A canonical Huffman table: for each length, (first code, count, index of
/// its first symbol).
struct Huff {
    first: [u32; 17],
    count: [u32; 17],
    index: [u32; 17],
    vals: &'static [u8],
}

impl Huff {
    fn new(bits: &[u8; 16], vals: &'static [u8]) -> Huff {
        let (mut first, mut count, mut index) = ([0u32; 17], [0u32; 17], [0u32; 17]);
        let (mut code, mut k) = (0u32, 0u32);
        for len in 1..=16 {
            first[len] = code;
            count[len] = bits[len - 1] as u32;
            index[len] = k;
            code += count[len];
            k += count[len];
            code <<= 1;
        }
        Huff { first, count, index, vals }
    }
}

struct Bits<'a> {
    data: &'a [u8],
    pos: usize,
}

impl Bits<'_> {
    #[inline]
    fn bit(&mut self) -> Option<u32> {
        let byte = *self.data.get(self.pos >> 3)?;
        let b = (byte >> (7 - (self.pos & 7))) & 1;
        self.pos += 1;
        Some(b as u32)
    }

    fn bits(&mut self, n: u32) -> Option<u32> {
        let mut v = 0;
        for _ in 0..n {
            v = (v << 1) | self.bit()?;
        }
        Some(v)
    }

    fn symbol(&mut self, h: &Huff) -> Option<u8> {
        let mut code = 0u32;
        for len in 1..=16 {
            code = (code << 1) | self.bit()?;
            let off = code.wrapping_sub(h.first[len]);
            if code >= h.first[len] && off < h.count[len] {
                return h.vals.get((h.index[len] + off) as usize).copied();
            }
        }
        None
    }
}

/// Signed value of `cat` bits (JPEG's magnitude categories).
#[inline]
fn extend(v: u32, cat: u32) -> i32 {
    if cat == 0 {
        0
    } else if v >= 1 << (cat - 1) {
        v as i32
    } else {
        v as i32 - (1 << cat) + 1
    }
}

/// Decoder of the packets' picture data (tables built once).
pub struct Jpeg {
    dc: Huff,
    ac: Huff,
    dct: Dct8,
}

impl Default for Jpeg {
    fn default() -> Self {
        Self::new()
    }
}

impl Jpeg {
    pub fn new() -> Jpeg {
        Jpeg { dc: Huff::new(&DC_BITS, &DC_VALS), ac: Huff::new(&AC_BITS, &AC_VALS), dct: Dct8::default() }
    }

    /// Decodes the 14 blocks of a packet into `out` (8 rows of 112 points,
    /// row-major). Returns false (and leaves `out` undefined) when the data
    /// does not decode.
    pub fn decode(&self, data: &[u8], q: u8, out: &mut [u8; 8 * 112]) -> bool {
        if q == 0 || q > 100 {
            return false;
        }
        let qt = quant_table(q);
        let mut r = Bits { data, pos: 0 };
        let mut pred = 0i32;
        for blk in 0..MCUS_PER_PACKET {
            let mut z = [0f32; 64];
            let Some(cat) = r.symbol(&self.dc) else { return false };
            if cat > 11 {
                return false;
            }
            let Some(v) = r.bits(cat as u32) else { return false };
            pred += extend(v, cat as u32);
            z[0] = (pred * qt[0] as i32) as f32;
            let mut i = 1usize;
            while i < 64 {
                let Some(s) = r.symbol(&self.ac) else { return false };
                if s == 0x00 {
                    break;
                }
                if s == 0xF0 {
                    i += 16;
                    continue;
                }
                i += (s >> 4) as usize;
                let cat = (s & 15) as u32;
                if i > 63 {
                    return false;
                }
                let Some(v) = r.bits(cat) else { return false };
                let n = ZIGZAG[i] as usize;
                z[n] = (extend(v, cat) * qt[n] as i32) as f32;
                i += 1;
            }
            self.dct.inverse(&z, out, blk * 8, 112);
        }
        true
    }
}

/// Encoder of DC-only blocks (every point of a block the same), for the
/// test transmitter: `levels` are the 14 block values; returns the data.
pub fn encode_flat(levels: &[u8; MCUS_PER_PACKET], q: u8) -> Vec<u8> {
    fn code_of(bits: &[u8; 16], vals: &[u8], sym: u8) -> (u32, u32) {
        let (mut code, mut k) = (0u32, 0usize);
        for len in 1..=16u32 {
            for _ in 0..bits[len as usize - 1] {
                if vals[k] == sym {
                    return (code, len);
                }
                code += 1;
                k += 1;
            }
            code <<= 1;
        }
        unreachable!("symbol in the table")
    }
    let qt = quant_table(q);
    let (mut acc, mut n, mut out) = (0u64, 0u32, Vec::new());
    let put = |code: u32, len: u32, acc: &mut u64, n: &mut u32, out: &mut Vec<u8>| {
        *acc = (*acc << len) | code as u64;
        *n += len;
        while *n >= 8 {
            out.push((*acc >> (*n - 8)) as u8);
            *n -= 8;
        }
    };
    let mut pred = 0i32;
    for &l in levels {
        // A flat block of level l: DC coefficient 8 (l - 128).
        let dc = ((8.0 * (l as f64 - 128.0)) / qt[0] as f64).round() as i32;
        let d = dc - pred;
        pred = dc;
        let cat = 32 - d.unsigned_abs().leading_zeros();
        let (c, len) = code_of(&DC_BITS, &DC_VALS, cat as u8);
        put(c, len, &mut acc, &mut n, &mut out);
        if cat > 0 {
            let v = if d > 0 { d as u32 } else { (d + (1 << cat) - 1) as u32 };
            put(v, cat, &mut acc, &mut n, &mut out);
        }
        let (c, len) = code_of(&AC_BITS, &AC_VALS, 0x00);
        put(c, len, &mut acc, &mut n, &mut out);
    }
    if n > 0 {
        let pad = 8 - n;
        put((1 << pad) - 1, pad, &mut acc, &mut n, &mut out);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tables_and_flat_blocks() {
        assert_eq!(quant_table(50)[..8], [16, 11, 10, 16, 24, 40, 51, 61]);
        assert!(quant_table(100).iter().all(|&v| v == 1));
        assert_eq!(quant_table(80)[..4], [6, 4, 4, 6]);
        assert_eq!(quant_table(30)[0], 27);
        let mut zz = ZIGZAG.to_vec();
        zz.sort();
        assert_eq!(zz, (0..64).collect::<Vec<u8>>());
        let j = Jpeg::new();
        let levels = [0u8, 255, 128, 17, 200, 90, 91, 92, 5, 250, 128, 128, 60, 61];
        for q in [100u8, 80, 50] {
            let data = encode_flat(&levels, q);
            let mut out = [0u8; 8 * 112];
            assert!(j.decode(&data, q, &mut out), "q {q}");
            let step = quant_table(q)[0] as f64 / 8.0;
            for (b, &l) in levels.iter().enumerate() {
                for y in 0..8 {
                    for x in 0..8 {
                        let v = out[y * 112 + b * 8 + x] as f64;
                        assert!((v - l as f64).abs() <= step / 2.0 + 1.0, "q {q} block {b}: {v} for {l}");
                    }
                }
            }
        }
        // Too short: refused.
        assert!(!j.decode(&encode_flat(&levels, 80)[..3], 80, &mut [0u8; 8 * 112]));
    }
}
