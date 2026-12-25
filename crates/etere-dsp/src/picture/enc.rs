//! JPEG encoder of the synthetic transmitter and of the tests: baseline,
//! three components at full size, the standard's luminance tables for all.

use super::{dct::Dct8, Picture};
use crate::meteor::consts::{quant_table, AC_BITS, AC_VALS, DC_BITS, DC_VALS, ZIGZAG};

struct Out {
    data: Vec<u8>,
    acc: u32,
    n: u32,
}

impl Out {
    fn put(&mut self, code: u32, len: u32) {
        for i in (0..len).rev() {
            self.acc = self.acc << 1 | (code >> i & 1);
            self.n += 1;
            if self.n == 8 {
                self.data.push(self.acc as u8);
                if self.acc as u8 == 0xFF {
                    self.data.push(0);
                }
                (self.acc, self.n) = (0, 0);
            }
        }
    }

    fn value(&mut self, v: i32, cat: u32) {
        self.put(if v >= 0 { v } else { v + (1 << cat) - 1 } as u32, cat);
    }

    fn segment(&mut self, marker: u8, body: &[u8]) {
        self.data.extend([0xFF, marker]);
        self.data.extend((body.len() as u16 + 2).to_be_bytes());
        self.data.extend(body);
    }
}

/// Code and length of each symbol.
fn codes(bits: &[u8; 16], vals: &[u8]) -> [(u32, u32); 256] {
    let mut t = [(0, 0); 256];
    let (mut code, mut k) = (0, 0);
    for (i, &n) in bits.iter().enumerate() {
        for _ in 0..n {
            t[vals[k] as usize] = (code, i as u32 + 1);
            code += 1;
            k += 1;
        }
        code <<= 1;
    }
    t
}

/// `quality` 1 to 100 as usual.
pub fn jpeg(p: &Picture, quality: u8) -> Vec<u8> {
    let q = quant_table(quality.clamp(1, 100));
    let mut o = Out { data: vec![0xFF, 0xD8], acc: 0, n: 0 };
    let mut s = vec![0u8];
    s.extend(ZIGZAG.iter().map(|&z| q[z as usize] as u8));
    o.segment(0xDB, &s);
    let [h0, h1, w0, w1] = [p.height >> 8, p.height & 255, p.width >> 8, p.width & 255].map(|v| v as u8);
    o.segment(0xC0, &[8, h0, h1, w0, w1, 3, 1, 0x11, 0, 2, 0x11, 0, 3, 0x11, 0]);
    o.segment(0xC4, &[&[0u8][..], &DC_BITS, &DC_VALS].concat());
    o.segment(0xC4, &[&[0x10u8][..], &AC_BITS, &AC_VALS].concat());
    o.segment(0xDA, &[3, 1, 0, 2, 0, 3, 0, 0, 63, 0]);
    let (dc, ac) = (codes(&DC_BITS, &DC_VALS), codes(&AC_BITS, &AC_VALS));
    let dct = Dct8::default();
    let mut pred = [0i32; 3];
    for by in 0..p.height.div_ceil(8) {
        for bx in 0..p.width.div_ceil(8) {
            let mut b = [[0f32; 64]; 3];
            for k in 0..64 {
                let (x, y) = ((bx * 8 + k % 8).min(p.width - 1), (by * 8 + k / 8).min(p.height - 1));
                let at = 3 * (y * p.width + x);
                let [r, g, u] = [0, 1, 2].map(|i| p.rgb.get(at + i).copied().unwrap_or(0) as f32);
                b[0][k] = 0.299 * r + 0.587 * g + 0.114 * u - 128.0;
                b[1][k] = -0.168_736 * r - 0.331_264 * g + 0.5 * u;
                b[2][k] = 0.5 * r - 0.418_688 * g - 0.081_312 * u;
            }
            for (b, pred) in b.iter().zip(&mut pred) {
                let z = dct.forward(b);
                let c: Vec<i32> = ZIGZAG.iter().map(|&k| (z[k as usize] / q[k as usize] as f32).round() as i32).collect();
                let cat = |v: i32| 32 - v.unsigned_abs().leading_zeros();
                let d = c[0] - *pred;
                *pred = c[0];
                let (code, len) = dc[cat(d) as usize];
                o.put(code, len);
                o.value(d, cat(d));
                let mut zeros = 0;
                for &v in &c[1..] {
                    if v == 0 {
                        zeros += 1;
                        continue;
                    }
                    while zeros > 15 {
                        o.put(ac[0xF0].0, ac[0xF0].1);
                        zeros -= 16;
                    }
                    let (code, len) = ac[(zeros << 4 | cat(v)) as usize];
                    o.put(code, len);
                    o.value(v, cat(v));
                    zeros = 0;
                }
                if zeros > 0 {
                    o.put(ac[0].0, ac[0].1);
                }
            }
        }
    }
    if o.n > 0 {
        o.put(0x7F, 8 - o.n);
    }
    o.data.extend([0xFF, 0xD9]);
    o.data
}
