//! JPEG decoder (ISO/IEC 10918-1): baseline and progressive, 8 bit, Huffman,
//! one or three components with sampling factors 1 and 2, restart markers.
//! Chroma is brought to full size with the triangle filter libjpeg uses.

use super::{dct::Dct8, Picture, MAX_SIDE};
use crate::meteor::consts::ZIGZAG;

/// Scans of a progressive picture: real ones have about ten.
const MAX_SCANS: usize = 100;

type Res<T> = Result<T, &'static str>;

/// Canonical Huffman table: codes of up to 9 bits directly, the others by
/// length.
#[derive(Clone)]
struct Huff {
    /// length << 8 | symbol, 0 = longer.
    fast: [u16; 512],
    /// One past the last code of each length, aligned to 16 bits.
    end: [u32; 17],
    /// Index of the first symbol of each length less its first code.
    delta: [i32; 17],
    vals: Vec<u8>,
}

impl Huff {
    fn new(bits: &[u8; 16], vals: &[u8]) -> Res<Huff> {
        let mut h = Huff { fast: [0; 512], end: [0; 17], delta: [0; 17], vals: vals.to_vec() };
        let (mut code, mut k) = (0u32, 0usize);
        for len in 1..=16usize {
            h.delta[len] = k as i32 - code as i32;
            for _ in 0..bits[len - 1] {
                if code >> len != 0 {
                    return Err("Huffman table not valid");
                }
                if len <= 9 {
                    let first = (code << (9 - len)) as usize;
                    h.fast[first..first + (1 << (9 - len))].fill((len as u16) << 8 | vals[k] as u16);
                }
                code += 1;
                k += 1;
            }
            h.end[len] = code << (16 - len);
            code <<= 1;
        }
        Ok(h)
    }
}

/// Bits of the entropy-coded data; ends at a marker.
struct Bits<'a> {
    data: &'a [u8],
    pos: usize,
    acc: u64,
    n: u32,
    /// Bits in `acc` that are not in the data.
    missing: u32,
}

impl<'a> Bits<'a> {
    fn new(data: &'a [u8], pos: usize) -> Self {
        Bits { data, pos, acc: 0, n: 0, missing: 0 }
    }

    /// At least 32 bits ready, zeros after the end of the data.
    #[inline]
    fn fill(&mut self) {
        while self.n <= 32 {
            let b = match (self.data.get(self.pos), self.data.get(self.pos + 1)) {
                (Some(0xFF), Some(0)) => {
                    self.pos += 2;
                    0xFF
                }
                (Some(0xFF), _) | (None, _) => {
                    self.missing += 8;
                    0
                }
                (Some(&b), _) => {
                    self.pos += 1;
                    b
                }
            };
            self.acc = self.acc << 8 | b as u64;
            self.n += 8;
        }
    }

    #[inline]
    fn peek16(&mut self) -> u32 {
        self.fill();
        (self.acc >> (self.n - 16)) as u32 & 0xFFFF
    }

    #[inline]
    fn skip(&mut self, n: u32) -> Res<()> {
        self.n -= n;
        if self.n < self.missing {
            return Err("data end too early");
        }
        Ok(())
    }

    #[inline]
    fn bits(&mut self, n: u32) -> Res<i32> {
        if n == 0 {
            return Ok(0);
        }
        self.fill();
        let v = (self.acc >> (self.n - n)) as u32 & ((1 << n) - 1);
        self.skip(n)?;
        Ok(v as i32)
    }

    #[inline]
    fn symbol(&mut self, h: &Huff) -> Res<u8> {
        let v = self.peek16();
        let f = h.fast[(v >> 7) as usize];
        if f != 0 {
            self.skip(f as u32 >> 8)?;
            return Ok(f as u8);
        }
        let len = (10..=16).find(|&l| v < h.end[l]).ok_or("code not in the table")?;
        self.skip(len as u32)?;
        let i = (v >> (16 - len)) as i32 + h.delta[len];
        h.vals.get(i as usize).copied().ok_or("code not in the table")
    }

    /// `n` bits as a signed value (magnitude categories).
    #[inline]
    fn signed(&mut self, n: u32) -> Res<i32> {
        let v = self.bits(n)?;
        Ok(if n > 0 && v < 1 << (n - 1) { v - (1 << n) + 1 } else { v })
    }

    /// Next restart marker: what is left of the byte is padding.
    fn restart(&mut self, k: u8) -> Res<()> {
        self.acc = 0;
        self.n = 0;
        self.missing = 0;
        while self.data.get(self.pos + 1) == Some(&0xFF) {
            self.pos += 1;
        }
        if self.data.get(self.pos..self.pos + 2) != Some(&[0xFF, 0xD0 + k]) {
            return Err("restart marker missing");
        }
        self.pos += 2;
        Ok(())
    }
}

struct Component {
    id: u8,
    h: usize,
    v: usize,
    quant: usize,
    /// Blocks with something of the picture in them.
    bw: usize,
    bh: usize,
    /// Blocks stored in a row (whole MCUs).
    stride: usize,
    coef: Vec<i16>,
}

struct Frame {
    width: usize,
    height: usize,
    progressive: bool,
    hmax: usize,
    vmax: usize,
    mcux: usize,
    mcuy: usize,
    comps: Vec<Component>,
}

/// Parameters of one scan.
struct Scan {
    /// Component, DC table, AC table.
    comps: Vec<(usize, usize, usize)>,
    ss: usize,
    se: usize,
    ah: u32,
    al: u32,
}

fn be16(d: &[u8], i: usize) -> Res<usize> {
    match d.get(i..i + 2) {
        Some(b) => Ok((b[0] as usize) << 8 | b[1] as usize),
        None => Err("data end too early"),
    }
}

pub fn decode(d: &[u8]) -> Res<Picture> {
    let mut quant: [Option<[u16; 64]>; 4] = [None; 4];
    let (mut dc, mut ac): ([Option<Huff>; 4], [Option<Huff>; 4]) = Default::default();
    let mut frame: Option<Frame> = None;
    let (mut every, mut scans, mut rgb_coded) = (0usize, 0usize, false);
    // Components whose first scan has come.
    let mut begun = 0usize;
    let mut pos = 2;
    loop {
        // The next marker (anything between is skipped).
        while d.get(pos).is_some_and(|&b| b != 0xFF) {
            pos += 1;
        }
        while d.get(pos) == Some(&0xFF) {
            pos += 1;
        }
        let Some(&m) = d.get(pos) else { break };
        pos += 1;
        match m {
            0xD9 => break,
            0 | 1 | 0xD0..=0xD8 => continue,
            _ => {}
        }
        let len = be16(d, pos)?;
        let seg = d.get(pos + 2..pos + len.max(2)).ok_or("data end too early")?;
        pos += len.max(2);
        match m {
            0xDB => {
                let mut s = seg;
                while let Some((&pq, rest)) = s.split_first() {
                    let (wide, t) = (pq >> 4 != 0, (pq & 15) as usize);
                    let n = if wide { 128 } else { 64 };
                    if t > 3 || rest.len() < n {
                        return Err("quantisation table not valid");
                    }
                    let mut q = [0u16; 64];
                    for (i, &z) in ZIGZAG.iter().enumerate() {
                        q[z as usize] = if wide { (rest[2 * i] as u16) << 8 | rest[2 * i + 1] as u16 } else { rest[i] as u16 };
                    }
                    quant[t] = Some(q);
                    s = &rest[n..];
                }
            }
            0xC4 => {
                let mut s = seg;
                while s.len() >= 17 {
                    let (t, bits) = (s[0], s[1..17].as_array::<16>().ok_or("Huffman table not valid")?);
                    let n: usize = bits.iter().map(|&b| b as usize).sum();
                    if t & 15 > 3 || t >> 4 > 1 || n > 256 || s.len() < 17 + n {
                        return Err("Huffman table not valid");
                    }
                    let h = Huff::new(bits, &s[17..17 + n])?;
                    (if t >> 4 == 0 { &mut dc } else { &mut ac })[(t & 15) as usize] = Some(h);
                    s = &s[17 + n..];
                }
            }
            0xC0..=0xC2 => {
                if frame.is_some() {
                    return Err("two frames");
                }
                frame = Some(new_frame(seg, m == 0xC2)?);
            }
            0xC3 | 0xC5..=0xC7 | 0xC9..=0xCB | 0xCD..=0xCF => return Err("coding not supported"),
            0xDD => every = be16(seg, 0)?,
            0xEE if seg.starts_with(b"Adobe") && seg.len() >= 12 => rgb_coded = seg[11] == 0,
            0xDA => {
                let f = frame.as_mut().ok_or("scan without a frame")?;
                scans += 1;
                if scans > MAX_SCANS {
                    return Err("too many scans");
                }
                let s = new_scan(seg, f)?;
                if s.ss == 0 {
                    s.comps.iter().for_each(|c| begun |= 1 << c.0);
                }
                pos = read_scan(d, pos, f, &s, &dc, &ac, every)?;
            }
            _ => {}
        }
    }
    let f = frame.ok_or("no picture")?;
    if begun != (1 << f.comps.len()) - 1 {
        return Err("picture not whole");
    }
    rgb_coded |= f.comps.iter().map(|c| c.id).eq(*b"RGB");
    f.points(&quant, rgb_coded)
}

fn new_frame(s: &[u8], progressive: bool) -> Res<Frame> {
    if s.len() < 6 || s.len() < 6 + 3 * s[5] as usize {
        return Err("frame not valid");
    }
    let (height, width, n) = (be16(s, 1)?, be16(s, 3)?, s[5] as usize);
    if s[0] != 8 {
        return Err("only 8 bits are supported");
    }
    if !(1..=MAX_SIDE).contains(&width) || !(1..=MAX_SIDE).contains(&height) {
        return Err("size not expected");
    }
    if n != 1 && n != 3 {
        return Err("number of components not supported");
    }
    let mut comps = Vec::with_capacity(n);
    for c in s[6..6 + 3 * n].as_chunks::<3>().0 {
        // One component alone: its factors mean nothing.
        let (h, v) = if n == 1 { (1, 1) } else { ((c[1] >> 4) as usize, (c[1] & 15) as usize) };
        if !(1..=2).contains(&h) || !(1..=2).contains(&v) || c[2] > 3 {
            return Err("sampling not supported");
        }
        comps.push(Component { id: c[0], h, v, quant: c[2] as usize, bw: 0, bh: 0, stride: 0, coef: Vec::new() });
    }
    let hmax = comps.iter().map(|c| c.h).max().unwrap_or(1);
    let vmax = comps.iter().map(|c| c.v).max().unwrap_or(1);
    let (mcux, mcuy) = (width.div_ceil(8 * hmax), height.div_ceil(8 * vmax));
    for c in &mut comps {
        c.bw = (width * c.h).div_ceil(hmax).div_ceil(8);
        c.bh = (height * c.v).div_ceil(vmax).div_ceil(8);
        c.stride = mcux * c.h;
        c.coef = vec![0; 64 * c.stride * mcuy * c.v];
    }
    Ok(Frame { width, height, progressive, hmax, vmax, mcux, mcuy, comps })
}

fn new_scan(s: &[u8], f: &Frame) -> Res<Scan> {
    let n = *s.first().ok_or("scan not valid")? as usize;
    if !(1..=f.comps.len()).contains(&n) || s.len() < 4 + 2 * n {
        return Err("scan not valid");
    }
    let mut comps = Vec::with_capacity(n);
    for c in s[1..1 + 2 * n].as_chunks::<2>().0 {
        let i = f.comps.iter().position(|k| k.id == c[0]).ok_or("scan not valid")?;
        if comps.iter().any(|&(j, _, _)| j == i) || c[1] >> 4 > 3 || c[1] & 15 > 3 {
            return Err("scan not valid");
        }
        comps.push((i, (c[1] >> 4) as usize, (c[1] & 15) as usize));
    }
    let (ss, se, a) = (s[1 + 2 * n] as usize, s[2 + 2 * n] as usize, s[3 + 2 * n]);
    if !f.progressive {
        return Ok(Scan { comps, ss: 0, se: 63, ah: 0, al: 0 });
    }
    let (ah, al) = ((a >> 4) as u32, (a & 15) as u32);
    if se > 63 || ss > se || (ss == 0) != (se == 0) || (ss > 0 && n > 1) || al > 13 || ah > 13 {
        return Err("scan not valid");
    }
    Ok(Scan { comps, ss, se, ah, al })
}

/// Reads the data of a scan into the coefficients; returns where they end.
fn read_scan(d: &[u8], pos: usize, f: &mut Frame, s: &Scan, dc: &[Option<Huff>; 4], ac: &[Option<Huff>; 4], every: usize) -> Res<usize> {
    let mut r = Bits::new(d, pos);
    let mut pred = [0i32; 3];
    let mut run = 0u32;
    // One component: its own blocks in order; several: MCU by MCU.
    let single = s.comps.len() == 1;
    let (nx, ny) = if single {
        let c = &f.comps[s.comps[0].0];
        (c.bw, c.bh)
    } else {
        (f.mcux, f.mcuy)
    };
    for m in 0..nx * ny {
        if every > 0 && m > 0 && m.is_multiple_of(every) {
            r.restart(((m / every - 1) % 8) as u8)?;
            pred = [0; 3];
            run = 0;
        }
        let (mx, my) = (m % nx, m / nx);
        for &(i, td, ta) in &s.comps {
            let c = &mut f.comps[i];
            let (h, v) = if single { (1, 1) } else { (c.h, c.v) };
            for b in 0..h * v {
                let at = 64 * ((my * v + b / h) * c.stride + mx * h + b % h);
                let block = c.coef[at..at + 64].as_mut_array::<64>().ok_or("size not expected")?;
                let dct = dc[td].as_ref().ok_or("Huffman table missing");
                let act = ac[ta].as_ref().ok_or("Huffman table missing");
                if !f.progressive {
                    let n = r.symbol(dct?)?;
                    dc_first(&mut r, n, &mut pred[i], 0, block)?;
                    sequential(&mut r, act?, block)?;
                } else if s.ss == 0 {
                    if s.ah == 0 {
                        let n = r.symbol(dct?)?;
                        dc_first(&mut r, n, &mut pred[i], s.al, block)?;
                    } else if r.bits(1)? == 1 {
                        block[0] |= 1 << s.al;
                    }
                } else if s.ah == 0 {
                    ac_first(&mut r, act?, s, &mut run, block)?;
                } else {
                    ac_refine(&mut r, act?, s, &mut run, block)?;
                }
            }
        }
    }
    Ok(r.pos)
}

#[inline]
fn dc_first(r: &mut Bits, n: u8, pred: &mut i32, al: u32, block: &mut [i16; 64]) -> Res<()> {
    if n > 11 {
        return Err("coefficient not valid");
    }
    *pred = pred.wrapping_add(r.signed(n as u32)?);
    block[0] = (*pred << al) as i16;
    Ok(())
}

fn sequential(r: &mut Bits, h: &Huff, block: &mut [i16; 64]) -> Res<()> {
    let mut k = 1;
    while k < 64 {
        let s = r.symbol(h)?;
        let (zeros, n) = ((s >> 4) as usize, (s & 15) as u32);
        if n == 0 {
            if zeros != 15 {
                break;
            }
            k += 16;
            continue;
        }
        k += zeros;
        let v = r.signed(n)?;
        let z = *ZIGZAG.get(k).ok_or("coefficient not valid")?;
        block[z as usize] = v as i16;
        k += 1;
    }
    Ok(())
}

fn ac_first(r: &mut Bits, h: &Huff, s: &Scan, run: &mut u32, block: &mut [i16; 64]) -> Res<()> {
    if *run > 0 {
        *run -= 1;
        return Ok(());
    }
    let mut k = s.ss;
    while k <= s.se {
        let sym = r.symbol(h)?;
        let (zeros, n) = ((sym >> 4) as usize, (sym & 15) as u32);
        if n == 0 {
            if zeros < 15 {
                *run = (1 << zeros) - 1 + r.bits(zeros as u32)? as u32;
                break;
            }
            k += 16;
            continue;
        }
        k += zeros;
        let v = r.signed(n)?;
        if k > s.se {
            return Err("coefficient not valid");
        }
        block[ZIGZAG[k] as usize] = (v << s.al) as i16;
        k += 1;
    }
    Ok(())
}

fn ac_refine(r: &mut Bits, h: &Huff, s: &Scan, run: &mut u32, block: &mut [i16; 64]) -> Res<()> {
    let one = 1i16 << s.al;
    // A coefficient already there takes one more bit of its size.
    let correct = |r: &mut Bits, c: &mut i16| -> Res<()> {
        if r.bits(1)? == 1 && *c & one == 0 {
            *c = if *c > 0 { c.wrapping_add(one) } else { c.wrapping_sub(one) };
        }
        Ok(())
    };
    let mut k = s.ss;
    if *run == 0 {
        while k <= s.se {
            let sym = r.symbol(h)?;
            let (mut zeros, n) = ((sym >> 4) as i32, sym & 15);
            let mut new = 0;
            if n == 0 {
                if zeros < 15 {
                    *run = (1 << zeros) + r.bits(zeros as u32)? as u32;
                    break;
                }
            } else if n == 1 {
                new = if r.bits(1)? == 1 { one } else { -one };
            } else {
                return Err("coefficient not valid");
            }
            // Passes over `zeros` coefficients still zero.
            while k <= s.se {
                let c = &mut block[ZIGZAG[k] as usize];
                k += 1;
                if *c != 0 {
                    correct(r, c)?;
                } else {
                    if zeros == 0 {
                        *c = new;
                        break;
                    }
                    zeros -= 1;
                }
            }
        }
    }
    if *run > 0 {
        while k <= s.se {
            let c = &mut block[ZIGZAG[k] as usize];
            k += 1;
            if *c != 0 {
                correct(r, c)?;
            }
        }
        *run -= 1;
    }
    Ok(())
}

impl Frame {
    /// The samples of a component, brought to the size of the picture.
    fn plane(&self, c: &Component, q: &[u16; 64], dct: &Dct8) -> Vec<u8> {
        let stride = 8 * c.stride;
        // One spare row of blocks' worth is never needed: only what is seen.
        let mut p = vec![0u8; stride * 8 * c.bh];
        let mut z = [0f32; 64];
        for by in 0..c.bh {
            for bx in 0..c.bw {
                let at = 64 * (by * c.stride + bx);
                for ((z, &k), &q) in z.iter_mut().zip(&c.coef[at..at + 64]).zip(q) {
                    *z = k as f32 * q as f32;
                }
                dct.inverse(&z, &mut p, by * 8 * stride + bx * 8, stride);
            }
        }
        // Samples that belong to the picture.
        let (w, h) = ((self.width * c.h).div_ceil(self.hmax), (self.height * c.v).div_ceil(self.vmax));
        let (wide, tall) = (self.hmax > c.h, self.vmax > c.v);
        let mut out = vec![0u8; self.width * self.height];
        let mut sums = vec![0i32; w];
        for (y, o) in out.chunks_exact_mut(self.width).enumerate() {
            if !wide && !tall {
                o.copy_from_slice(&p[y * stride..y * stride + self.width]);
                continue;
            }
            let near = if tall { y / 2 } else { y };
            // The row on the other side of the point; the edges repeat.
            let far = if !tall {
                near
            } else if y % 2 == 0 {
                near.saturating_sub(1)
            } else {
                (near + 1).min(h - 1)
            };
            let (a, b) = (&p[near * stride..near * stride + w], &p[far * stride..far * stride + w]);
            if tall && !wide {
                let round = if y % 2 == 0 { 1 } else { 2 };
                for ((o, &a), &b) in o.iter_mut().zip(a).zip(b) {
                    *o = ((3 * a as i32 + b as i32 + round) >> 2) as u8;
                }
                continue;
            }
            // Narrow components are only repeated.
            if w <= 2 {
                o.iter_mut().enumerate().for_each(|(x, o)| *o = a[x / 2]);
                continue;
            }
            for ((s, &a), &b) in sums.iter_mut().zip(a).zip(b) {
                *s = if tall { 3 * a as i32 + b as i32 } else { 4 * a as i32 };
            }
            // Weights 3 and 1 across, in sixteenths; the two roundings of
            // each kind differ, so that no brightness is added.
            let (left, right) = if tall { (8, 7) } else { (4, 8) };
            for (x, o) in o.iter_mut().enumerate() {
                let i = x / 2;
                let (j, round) = if x % 2 == 0 { (i.saturating_sub(1), left) } else { ((i + 1).min(w - 1), right) };
                *o = ((3 * sums[i] + sums[j] + round) >> 4) as u8;
            }
        }
        out
    }

    fn points(&self, quant: &[Option<[u16; 64]>; 4], rgb_coded: bool) -> Res<Picture> {
        let dct = Dct8::default();
        let mut planes = Vec::with_capacity(3);
        for c in &self.comps {
            let q = quant[c.quant].as_ref().ok_or("quantisation table missing")?;
            planes.push(self.plane(c, q, &dct));
        }
        let mut rgb = Vec::with_capacity(3 * self.width * self.height);
        match &planes[..] {
            [y, cb, cr] => {
                for ((&y, &cb), &cr) in y.iter().zip(cb).zip(cr) {
                    if rgb_coded {
                        rgb.extend([y, cb, cr]);
                        continue;
                    }
                    let (y, cb, cr) = (y as i32, cb as i32 - 128, cr as i32 - 128);
                    let r = y + ((91_881 * cr + 32_768) >> 16);
                    let g = y + ((-22_554 * cb - 46_802 * cr + 32_768) >> 16);
                    let b = y + ((116_130 * cb + 32_768) >> 16);
                    rgb.extend([r, g, b].map(|v| v.clamp(0, 255) as u8));
                }
            }
            [y] => y.iter().for_each(|&v| rgb.extend([v; 3])),
            _ => return Err("number of components not supported"),
        }
        Ok(Picture { width: self.width, height: self.height, rgb })
    }
}
