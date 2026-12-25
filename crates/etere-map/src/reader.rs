//! Lazy reader of the map file (format version 1, `data/FORMATO.md`).
//!
//! Every count read from the file is checked against the bytes left before
//! anything is allocated for it, so a damaged file cannot ask for more
//! memory than its own size suggests.

use crate::{Error, Result, LINE_LAYERS};

/// Index grid (§7): 5 degree cells, 72 columns x 36 rows.
pub(crate) const NCOL: i64 = 72;
pub(crate) const NROW: i64 = 36;
pub(crate) const CELL: i64 = 500_000;
pub(crate) const NCELLS: usize = (NCOL * NROW) as usize;
/// Coordinate limits, 1e-5 degree.
pub(crate) const XMAX: i64 = 18_000_000;
pub(crate) const YMAX: i64 = 9_000_000;
const LEVELS: usize = 3;

/// Byte cursor over one section (or the header).
pub(crate) struct Cur<'a> {
    b: &'a [u8],
    pub p: usize,
}

impl<'a> Cur<'a> {
    pub fn new(b: &'a [u8], p: usize) -> Self {
        Cur { b, p }
    }

    pub fn remaining(&self) -> usize {
        self.b.len().saturating_sub(self.p)
    }

    pub fn u8(&mut self) -> Result<u8> {
        let v = *self.b.get(self.p).ok_or(Error::Truncated)?;
        self.p += 1;
        Ok(v)
    }

    pub fn u16(&mut self) -> Result<u16> {
        Ok(u16::from_le_bytes([self.u8()?, self.u8()?]))
    }

    pub fn u32(&mut self) -> Result<u32> {
        Ok(u32::from_le_bytes([self.u8()?, self.u8()?, self.u8()?, self.u8()?]))
    }

    /// Unsigned LEB128 varint, < 2^32.
    pub fn uv(&mut self) -> Result<u32> {
        let mut v: u64 = 0;
        for i in 0..5 {
            let c = self.u8()?;
            v |= u64::from(c & 0x7F) << (7 * i);
            if c < 0x80 {
                return u32::try_from(v).map_err(|_| Error::Malformed("varint above 2^32"));
            }
        }
        Err(Error::Malformed("varint too long"))
    }

    pub fn uvs(&mut self) -> Result<usize> {
        Ok(self.uv()? as usize)
    }

    /// Zigzag signed varint.
    pub fn sv(&mut self) -> Result<i64> {
        let z = i64::from(self.uv()?);
        Ok((z >> 1) ^ -(z & 1))
    }

    pub fn bytes(&mut self, n: usize) -> Result<&'a [u8]> {
        if n > self.remaining() {
            return Err(Error::Truncated);
        }
        let s = &self.b[self.p..self.p + n];
        self.p += n;
        Ok(s)
    }

    pub fn str(&mut self) -> Result<&'a str> {
        let n = self.uvs()?;
        std::str::from_utf8(self.bytes(n)?).map_err(|_| Error::Malformed("string not UTF-8"))
    }
}

/// One entry of the table of contents.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Toc {
    pub tag: [u8; 4],
    pub layer: u8,
    pub level: u8,
    pub off: usize,
    pub len: usize,
}

/// One piece of a line section (directory entry, decoded).
#[derive(Clone, Copy, Debug)]
pub(crate) struct Piece {
    pub x0: i32,
    pub y0: i32,
    /// min x, min y, max x, max y, 1e-5 degree.
    pub bbox: [i32; 4],
    /// Offset of the point data from the start of the section's point data.
    pub data: u32,
    pub n: u8,
    pub wx: u8,
    pub wy: u8,
    pub rank: u8,
}

/// A parsed `LINE` section: directory and index; points stay packed.
pub(crate) struct LineSection {
    pub step: i64,
    pub pieces: Vec<Piece>,
    /// cell c lists `cell_ids[cell_start[c] .. cell_start[c + 1]]`.
    pub cell_start: Vec<u32>,
    pub cell_ids: Vec<u32>,
    /// Absolute file range of the point data.
    pub data_off: usize,
    pub data_len: usize,
}

/// A lake polygon of a `FILL` section.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Poly {
    pub rank: u8,
    pub bbox: [i32; 4],
    /// Rings: `rings[ring0 .. ring0 + nrings]`.
    pub ring0: u32,
    pub nrings: u32,
    pub nverts: u32,
    /// Triangle data: absolute file offset and count.
    pub tri_off: u32,
    pub ntri: u32,
}

pub(crate) struct FillSection {
    pub polys: Vec<Poly>,
    /// (first piece id in the lake-shore section, piece count).
    pub rings: Vec<(u32, u32)>,
    /// Absolute end of the section (triangle data is read up to it).
    pub end: usize,
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct PlaceRec {
    pub x: i32,
    pub y: i32,
    pub rank: u8,
    pub kind: u16,
    pub name_at: u32,
    pub name_len: u32,
}

pub(crate) struct Places {
    pub kinds: Vec<String>,
    pub list: Vec<PlaceRec>,
    pub names: String,
}

/// The map file and whatever of it has been parsed so far.
pub struct Map<'a> {
    pub(crate) data: &'a [u8],
    toc: Option<Vec<Toc>>,
    pub(crate) lines: Vec<Option<LineSection>>,
    pub(crate) fills: Vec<Option<FillSection>>,
    pub(crate) places: Option<Places>,
    sections_read: usize,
}

impl Map<'static> {
    /// The map built into the program (nothing parsed yet).
    pub fn builtin() -> Self {
        Map::new(crate::BUILTIN)
    }
}

fn in_range(x: i64, y: i64) -> bool {
    (-XMAX..=XMAX).contains(&x) && (-YMAX..=YMAX).contains(&y)
}

impl<'a> Map<'a> {
    /// A reader over `data`; nothing is parsed (or allocated) until a view
    /// is asked for.
    pub fn new(data: &'a [u8]) -> Self {
        Map { data, toc: None, lines: Vec::new(), fills: Vec::new(), places: None, sections_read: 0 }
    }

    /// Sections parsed so far.
    pub fn sections_read(&self) -> usize {
        self.sections_read
    }

    /// Heap bytes held by what has been parsed (0 before the first view).
    pub fn bytes_held(&self) -> usize {
        use std::mem::size_of;
        let mut b = self.toc.as_ref().map_or(0, |t| t.capacity() * size_of::<Toc>());
        b += self.lines.capacity() * size_of::<Option<LineSection>>();
        for s in self.lines.iter().flatten() {
            b += s.pieces.capacity() * size_of::<Piece>() + (s.cell_start.capacity() + s.cell_ids.capacity()) * 4;
        }
        b += self.fills.capacity() * size_of::<Option<FillSection>>();
        for f in self.fills.iter().flatten() {
            b += f.polys.capacity() * size_of::<Poly>() + f.rings.capacity() * 8;
        }
        if let Some(p) = &self.places {
            b += p.list.capacity() * size_of::<PlaceRec>() + p.names.capacity();
            b += p.kinds.iter().map(|k| k.capacity() + size_of::<String>()).sum::<usize>();
        }
        b
    }

    fn toc(&mut self) -> Result<&[Toc]> {
        if self.toc.is_none() {
            let mut c = Cur::new(self.data, 0);
            if c.bytes(8)? != b"ETEREMAP" {
                return Err(Error::BadMagic);
            }
            let ver = c.u16()?;
            if ver != 1 {
                return Err(Error::Version(ver));
            }
            let n = c.u16()? as usize;
            let total = c.u32()? as usize;
            if total != self.data.len() {
                return Err(Error::Length);
            }
            if n > c.remaining() / 16 {
                return Err(Error::Truncated);
            }
            let mut t = Vec::with_capacity(n);
            for _ in 0..n {
                let tag: [u8; 4] = c.bytes(4)?.try_into().map_err(|_| Error::Truncated)?;
                let layer = c.u8()?;
                let level = c.u8()?;
                c.u16()?;
                let off = c.u32()? as usize;
                let len = c.u32()? as usize;
                if off.checked_add(len).is_none_or(|e| e > self.data.len()) {
                    return Err(Error::Malformed("section outside the file"));
                }
                t.push(Toc { tag, layer, level, off, len });
            }
            self.toc = Some(t);
            self.lines = (0..LINE_LAYERS * LEVELS).map(|_| None).collect();
            self.fills = (0..LEVELS).map(|_| None).collect();
        }
        Ok(self.toc.as_deref().unwrap_or(&[]))
    }

    fn find(&mut self, tag: &[u8; 4], layer: u8, level: u8) -> Result<Option<Toc>> {
        Ok(self.toc()?.iter().find(|t| &t.tag == tag && t.layer == layer && t.level == level).copied())
    }

    /// The `LINE` section of (layer, level), parsed on first use; `None`
    /// when the file has no such section.
    pub(crate) fn line(&mut self, layer: u8, level: u8) -> Result<Option<&LineSection>> {
        let i = layer as usize * LEVELS + level as usize;
        if (layer as usize) >= LINE_LAYERS || (level as usize) >= LEVELS {
            return Ok(None);
        }
        self.toc()?;
        if self.lines[i].is_none() {
            let Some(t) = self.find(b"LINE", layer, level)? else { return Ok(None) };
            let s = parse_line(self.data, t.off, t.len)?;
            self.sections_read += 1;
            self.lines[i] = Some(s);
        }
        Ok(self.lines[i].as_ref())
    }

    /// The lake `FILL` section of `level` (needs the lake-shore section).
    pub(crate) fn ensure_fill(&mut self, level: u8) -> Result<bool> {
        if (level as usize) >= LEVELS {
            return Ok(false);
        }
        self.toc()?;
        if self.fills[level as usize].is_some() {
            return Ok(true);
        }
        let Some(t) = self.find(b"FILL", crate::LAKES, level)? else { return Ok(false) };
        if self.line(crate::LAKES, level)?.is_none() {
            return Ok(false);
        }
        let shore = self.lines[crate::LAKES as usize * LEVELS + level as usize].as_ref().ok_or(Error::Malformed("lake shores"))?;
        let f = parse_fill(self.data, t.off, t.len, shore)?;
        self.sections_read += 1;
        self.fills[level as usize] = Some(f);
        Ok(true)
    }

    pub(crate) fn ensure_places(&mut self) -> Result<bool> {
        if self.places.is_some() {
            return Ok(true);
        }
        let Some(t) = self.find(b"PLAC", crate::PLACES, 255)? else { return Ok(false) };
        self.places = Some(parse_places(self.data, t.off, t.len)?);
        self.sections_read += 1;
        Ok(true)
    }

    pub(crate) fn line_ref(&self, layer: u8, level: u8) -> Option<&LineSection> {
        self.lines.get(layer as usize * LEVELS + level as usize)?.as_ref()
    }
}

fn parse_line(data: &[u8], off: usize, len: usize) -> Result<LineSection> {
    let s = &data[off..off + len];
    let mut c = Cur::new(s, 0);
    let step = i64::from(c.uv()?);
    if !(1..=1_000_000).contains(&step) {
        return Err(Error::Malformed("line step"));
    }
    let nk = c.uvs()?;
    if nk > c.remaining() {
        return Err(Error::Truncated);
    }
    for _ in 0..nk {
        c.str()?;
    }
    let ng = c.uvs()?;
    let np = c.uvs()?;
    let npt = c.uvs()?;
    if ng > c.remaining() / 3 || np > c.remaining() / 9 {
        return Err(Error::Truncated);
    }
    let mut groups = Vec::with_capacity(ng);
    let mut total: u64 = 0;
    for _ in 0..ng {
        let rank = c.u8()?;
        let kind = c.uvs()?;
        if kind >= nk {
            return Err(Error::Malformed("line kind"));
        }
        let count = c.uv()?;
        total += u64::from(count);
        groups.push((rank, count));
    }
    if total != np as u64 {
        return Err(Error::Malformed("group piece counts"));
    }
    let mut pieces = Vec::with_capacity(np);
    let (mut ax, mut ay) = (0i64, 0i64);
    let mut data_pos: u64 = 0;
    let mut sum_n: u64 = 0;
    let mut g = groups.iter().flat_map(|&(r, k)| std::iter::repeat_n(r, k as usize));
    for _ in 0..np {
        let n = c.uv()?;
        let wx = c.uv()?;
        let wy = c.uv()?;
        if !(2..=64).contains(&n) || wx > 32 || wy > 32 {
            return Err(Error::Malformed("piece header"));
        }
        ax += c.sv()?;
        ay += c.sv()?;
        let (x0, y0) = (ax * step, ay * step);
        if !in_range(x0, y0) {
            return Err(Error::Malformed("piece start"));
        }
        let mut e = [0i64; 4];
        for v in &mut e {
            *v = i64::from(c.uv()?) * step;
        }
        let bbox = [x0 - e[0], y0 - e[1], x0 + e[2], y0 + e[3]];
        if !in_range(bbox[0], bbox[1]) || !in_range(bbox[2], bbox[3]) {
            return Err(Error::Malformed("piece bounding box"));
        }
        let nbytes = (u64::from(wx + wy) * u64::from(n - 1)).div_ceil(8);
        let rank = g.next().ok_or(Error::Malformed("group piece counts"))?;
        pieces.push(Piece {
            x0: x0 as i32,
            y0: y0 as i32,
            bbox: bbox.map(|v| v as i32),
            data: u32::try_from(data_pos).map_err(|_| Error::Malformed("point data size"))?,
            n: n as u8,
            wx: wx as u8,
            wy: wy as u8,
            rank,
        });
        data_pos += nbytes;
        sum_n += u64::from(n);
    }
    if sum_n != npt as u64 {
        return Err(Error::Malformed("point count"));
    }
    let mut cell_start = Vec::with_capacity(NCELLS + 1);
    let mut cell_ids = Vec::new();
    cell_start.push(0u32);
    for _ in 0..NCELLS {
        let k = c.uvs()?;
        if k > c.remaining() {
            return Err(Error::Truncated);
        }
        let mut id: u64 = 0;
        for j in 0..k {
            let d = u64::from(c.uv()?);
            if j > 0 && d == 0 {
                return Err(Error::Malformed("index ids not ascending"));
            }
            id += d;
            if id >= np as u64 {
                return Err(Error::Malformed("index id"));
            }
            cell_ids.push(id as u32);
        }
        cell_start.push(cell_ids.len() as u32);
    }
    if c.p as u64 + data_pos != len as u64 {
        return Err(Error::Malformed("line section length"));
    }
    Ok(LineSection { step, pieces, cell_start, cell_ids, data_off: off + c.p, data_len: data_pos as usize })
}

impl LineSection {
    /// Appends the points of piece `i` (1e-5 degree units) to `out`.
    pub fn piece_points(&self, data: &[u8], i: usize, out: &mut Vec<[i32; 2]>) -> Result<()> {
        let p = self.pieces.get(i).ok_or(Error::Malformed("piece id"))?;
        let (wx, wy) = (u32::from(p.wx), u32::from(p.wy));
        let nb = ((wx + wy) as usize * (p.n as usize - 1)).div_ceil(8);
        let start = self.data_off + p.data as usize;
        let end = start + nb;
        if end > self.data_off + self.data_len || end > data.len() {
            return Err(Error::Truncated);
        }
        let bytes = &data[start..end];
        let (mut x, mut y) = (i64::from(p.x0), i64::from(p.y0));
        out.push([p.x0, p.y0]);
        let mut pos = 0usize;
        let read = |pos: usize, w: u32| -> i64 {
            if w == 0 {
                return 0;
            }
            let (b, sh) = (pos / 8, pos % 8);
            let mut acc: u64 = 0;
            for k in 0..5 {
                acc |= u64::from(bytes.get(b + k).copied().unwrap_or(0)) << (8 * k);
            }
            let v = (acc >> sh) & ((1u64 << w) - 1);
            ((v >> 1) as i64) ^ -((v & 1) as i64)
        };
        for _ in 1..p.n {
            let dx = read(pos, wx);
            pos += wx as usize;
            let dy = read(pos, wy);
            pos += wy as usize;
            x += dx * self.step;
            y += dy * self.step;
            if !in_range(x, y) {
                return Err(Error::Malformed("point outside the world"));
            }
            out.push([x as i32, y as i32]);
        }
        Ok(())
    }
}

fn parse_fill(data: &[u8], off: usize, len: usize, shore: &LineSection) -> Result<FillSection> {
    let s = &data[off..off + len];
    let mut c = Cur::new(s, 0);
    let npoly = c.uvs()?;
    if npoly > c.remaining() / 4 {
        return Err(Error::Truncated);
    }
    let mut polys = Vec::with_capacity(npoly);
    let mut rings = Vec::new();
    let mut first: i64 = 0;
    for _ in 0..npoly {
        let rank = c.u8()?;
        let nr = c.uvs()?;
        if nr == 0 || nr > c.remaining() / 2 {
            return Err(Error::Malformed("ring count"));
        }
        let ring0 = rings.len() as u32;
        let mut bbox = [i32::MAX, i32::MAX, i32::MIN, i32::MIN];
        let mut nverts: u64 = 0;
        for _ in 0..nr {
            first += c.sv()?;
            let count = i64::from(c.uv()?);
            if first < 0 || count < 1 || first + count > shore.pieces.len() as i64 {
                return Err(Error::Malformed("ring pieces"));
            }
            let mut rv: u64 = 0;
            for q in &shore.pieces[first as usize..(first + count) as usize] {
                rv += u64::from(q.n);
                bbox = [bbox[0].min(q.bbox[0]), bbox[1].min(q.bbox[1]), bbox[2].max(q.bbox[2]), bbox[3].max(q.bbox[3])];
            }
            // Joints once, closing point dropped.
            let v = rv - (count as u64 - 1) - 1;
            if v < 3 {
                return Err(Error::Malformed("ring too short"));
            }
            nverts += v;
            rings.push((first as u32, count as u32));
        }
        let ntri = c.uvs()?;
        if ntri > c.remaining() / 3 {
            return Err(Error::Truncated);
        }
        let tri_off = (off + c.p) as u32;
        for _ in 0..3 * ntri {
            c.uv()?;
        }
        polys.push(Poly {
            rank,
            bbox,
            ring0,
            nrings: nr as u32,
            nverts: u32::try_from(nverts).map_err(|_| Error::Malformed("vertex count"))?,
            tri_off,
            ntri: ntri as u32,
        });
    }
    if c.p != len {
        return Err(Error::Malformed("fill section length"));
    }
    Ok(FillSection { polys, rings, end: off + len })
}

impl FillSection {
    /// Vertices (1e-5 degree) of polygon `k` into `verts`, its triangles
    /// (indices into `verts` as returned) into `tris`.
    pub fn polygon(&self, data: &[u8], shore: &LineSection, k: usize, verts: &mut Vec<[i32; 2]>, tris: &mut Vec<[u32; 3]>) -> Result<()> {
        let p = self.polys.get(k).ok_or(Error::Malformed("polygon id"))?;
        verts.clear();
        tris.clear();
        let mut tmp = Vec::with_capacity(64);
        let rings = self.rings.get(p.ring0 as usize..(p.ring0 + p.nrings) as usize).ok_or(Error::Malformed("rings"))?;
        for &(first, count) in rings {
            let start = verts.len();
            for q in first..first + count {
                tmp.clear();
                shore.piece_points(data, q as usize, &mut tmp)?;
                let skip = usize::from(q != first);
                if skip == 1 && verts.last() != tmp.first() {
                    return Err(Error::Malformed("ring pieces do not join"));
                }
                verts.extend_from_slice(&tmp[skip..]);
            }
            if verts.len() < start + 4 || verts[start] != verts[verts.len() - 1] {
                return Err(Error::Malformed("ring not closed"));
            }
            verts.pop();
        }
        if verts.len() != p.nverts as usize {
            return Err(Error::Malformed("vertex count"));
        }
        let mut c = Cur::new(&data[..self.end], p.tri_off as usize);
        let nv = i64::from(p.nverts);
        let mut a: i64 = 0;
        tris.reserve(p.ntri as usize);
        for _ in 0..p.ntri {
            a += c.sv()?;
            let b = a + c.sv()?;
            let cc = a + c.sv()?;
            if [a, b, cc].iter().any(|&v| v < 0 || v >= nv) {
                return Err(Error::Malformed("triangle index"));
            }
            tris.push([a as u32, b as u32, cc as u32]);
        }
        Ok(())
    }
}

fn parse_places(data: &[u8], off: usize, len: usize) -> Result<Places> {
    let s = &data[off..off + len];
    let mut c = Cur::new(s, 0);
    let nk = c.uvs()?;
    if nk > c.remaining() || nk > u16::MAX as usize {
        return Err(Error::Truncated);
    }
    let mut kinds = Vec::with_capacity(nk);
    for _ in 0..nk {
        kinds.push(c.str()?.to_string());
    }
    let n = c.uvs()?;
    if n > c.remaining() / 7 {
        return Err(Error::Truncated);
    }
    let mut list = Vec::with_capacity(n);
    let mut names = String::new();
    let (mut x, mut y) = (0i64, 0i64);
    for _ in 0..n {
        x += c.sv()?;
        y += c.sv()?;
        if !in_range(x, y) {
            return Err(Error::Malformed("place position"));
        }
        let rank = c.u8()?;
        let kind = c.uvs()?;
        if kind >= nk {
            return Err(Error::Malformed("place kind"));
        }
        c.uv()?;
        let it = c.str()?;
        let alt = c.str()?;
        // The interface is English: Natural Earth's own name ("Munich") when
        // it differs from the Italian one, else the Italian one.
        let name = if alt.is_empty() { it } else { alt };
        list.push(PlaceRec { x: x as i32, y: y as i32, rank, kind: kind as u16, name_at: names.len() as u32, name_len: name.len() as u32 });
        names.push_str(name);
    }
    if c.p != len {
        return Err(Error::Malformed("places section length"));
    }
    Ok(Places { kinds, list, names })
}

impl Places {
    pub fn name(&self, p: &PlaceRec) -> &str {
        self.names.get(p.name_at as usize..(p.name_at + p.name_len) as usize).unwrap_or("")
    }
}
