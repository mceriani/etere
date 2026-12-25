//! Pictures of a station (MOT slideshow, TS 101 499) out of its X-PAD: MSC
//! data groups (EN 300 401 clauses 5.3.3 and 7.4.5.1) and MOT objects in
//! header mode (EN 301 234). Objects are sent over and over in small
//! segments: these are kept by number, in any order and across repetitions,
//! so a picture joined halfway is whole at its next round. MOT directory
//! mode is not decoded, only counted.

use super::coding::crc16_ok;
use super::pad::LENGTH_CONTINUED;
use std::collections::BTreeMap;
use std::sync::Arc;

/// Largest body collected, octets.
const MAX_BODY: usize = 460_800;
const MAX_HEADER: usize = 8_192;
/// Segments of an object: with the size, bounds the memory.
const MAX_SEGMENTS: usize = 8_192;
/// Objects collected at once; one more, and the oldest goes.
const MAX_OBJECTS: usize = 2;

/// A picture as received.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Received {
    /// The name the station gives it (may be empty).
    pub name: String,
    /// "jpg" or "png".
    pub kind: &'static str,
    pub data: Arc<Vec<u8>>,
}

#[derive(Default)]
struct Segments {
    parts: BTreeMap<u16, Vec<u8>>,
    last: Option<u16>,
    bytes: usize,
}

impl Segments {
    /// False if the segment is not the one received before: another object
    /// under the same number.
    fn add(&mut self, num: u16, last: bool, d: &[u8]) -> bool {
        if self.parts.get(&num).is_some_and(|p| p != d) || self.last.is_some_and(|l| num > l || (last && num != l)) {
            return false;
        }
        if last {
            if self.parts.keys().next_back().is_some_and(|&k| k > num) {
                return false;
            }
            self.last = Some(num);
        }
        if !self.parts.contains_key(&num) {
            self.bytes += d.len();
            self.parts.insert(num, d.to_vec());
        }
        true
    }

    fn whole(&self) -> bool {
        // Numbers are distinct and none is above the last.
        self.last.is_some_and(|l| self.parts.len() == l as usize + 1)
    }

    fn join(&self) -> Vec<u8> {
        self.parts.values().flatten().copied().collect()
    }
}

#[derive(Default)]
struct Object {
    id: u16,
    header: Segments,
    body: Segments,
    /// From the header, once whole: body size, name.
    said: Option<(usize, String)>,
}

/// The last object completed: its repetitions are not collected again.
struct Done {
    id: u16,
    header: Vec<u8>,
    body: Arc<Vec<u8>>,
    /// Length of every segment but the last.
    step: usize,
}

/// Counts for the reports.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct MotStats {
    pub groups: u64,
    pub bad_groups: u64,
    /// Groups of MOT directory mode (not decoded).
    pub directory: u64,
}

/// Collects the pictures of one station.
#[derive(Default)]
pub struct Mot {
    /// Length indicator being received.
    indicator: Option<Vec<u8>>,
    /// Length of the data group that follows it.
    need: Option<usize>,
    group: Option<(Vec<u8>, usize)>,
    /// Oldest first.
    objects: Vec<Object>,
    done: Option<Done>,
    pub stats: MotStats,
}

impl Mot {
    /// Octets were lost: the data group being received cannot be whole. The
    /// segments received stay.
    pub fn lost(&mut self) {
        self.indicator = None;
        self.need = None;
        self.group = None;
    }

    /// Percentage received of the picture now arriving, once its size is
    /// known.
    pub fn progress(&self) -> Option<u8> {
        let o = self.objects.last()?;
        let size = o.said.as_ref()?.0;
        (size > 0).then(|| (100 * o.body.bytes / size).min(99) as u8)
    }

    /// Octets held.
    pub fn memory_bytes(&self) -> usize {
        self.objects.iter().map(|o| o.header.bytes + o.body.bytes + 64 * o.body.parts.len()).sum::<usize>() + self.done.as_ref().map_or(0, |d| d.body.len())
    }

    /// A sub-field of the X-PAD (application type 1, 12 or 13; the others are
    /// not for the pictures).
    pub fn subfield(&mut self, app: u8, d: &[u8]) -> Option<Received> {
        match app {
            1 | LENGTH_CONTINUED => {
                self.need = None;
                let mut v = if app == 1 { Vec::with_capacity(4) } else { self.indicator.take()? };
                v.extend_from_slice(d);
                match v.get(..4) {
                    Some(v) => self.need = crc16_ok(v).then(|| (v[0] as usize & 63) << 8 | v[1] as usize),
                    None => self.indicator = Some(v),
                }
                None
            }
            12 => {
                self.indicator = None;
                self.group = self.need.take().filter(|&n| n >= 4).map(|n| (Vec::with_capacity(n), n));
                self.add(d)
            }
            13 => self.add(d),
            _ => None,
        }
    }

    fn add(&mut self, d: &[u8]) -> Option<Received> {
        let (g, need) = self.group.as_mut()?;
        g.extend_from_slice(d);
        if g.len() < *need {
            return None;
        }
        let (mut g, need) = self.group.take()?;
        g.truncate(need);
        self.data_group(&g)
    }

    /// One MSC data group, CRC included.
    pub fn data_group(&mut self, g: &[u8]) -> Option<Received> {
        // The CRC is not optional here: nothing else says the group is right.
        if g.len() < 4 || g[0] & 0x40 == 0 || !crc16_ok(g) {
            self.stats.bad_groups += 1;
            return None;
        }
        self.stats.groups += 1;
        let kind = g[0] & 15;
        if kind == 6 || kind == 7 {
            self.stats.directory += 1;
        }
        if (kind != 3 && kind != 4) || g[0] & 0x30 != 0x30 {
            return None;
        }
        let d = &g[..g.len() - 2];
        let mut p = if g[0] & 0x80 != 0 { 4 } else { 2 };
        let s = d.get(p..p + 3)?;
        let (last, num, access) = (s[0] & 0x80 != 0, (s[0] as u16 & 0x7F) << 8 | s[1] as u16, s[2]);
        p += 3;
        if access & 0x10 == 0 || access & 15 < 2 {
            return None;
        }
        let id = d.get(p..p + 2)?;
        let id = (id[0] as u16) << 8 | id[1] as u16;
        p += (access & 15) as usize;
        // Segmentation header: 3 bits of repetitions, 13 of size.
        let h = d.get(p..p + 2)?;
        let size = (h[0] as usize & 31) << 8 | h[1] as usize;
        let seg = d.get(p + 2..p + 2 + size)?;
        self.segment(kind == 3, id, num, last, seg)
    }

    fn segment(&mut self, header: bool, id: u16, num: u16, last: bool, d: &[u8]) -> Option<Received> {
        if let Some(k) = self.done.as_ref().filter(|k| k.id == id) {
            let (all, at) = if header { (&k.header, 0) } else { (&*k.body, num as usize * k.step) };
            // A header in several segments is not compared.
            if all.get(at..at + d.len()) == Some(d) || (header && !(num == 0 && last)) {
                return None;
            }
            // The number is used again for something else.
            self.done = None;
        }
        let i = match self.objects.iter().position(|o| o.id == id) {
            Some(i) => i,
            None => {
                if self.objects.len() == MAX_OBJECTS {
                    self.objects.remove(0);
                }
                self.objects.push(Object { id, ..Default::default() });
                self.objects.len() - 1
            }
        };
        let o = &mut self.objects[i];
        let part = if header { &mut o.header } else { &mut o.body };
        if !part.add(num, last, d) {
            *o = Object { id, ..Default::default() };
            let part = if header { &mut o.header } else { &mut o.body };
            part.add(num, last, d);
        }
        if o.body.bytes > MAX_BODY || o.header.bytes > MAX_HEADER || o.body.parts.len() + o.header.parts.len() > MAX_SEGMENTS {
            self.objects.remove(i);
            return None;
        }
        if o.said.is_none() && o.header.whole() {
            o.said = read_header(&o.header.join());
            if o.said.as_ref().is_none_or(|s| s.0 > MAX_BODY) {
                self.objects.remove(i);
                return None;
            }
        }
        if !o.body.whole() || o.said.is_none() {
            return None;
        }
        let o = self.objects.remove(i);
        let (size, name) = o.said?;
        if o.body.bytes != size {
            return None;
        }
        let data = Arc::new(o.body.join());
        let step = o.body.parts.get(&0).map_or(0, Vec::len);
        self.done = Some(Done { id, header: o.header.join(), body: data.clone(), step });
        // Anything but a picture is let go (its repetitions too).
        let kind = crate::picture::kind(&data)?;
        Some(Received { name, kind, data })
    }
}

/// Body size and name from a MOT header (EN 301 234 clause 6).
fn read_header(h: &[u8]) -> Option<(usize, String)> {
    let c = h.get(..7)?;
    let body = (c[0] as usize) << 20 | (c[1] as usize) << 12 | (c[2] as usize) << 4 | c[3] as usize >> 4;
    let size = (c[3] as usize & 15) << 9 | (c[4] as usize) << 1 | c[5] as usize >> 7;
    let ext = h.get(7..size)?;
    let mut name = String::new();
    let mut i = 0;
    while let Some(&p) = ext.get(i) {
        i += 1;
        let n = match p >> 6 {
            0 => 0,
            1 => 1,
            2 => 4,
            _ => {
                let a = *ext.get(i)? as usize;
                i += 1;
                if a & 0x80 != 0 {
                    i += 1;
                    (a & 0x7F) << 8 | *ext.get(i - 1)? as usize
                } else {
                    a
                }
            }
        };
        let v = ext.get(i..i + n)?;
        i += n;
        // ContentName: character set, then the name.
        if p & 63 == 12 && n > 1 {
            name = super::text::decode_label(&v[1..], v[0] >> 4);
        }
    }
    Some((body, name))
}

/// The data groups of one picture (the synthetic transmitter and the tests):
/// header first, then the body in segments of `step` octets.
pub fn data_groups(id: u16, name: &str, data: &[u8], step: usize) -> Vec<Vec<u8>> {
    let mut h = Vec::new();
    let ext: Vec<u8> = [&[0xC0 | 12, name.len() as u8 + 1, 15 << 4], name.as_bytes()].concat();
    let (b, n) = (data.len(), 7 + ext.len());
    let sub = if data.starts_with(&[0xFF, 0xD8]) { 1u8 } else { 3 };
    // Content type 2: image.
    h.extend([(b >> 20) as u8, (b >> 12) as u8, (b >> 4) as u8, (b << 4) as u8 | (n >> 9) as u8, (n >> 1) as u8, (n << 7) as u8 | 2 << 1, sub]);
    h.extend(ext);
    let group = |kind: u8, num: usize, last: bool, d: &[u8]| {
        let mut g = vec![0x70 | kind, 0, (last as u8) << 7 | (num >> 8) as u8, num as u8, 0x12, (id >> 8) as u8, id as u8, (d.len() >> 8) as u8, d.len() as u8];
        g.extend_from_slice(d);
        let c = super::coding::crc16(&g);
        g.extend(c.to_be_bytes());
        g
    };
    let mut v = vec![group(3, 0, true, &h)];
    let n = data.len().div_ceil(step);
    v.extend(data.chunks(step).enumerate().map(|(i, d)| group(4, i, i + 1 == n, d)));
    v
}
