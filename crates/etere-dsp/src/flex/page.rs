//! The content of a FLEX frame: block information, addresses, vectors,
//! messages, and the messages sent in fragments.
//!
//! The 88 words of a phase: block information (1 to 4 words), addresses,
//! one vector per address word, messages. Nothing is reported from a word
//! the code could not correct, from a vector whose 4-bit check is wrong or
//! from a message whose check character is wrong. What has no check of its
//! own (addresses, the messages held in a vector) must be a word read with
//! at most one corrected bit, or a sure one (see [`super::word`]).

use super::word::{check4, groups, Word};

/// Numeric characters; code 10 is spare.
const NUMERIC: &[u8; 16] = b"0123456789?U -][";
/// Fragments: messages open at the same time, seconds between two pieces.
const MAX_OPEN: usize = 16;
const MAX_GAP_S: f64 = 240.0;
/// Seconds in the 15 cycles of 128 frames after which the numbers repeat.
const HOUR_S: f64 = 3600.0;

/// What a page says.
#[derive(Clone, Debug, PartialEq)]
pub enum Body {
    /// Text; the missing pieces of an incomplete one are "[...]".
    Text(String),
    Numeric(String),
    /// `bits` bits, four per hexadecimal digit in order of transmission
    /// (the first of the four is the least significant).
    Binary { bits: usize, hex: String },
    /// Type "secure": only its length in words, the content is not kept.
    Secure { words: usize },
    /// Call without a message: source of the call, message number if sent.
    Tone { source: u8, number: Option<u8> },
    /// Instruction to the pager: its type and value.
    Instruction { kind: u8, value: u16 },
    /// Identifier of the network for the pagers that travel, on a network
    /// address.
    Roaming,
}

/// One page.
#[derive(Clone, Debug, PartialEq)]
pub struct Page {
    /// Pager number (capcode).
    pub number: u64,
    pub body: Body,
    /// Fragments missing, or the signature of the whole not matching.
    pub incomplete: bool,
}

/// Block information that is not about the layout of the frame.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Info {
    pub kind: u8,
    pub value: u16,
    trusted: bool,
}

impl Info {
    pub fn trusted(&self) -> bool {
        self.trusted
    }
}

/// A piece of a message that can be sent in fragments.
#[derive(Clone, Debug, PartialEq)]
pub struct Fragment {
    pub number: u64,
    /// The message goes on in another fragment.
    pub more: bool,
    /// 3 in the first one, then 0, 1, 2, 0 ...
    pub index: u8,
    /// Message number.
    pub message: u8,
    pub piece: Piece,
}

#[derive(Clone, Debug, PartialEq)]
pub enum Piece {
    /// The characters without the final fill (ETX), and the signature (first
    /// fragment only).
    Text { signature: Option<u8>, chars: Vec<u8> },
    /// The bits as sent, fill included; `first`: blocking length, signature.
    Binary { first: Option<(u8, u8)>, bits: Vec<u8> },
    Secure { words: usize },
}

/// What one phase holds, in the order of its addresses.
#[derive(Clone, Debug, PartialEq)]
pub enum Found {
    Page(Page, Layout),
    Fragment(Fragment),
}

/// How a page was sent (for the machine lines).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Layout {
    Numeric,
    SpecialNumeric,
    /// Numbered numeric: the message number.
    Numbered(u8),
    /// Held in the vector.
    Vector,
}

/// The content of one phase.
#[derive(Default)]
pub struct Phase {
    pub info: Vec<Info>,
    pub found: Vec<Found>,
    /// Messages with a good vector whose words or check character are not.
    pub failed: usize,
    /// The block information word could not be read.
    pub lost: bool,
}

/// The pager number of a one- or two-word address (None: not a page's).
fn number(a: u32, b: Option<u32>) -> Option<u64> {
    let (a, wide) = (a as u64, 32_768u64);
    let Some(b) = b.map(u64::from) else { return Some(a - wide) };
    let one = (1..=0x8000).contains(&a);
    let two = (0x1F_7FFF..=0x1F_FFFE).contains(&a);
    if one && (0x1F_7FFF..=0x1F_FFFE).contains(&b) {
        Some(a + (2_097_151 - b) * wide + 2_068_480)
    } else if one && (0x1E_0001..=0x1F_0000).contains(&b) {
        Some(a - 1 + (b - 1_933_312) * wide + 2_068_481)
    } else if two && (0x1E_0001..=0x1E_8000).contains(&b) {
        Some(a - 2_064_383 + (b - 1_867_776) * wide + 2_068_479)
    } else {
        None
    }
}

/// Addresses of the networks themselves (roaming).
fn network(a: u32) -> bool {
    (0x1F_6800..=0x1F_77FF).contains(&a)
}

fn bits(words: &[u32]) -> impl Iterator<Item = u8> + '_ {
    words.iter().flat_map(|w| (0..21).map(move |i| (w >> i & 1) as u8))
}

fn nibbles(b: &[u8]) -> impl Iterator<Item = u8> + '_ {
    b.chunks(4).map(|c| c.iter().enumerate().fold(0, |a, (k, &b)| a | b << k))
}

fn digits(words: &[u32], skip: usize) -> String {
    let b: Vec<u8> = bits(words).skip(skip).collect();
    let whole = b.len() / 4 * 4;
    let s: String = nibbles(&b[..whole]).map(|v| NUMERIC[v as usize] as char).collect();
    s.trim_end().to_string()
}

/// Reads one phase.
pub fn phase(w: &[Option<Word>]) -> Phase {
    let mut out = Phase::default();
    let word = |k: usize| w.get(k).copied().flatten();
    let Some(head) = word(0) else {
        out.lost = true;
        return out;
    };
    let head = head.data;
    if head == 0 || head == 0x1F_FFFF {
        // Nothing sent in this phase.
        return out;
    }
    if !check4(head) {
        out.lost = true;
        return out;
    }
    let first = (head >> 8 & 3) as usize + 1;
    let vectors = (head >> 10 & 63) as usize;
    for k in 1..first {
        if let Some(i) = word(k).filter(|i| check4(i.data)) {
            out.info.push(Info { kind: (i.data >> 4 & 7) as u8, value: (i.data >> 7) as u16, trusted: i.sure });
        }
    }
    let mut k = first;
    while k < vectors {
        let at = k;
        k += 1;
        let Some(a) = word(at) else { continue };
        let long = (1..=0x8000).contains(&a.data) || (0x1F_7FFF..=0x1F_FFFE).contains(&a.data);
        let mut second = None;
        if long {
            second = word(k).filter(|_| k < vectors);
            k += 1;
            if second.is_none() {
                continue;
            }
        } else if a.data == 0 || a.data == 0x1F_FFFF || (0x1E_0001..=0x1F_0000).contains(&a.data) {
            continue;
        }
        if !a.sure || second.is_some_and(|b| !b.sure) {
            continue;
        }
        let Some(n) = number(a.data, second.map(|b| b.data)) else { continue };
        let at = vectors + at - first;
        let Some(v) = word(at).filter(|v| check4(v.data)) else { continue };
        match message(&word, n, network(a.data), v, long.then_some(at + 1)) {
            Some(Ok(f)) => out.found.push(f),
            Some(Err(())) => out.failed += 1,
            None => {}
        }
    }
    out
}

/// The message of a vector: `Err` if it cannot be read, None if there is
/// nothing to say. `extra`: place of the second vector word of a long
/// address, the first word of its message.
fn message(word: &impl Fn(usize) -> Option<Word>, number: u64, network: bool, v: Word, extra: Option<usize>) -> Option<Result<Found, ()>> {
    let (kind, d) = (v.data >> 4 & 7, v.data >> 7);
    let page = |body: Body, l: Layout| Some(Ok(Found::Page(Page { number, body, incomplete: false }, l)));
    match kind {
        // Held in the vector, whose only check is of four bits.
        1 | 2 if !v.sure => return None,
        1 => return page(Body::Instruction { kind: (d & 7) as u8, value: (d >> 3) as u16 }, Layout::Vector),
        2 => {
            let d = d >> 2;
            return match v.data >> 7 & 3 {
                0 if network => page(Body::Roaming, Layout::Vector),
                0 => {
                    let mut c: Vec<u32> = (0..3).map(|k| d >> (4 * k) & 15).collect();
                    if let Some(x) = extra {
                        let Some(x) = word(x).filter(|w| w.sure) else { return Some(Err(())) };
                        c.extend((0..5).map(|k| x.data >> (4 * k) & 15));
                    }
                    let s: String = c.into_iter().map(|c| NUMERIC[c as usize] as char).collect();
                    page(Body::Numeric(s.trim_end().into()), Layout::Vector)
                }
                1 => page(Body::Tone { source: (d & 7) as u8, number: None }, Layout::Vector),
                2 => page(Body::Tone { source: (d & 7) as u8, number: Some((d >> 3 & 63) as u8) }, Layout::Vector),
                _ => None,
            };
        }
        _ => {}
    }
    let numeric = matches!(kind, 3 | 4 | 7);
    let start = (d & 127) as usize;
    let count = if numeric { (d >> 7 & 7) as usize + 1 } else { (d >> 7) as usize };
    if count == 0 {
        return Some(Err(()));
    }
    let places = extra.into_iter().chain(start..).take(count);
    let mut m = Vec::with_capacity(count);
    let mut doubtful = 0;
    for p in places {
        let Some(x) = word(p) else { return Some(Err(())) };
        doubtful += !x.sure as usize;
        m.push(x.data);
    }
    let sum = |mask: u32| groups(m[0] & !mask) + m[1..].iter().map(|&w| groups(w)).sum::<u32>();
    if numeric {
        let q = sum(3) & 255;
        let q = !((q & 63) + (q >> 6)) & 63;
        // The six bits of this check are few for words corrected twice.
        if q != (v.data >> 17 | (m[0] & 3) << 4) || doubtful > 1 {
            return Some(Err(()));
        }
        return match kind {
            3 => page(Body::Numeric(digits(&m, 2)), Layout::Numeric),
            4 => page(Body::Numeric(digits(&m, 2)), Layout::SpecialNumeric),
            _ => page(Body::Numeric(digits(&m, 10)), Layout::Numbered((m[0] >> 2 & 63) as u8)),
        };
    }
    let (mask, h) = if kind == 6 { (0xFFF, 12) } else { (0x3FF, 10) };
    if !sum(mask) & mask != m[0] & mask || doubtful > 3 {
        return Some(Err(()));
    }
    let index = (m[0] >> (h + 1) & 3) as u8;
    let piece = match kind {
        0 => Piece::Secure { words: count - 1 },
        5 => {
            let mut c: Vec<u8> = m[1..].iter().flat_map(|w| (0..3).map(move |k| (w >> (7 * k) & 127) as u8)).collect();
            let signature = (index == 3 && !c.is_empty()).then(|| c.remove(0));
            while c.last() == Some(&3) {
                c.pop();
            }
            Piece::Text { signature, chars: c }
        }
        _ => {
            let first = if index == 3 {
                let Some(&s) = m.get(1) else { return Some(Err(())) };
                Some(((s >> 4 & 15) as u8, (s >> 13) as u8))
            } else {
                None
            };
            Piece::Binary { first, bits: bits(&m[1 + first.is_some() as usize..]).collect() }
        }
    };
    Some(Ok(Found::Fragment(Fragment { number, more: m[0] >> h & 1 != 0, index, message: (m[0] >> (h + 3) & 63) as u8, piece })))
}

/// The bits of a binary message without the fill: a run of equal bits, the
/// opposite of the last bit sent.
fn unfilled(b: &[u8]) -> &[u8] {
    let z = b.last().copied().unwrap_or(0);
    &b[..b.iter().rposition(|&x| x != z).map_or(0, |i| i + 1)]
}

/// Hexadecimal digits of bits in order of transmission.
fn hex(b: &[u8]) -> String {
    nibbles(b).map(|v| char::from_digit(v as u32, 16).unwrap_or('?')).collect()
}

/// Characters as shown: line ends as "|" (as in POCSAG), other control
/// characters by their code, the fill not at all.
fn shown(chars: &[u8]) -> String {
    let mut s = String::with_capacity(chars.len());
    for &c in chars {
        match c {
            0x20..=0x7E => s.push(c as char),
            b'\n' | b'\r' => s.push('|'),
            0 | 0x03 | 0x04 | 0x17 => {}
            _ => s.push_str(&format!("<{c:02X}>")),
        }
    }
    s
}

impl Found {
    /// Its machine line, from the pager's number on:
    /// `number;kind;C;F;N;content`.
    pub fn machine(&self) -> String {
        match self {
            Found::Page(p, l) => {
                let (kind, content) = match (&p.body, l) {
                    (Body::Numeric(s), Layout::SpecialNumeric) => ("nums", s.clone()),
                    (Body::Numeric(s), Layout::Numbered(_)) => ("numn", s.clone()),
                    (Body::Numeric(s), Layout::Vector) => ("snum", s.clone()),
                    (Body::Numeric(s), Layout::Numeric) => ("num", s.clone()),
                    (Body::Tone { source, .. }, _) => ("tone", source.to_string()),
                    (Body::Instruction { kind, value }, _) => ("instr", format!("{kind}:{value}")),
                    _ => ("net", "-".into()),
                };
                let n = match (&p.body, l) {
                    (Body::Tone { number: Some(n), .. }, _) | (_, Layout::Numbered(n)) => n.to_string(),
                    _ => "-".into(),
                };
                format!("{};{kind};-;-;{n};{content}", p.number)
            }
            Found::Fragment(f) => {
                let (kind, content) = match &f.piece {
                    Piece::Secure { .. } => ("secure", "-".to_string()),
                    Piece::Text { signature, chars } => {
                        let s = signature.map_or("-".to_string(), |s| format!("{s:02x}"));
                        ("text", format!("{s}:{}", chars.iter().map(|c| format!("{c:02x}")).collect::<String>()))
                    }
                    Piece::Binary { first, bits } => {
                        let mut b = unfilled(bits).to_vec();
                        let fill = bits.last().copied().unwrap_or(0);
                        while !b.len().is_multiple_of(4) {
                            b.push(fill);
                        }
                        ("bin", format!("{}:{}", first.map_or("-".to_string(), |f| f.0.to_string()), hex(&b)))
                    }
                };
                format!("{};{kind};{};{};{};{content}", f.number, f.more as u8, f.index, f.message)
            }
        }
    }
}

/// A message being put together.
struct Pending {
    number: u64,
    message: u8,
    /// The pieces, None where one or more are missing.
    pieces: Vec<Option<Piece>>,
    last: u8,
    /// When the last piece came.
    time: f64,
}

/// The messages in fragments, by pager and message number.
#[derive(Default)]
pub struct Fragments {
    open: Vec<Pending>,
}

fn same_kind(a: &Piece, b: &Piece) -> bool {
    std::mem::discriminant(a) == std::mem::discriminant(b)
}

impl Fragments {
    /// A fragment received at `time` (s, hours beyond the first may be
    /// missing): appends to `out` the pages that are finished.
    pub fn push(&mut self, f: Fragment, time: f64, out: &mut Vec<Page>) {
        let known = self.open.iter().position(|p| p.number == f.number && p.message == f.message && p.pieces.iter().flatten().all(|q| same_kind(q, &f.piece)));
        let mut p = match (known, f.index) {
            // The first one: whatever was open under this number is over.
            (Some(i), 3) => {
                if self.open[i].pieces.len() == 1 && self.open[i].pieces[0].as_ref() == Some(&f.piece) {
                    // The same first piece sent again.
                    self.open[i].time = time;
                    return;
                }
                out.push(self.open.remove(i).page());
                Pending::new(&f, time)
            }
            (None, 3) => Pending::new(&f, time),
            (Some(i), k) => {
                let mut p = self.open.remove(i);
                if k == p.last && p.pieces.last().is_some_and(|q| q.as_ref() == Some(&f.piece)) {
                    // Sent again.
                    p.time = time;
                    self.open.push(p);
                    return;
                }
                if k != if p.last == 3 { 0 } else { (p.last + 1) % 3 } {
                    p.pieces.push(None);
                }
                p
            }
            (None, _) => {
                let mut p = Pending::new(&f, time);
                p.pieces.push(None);
                p
            }
        };
        p.pieces.push(Some(f.piece));
        p.last = f.index;
        p.time = time;
        if !f.more {
            out.push(p.page());
            return;
        }
        if self.open.len() >= MAX_OPEN {
            out.push(self.open.remove(0).page());
        }
        self.open.push(p);
    }

    /// The messages whose next piece is too late at `time`: given as they
    /// are.
    pub fn expire(&mut self, time: f64, out: &mut Vec<Page>) {
        while let Some(i) = self.open.iter().position(|p| time - p.time > MAX_GAP_S) {
            out.push(self.open.remove(i).page());
        }
    }

    /// The seconds between two frames by their numbers in the hour, given
    /// the time that passed for sure: the smallest agreeing with both.
    pub fn elapsed(passed: f64, from: u32, to: u32) -> f64 {
        let d = (to as f64 - from as f64) * super::rx::FRAME_S;
        let d = d.rem_euclid(HOUR_S);
        if d + 2.0 < passed { passed } else { d }
    }

    pub fn is_empty(&self) -> bool {
        self.open.is_empty()
    }
}

impl Pending {
    fn new(f: &Fragment, time: f64) -> Pending {
        Pending { number: f.number, message: f.message, pieces: Vec::new(), last: f.index, time }
    }

    /// The whole message, its signature checked.
    fn page(self) -> Page {
        let mut incomplete = self.pieces.iter().any(Option::is_none);
        let last = self.pieces.len().saturating_sub(1);
        let body = match self.pieces.iter().flatten().next() {
            Some(Piece::Secure { .. }) | None => Body::Secure {
                words: self.pieces.iter().flatten().map(|p| if let Piece::Secure { words } = p { *words } else { 0 }).sum(),
            },
            Some(Piece::Text { .. }) => {
                let (mut s, mut sum, mut sign) = (String::new(), 0u32, None);
                for p in &self.pieces {
                    match p {
                        Some(Piece::Text { signature, chars }) => {
                            sign = sign.or(*signature);
                            sum += chars.iter().map(|&c| c as u32).sum::<u32>();
                            s.push_str(&shown(chars));
                        }
                        _ => s.push_str("[...]"),
                    }
                }
                incomplete |= sign.is_none_or(|g| !sum & 127 != g as u32);
                Body::Text(s)
            }
            Some(Piece::Binary { .. }) => {
                let (mut b, mut head) = (Vec::new(), None);
                for (k, p) in self.pieces.iter().enumerate() {
                    if let Some(Piece::Binary { first, bits }) = p {
                        head = head.or(*first);
                        if k == last {
                            b.extend_from_slice(unfilled(bits));
                        } else {
                            // Stopped on the last whole character.
                            let c = head.map_or(1, |h| if h.0 == 0 { 16 } else { h.0 as usize });
                            b.extend_from_slice(&bits[..bits.len() / c * c]);
                        }
                    }
                }
                let sum: u32 = b.chunks(8).map(|c| c.iter().enumerate().fold(0, |a, (k, &x)| a | (x as u32) << k)).sum();
                incomplete |= head.is_none_or(|h| !sum & 255 != h.1 as u32);
                Body::Binary { bits: b.len(), hex: hex(&b).to_uppercase() }
            }
        };
        Page { number: self.number, body, incomplete }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn text(index: u8, more: bool, chars: &str, signature: Option<u8>) -> Fragment {
        Fragment { number: 7, more, index, message: 9, piece: Piece::Text { signature, chars: chars.bytes().collect() } }
    }

    fn signature(s: &str) -> Option<u8> {
        Some(!s.bytes().fold(0u8, u8::wrapping_add) & 127)
    }

    fn run(f: &[(Fragment, f64)]) -> Vec<Page> {
        let (mut q, mut out) = (Fragments::default(), Vec::new());
        for (f, t) in f {
            q.expire(*t, &mut out);
            q.push(f.clone(), *t, &mut out);
        }
        out
    }

    #[test]
    fn long_addresses() {
        // Worked by hand from the formulas of the manual.
        assert_eq!(number(34_567 + 32_768, None), Some(34_567));
        assert_eq!(number(1, Some(2_097_150)), Some(2_101_249));
        assert_eq!(number(1, Some(1_966_081)), Some(1_075_843_073));
        assert_eq!(number(0x1F_7FFF, Some(1_966_081)), Some(3_223_326_719));
        assert_eq!(number(0x1F_7FFF, Some(0x1F_8000)), None);
    }

    #[test]
    fn fragments_put_together() {
        let s = signature("ONE TWO THREE FOUR FIVE");
        let whole = [text(3, true, "ONE ", s), text(0, true, "TWO ", None), text(1, true, "THREE ", None), text(2, true, "FOUR ", None), text(0, false, "FIVE", None)];
        let at = |v: &[usize]| -> Vec<(Fragment, f64)> { v.iter().map(|&k| (whole[k].clone(), k as f64 * 30.0)).collect() };
        let p = run(&at(&[0, 1, 2, 3, 4]));
        assert_eq!(p, [Page { number: 7, body: Body::Text("ONE TWO THREE FOUR FIVE".into()), incomplete: false }]);
        // A piece sent twice counts once.
        assert_eq!(run(&at(&[0, 1, 1, 2, 3, 4])), p);
        let p = run(&at(&[0, 1, 3, 4]));
        assert_eq!(p, [Page { number: 7, body: Body::Text("ONE TWO [...]FOUR FIVE".into()), incomplete: true }]);
        let p = run(&at(&[3, 4]));
        assert_eq!(p, [Page { number: 7, body: Body::Text("[...]FOUR FIVE".into()), incomplete: true }]);
        // Three missing in a row: only the signature tells.
        let p = run(&at(&[0, 4]));
        assert_eq!(p, [Page { number: 7, body: Body::Text("ONE FIVE".into()), incomplete: true }]);
    }

    #[test]
    fn fragments_too_late_or_too_many() {
        let first = text(3, true, "ONE ", signature("ONE TWO"));
        let p = run(&[(first.clone(), 0.0), (text(0, false, "TWO", None), 241.0)]);
        assert_eq!(p.len(), 2);
        assert!(p.iter().all(|p| p.incomplete));
        assert_eq!(p[0].body, Body::Text("ONE ".into()));
        assert!(!run(&[(first.clone(), 0.0), (text(0, false, "TWO", None), 240.0)])[0].incomplete);
        let many: Vec<_> = (0..20).map(|k| (Fragment { number: k, ..first.clone() }, 0.0)).collect();
        let p = run(&many);
        assert_eq!(p.iter().map(|p| p.number).collect::<Vec<_>>(), [0, 1, 2, 3]);
    }

    #[test]
    fn binary_across_fragments() {
        // Characters of 4 bits: 21 bits hold five, one bit of fill.
        let f = |index, more, first, bits: Vec<u8>| Fragment { number: 7, more, index, message: 0, piece: Piece::Binary { first, bits } };
        let nib = |v: &[u8]| -> Vec<u8> { v.iter().flat_map(|x| (0..4).map(move |k| x >> k & 1)).collect() };
        let mut a = nib(&[1, 2, 3, 4, 15]);
        a.push(0);
        let mut b = nib(&[0, 0, 6]);
        b.extend([1; 9]);
        let sum = 0x21u32 + 0x43 + 0x0F + 0x60;
        let p = run(&[(f(3, true, Some((4, !sum as u8)), a), 0.0), (f(0, false, None, b), 2.0)]);
        assert_eq!(p, [Page { number: 7, body: Body::Binary { bits: 32, hex: "1234F006".into() }, incomplete: false }]);
    }

    #[test]
    fn time_between_frames() {
        assert_eq!(Fragments::elapsed(3.75, 40, 42), 3.75);
        // The receiver slept between two transmissions.
        assert_eq!(Fragments::elapsed(5.0, 40, 72), 60.0);
        // Across the hour, and numbers that do not agree with the clock.
        assert_eq!(Fragments::elapsed(1.875, 1919, 0), 1.875);
        assert_eq!(Fragments::elapsed(100.0, 40, 42), 100.0);
    }
}
