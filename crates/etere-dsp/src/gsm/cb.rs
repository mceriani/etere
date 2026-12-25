//! Public messages a cell broadcasts to every phone (cell broadcast):
//! blocks (TS 44.012 clause 3), pages (TS 23.041 clause 9.4.1.2), messages
//! and their text (TS 23.038 clauses 5, 6.1.2.2, 6.2.1).
//!
//! The channel is one 4-burst block per 51-multiframe (TS 45.002 clause 7
//! table 3): frames 8..11 of timeslot 0..3 (SDCCH/8 sub-channel 2) or
//! frames 32..35 of timeslot 0 on a combined cell (SDCCH/4 sub-channel 2).
//! Only those four bursts are ever demodulated on that timeslot. A block of
//! another protocol (LPD not 01) is counted by its first octet only and
//! dropped at once.

use super::msg::Cbch;
use super::CellInfo;

/// Where the public message channel is, as far as this program reads it.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum CbChannel {
    /// No SI 4 with a channel description (or SI 3 not read yet when the
    /// channel would share timeslot 0).
    #[default]
    NotAnnounced,
    Hopping,
    /// On another carrier (channel number).
    OtherCarrier(u16),
    /// A description this program does not read.
    Unexpected,
    /// Read: timeslot, training sequence, first frame of the block in the
    /// 51-multiframe (8 or 32).
    Read { timeslot: u8, tsc: u8, first: u8 },
}

impl CbChannel {
    /// The state in words for `--gsm-test`.
    pub fn words(&self) -> String {
        match *self {
            CbChannel::NotAnnounced => "not announced".into(),
            CbChannel::Hopping => "hopping: not read".into(),
            CbChannel::OtherCarrier(n) => format!("on {}: not read from this carrier", super::channel_text(n)),
            CbChannel::Unexpected => "described in an unexpected way: not read".into(),
            CbChannel::Read { timeslot, first, .. } => {
                let kind = if first == 8 { "SDCCH/8" } else { "SDCCH/4" };
                format!("read ({kind} sub-channel 2, timeslot {timeslot}, frames {}..{})", first, first + 3)
            }
        }
    }

    pub fn is_read(&self) -> bool {
        matches!(self, CbChannel::Read { .. })
    }
}

/// The channel from the description of SI 4, the control channel
/// configuration of SI 3 and the carrier read.
pub fn channel_from(cbch: Option<&Cbch>, combined: Option<bool>, carrier: Option<u16>) -> CbChannel {
    let Some(c) = cbch else { return CbChannel::NotAnnounced };
    if c.hopping {
        return CbChannel::Hopping;
    }
    // Channel type and TDMA offset (TS 44.018 10.5.2.5): 01TTT SDCCH/8, 001TT SDCCH/4.
    let first = match (c.channel_type, c.timeslot) {
        (0b01010, 0..=3) => 8,
        (0b00110, 0) => match combined {
            Some(true) => 32,
            Some(false) => return CbChannel::Unexpected,
            None => return CbChannel::NotAnnounced,
        },
        _ => return CbChannel::Unexpected,
    };
    match c.arfcn {
        Some(n) if Some(n) == carrier => CbChannel::Read { timeslot: c.timeslot, tsc: c.tsc, first },
        Some(n) => CbChannel::OtherCarrier(n),
        None => CbChannel::Unexpected,
    }
}

/// The channel of what has been read from a cell.
pub fn channel_of(info: &CellInfo, carrier: Option<u16>) -> CbChannel {
    let Some(si4) = &info.si4 else { return CbChannel::NotAnnounced };
    channel_from(si4.value.cbch.as_ref(), info.si3.as_ref().map(|s| s.value.control.combined()), carrier)
}

/// Basic (TB 0..3) or extended (TB 4..7) channel.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CbChan {
    Basic,
    Ext,
}

impl CbChan {
    pub fn label(self) -> &'static str {
        match self {
            CbChan::Basic => "basic",
            CbChan::Ext => "ext",
        }
    }
}

/// TB = (FN div 51) mod 8 (TS 45.002 6.5.4).
pub fn tb_of(fn_: u32) -> u8 {
    ((fn_ / 51) % 8) as u8
}

/// Kind of a block by its block type octet (TS 44.012 3.3.1).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CbKind {
    First,
    Second,
    Third,
    Fourth,
    Schedule,
    Null,
    Reserved,
    /// LPD not 01: another protocol.
    Other,
}

impl CbKind {
    pub fn of(block_type: u8) -> CbKind {
        if (block_type >> 5) & 3 != 1 {
            return CbKind::Other;
        }
        match block_type & 0x0F {
            0 => CbKind::First,
            1 => CbKind::Second,
            2 => CbKind::Third,
            3 => CbKind::Fourth,
            8 => CbKind::Schedule,
            15 => CbKind::Null,
            _ => CbKind::Reserved,
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            CbKind::First => "first",
            CbKind::Second => "second",
            CbKind::Third => "third",
            CbKind::Fourth => "fourth",
            CbKind::Schedule => "schedule",
            CbKind::Null => "null",
            CbKind::Reserved => "reserved",
            CbKind::Other => "other",
        }
    }

    /// Sequence number 0..3 of a message block.
    pub fn seq(self) -> Option<u8> {
        match self {
            CbKind::First => Some(0),
            CbKind::Second => Some(1),
            CbKind::Third => Some(2),
            CbKind::Fourth => Some(3),
            _ => None,
        }
    }
}

/// A block of the public message channel with a valid check. Octets are
/// kept only for the four message blocks.
#[derive(Clone, Debug, PartialEq)]
pub struct CbBlock {
    /// Frame number of the first burst.
    pub fn_: u32,
    /// Stream time of the first burst (s).
    pub time: f64,
    pub chan: CbChan,
    pub block_type: u8,
    pub kind: CbKind,
    pub octets: Option<[u8; 23]>,
}

impl CbBlock {
    /// The `--blocks` line; with `full` the octets of the message blocks.
    pub fn line(&self, full: bool) -> String {
        let mut s = format!("cb {} {:.4} {} {:02x} {}", self.fn_, self.time, self.chan.label(), self.block_type, self.kind.label());
        if let (true, Some(o)) = (full, &self.octets) {
            s.push(' ');
            s.push_str(&hex(o));
        }
        s
    }
}

pub fn hex(o: &[u8]) -> String {
    o.iter().map(|x| format!("{x:02x}")).collect()
}

/// A page (TS 23.041 9.4.1.2).
#[derive(Clone, Debug, PartialEq)]
pub struct CbPage {
    /// Frame number and stream time of its last block.
    pub fn_: u32,
    pub time: f64,
    pub chan: CbChan,
    pub id: u16,
    pub scope: u8,
    pub code: u16,
    pub update: u8,
    pub dcs: u8,
    /// Page number and total (a zero in either: 1 of 1).
    pub page: u8,
    pub total: u8,
    /// Content (82 octets, fewer when the last-block bit ended the page).
    pub content: Vec<u8>,
}

impl CbPage {
    /// From the octets of a page (6 header octets and the content); None
    /// when too short or the page number is above the total.
    pub fn parse(o: &[u8], fn_: u32, time: f64, chan: CbChan) -> Option<CbPage> {
        if o.len() < 6 {
            return None;
        }
        let (mut page, mut total) = (o[5] >> 4, o[5] & 0x0F);
        if page == 0 || total == 0 {
            (page, total) = (1, 1);
        }
        if page > total {
            return None;
        }
        Some(CbPage {
            fn_,
            time,
            chan,
            scope: o[0] >> 6,
            code: (((o[0] & 0x3F) as u16) << 4) | (o[1] >> 4) as u16,
            update: o[1] & 0x0F,
            id: u16::from_be_bytes([o[2], o[3]]),
            dcs: o[4],
            page,
            total,
            content: o[6..].to_vec(),
        })
    }

    /// The `--blocks` line; with `full` the content octets.
    pub fn line(&self, full: bool) -> String {
        let mut s = format!(
            "cbpage {} {:.4} id={} code={} update={} scope={} dcs={:02x} page={}/{}",
            self.fn_, self.time, self.id, self.code, self.update, self.scope, self.dcs, self.page, self.total
        );
        if full {
            s.push(' ');
            s.push_str(&hex(&self.content));
        }
        s
    }
}

/// The page being collected on one channel.
#[derive(Clone, Debug, Default)]
pub(super) struct Partial {
    octets: Vec<u8>,
    /// Multiframe (FN div 51) of the last block.
    last_mf: u32,
    next_seq: u8,
}

/// Page assembly, basic and extended channel independently.
#[derive(Clone, Debug, Default)]
pub struct Assembler {
    pub(super) partial: [Option<Partial>; 2],
}

fn idx(c: CbChan) -> usize {
    match c {
        CbChan::Basic => 0,
        CbChan::Ext => 1,
    }
}

impl Assembler {
    /// Drops the pages being collected (gap in the stream, new channel).
    pub fn reset(&mut self) {
        self.partial = [None, None];
    }

    /// A block with a failed check, or a block that is not a message
    /// block: the page being collected on that channel ends.
    pub fn end(&mut self, chan: CbChan) {
        self.partial[idx(chan)] = None;
    }

    /// A valid block of the channel with LPD 01, at frame `fn_` of its first
    /// burst. Returns the octets of a complete page (header and content).
    pub fn push(&mut self, fn_: u32, o: &[u8; 23]) -> Option<Vec<u8>> {
        let tb = tb_of(fn_);
        let chan = if tb < 4 { CbChan::Basic } else { CbChan::Ext };
        let slot = &mut self.partial[idx(chan)];
        let kind = CbKind::of(o[0]);
        let Some(seq) = kind.seq() else {
            if kind != CbKind::Reserved {
                // Schedule, null: another kind of block ends the page.
                *slot = None;
            }
            return None;
        };
        let mf = fn_ / 51;
        if seq != tb % 4 {
            *slot = None;
            return None;
        }
        if seq == 0 {
            *slot = Some(Partial { octets: Vec::with_capacity(88), last_mf: mf, next_seq: 0 });
        }
        // The next block of a page is in the next multiframe (the frame
        // number wraps after a whole number of 8-multiframe cycles).
        let next_mf = |m: u32| (m + 1) % (super::FN_MODULUS / 51);
        let in_place = matches!(slot.as_ref(), Some(p) if p.next_seq == seq && (seq == 0 || mf == next_mf(p.last_mf)));
        let Some(p) = slot.as_mut().filter(|_| in_place) else {
            *slot = None;
            return None;
        };
        p.octets.extend_from_slice(&o[1..]);
        p.last_mf = mf;
        p.next_seq = seq + 1;
        let last = o[0] & 0x10 != 0;
        if seq == 3 || last {
            return slot.take().map(|p| p.octets);
        }
        None
    }
}

/// Kind of a message's content.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum TextKind {
    #[default]
    Text,
    Data8,
    Compressed,
    NotRead,
}

impl TextKind {
    pub fn label(self) -> &'static str {
        match self {
            TextKind::Text => "text",
            TextKind::Data8 => "data8",
            TextKind::Compressed => "compressed",
            TextKind::NotRead => "not-read",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Alphabet {
    Gsm7,
    Ucs2,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Lang {
    Name(&'static str),
    /// Two letters before the text.
    Prefix,
}

const UNSPECIFIED: &str = "unspecified";

const LANG_0000: [&str; 16] = [
    "German",
    "English",
    "Italian",
    "French",
    "Spanish",
    "Dutch",
    "Swedish",
    "Danish",
    "Portuguese",
    "Finnish",
    "Norwegian",
    "Greek",
    "Turkish",
    "Hungarian",
    "Polish",
    UNSPECIFIED,
];

const LANG_0010: [&str; 5] = ["Czech", "Hebrew", "Arabic", "Russian", "Icelandic"];

/// The coding scheme (TS 23.038 clause 5): kind, alphabet, language.
fn coding(dcs: u8) -> (TextKind, Alphabet, Lang) {
    use Alphabet::*;
    let low = (dcs & 0x0F) as usize;
    let text7 = (TextKind::Text, Gsm7, Lang::Name(UNSPECIFIED));
    match dcs >> 4 {
        0 => (TextKind::Text, Gsm7, Lang::Name(LANG_0000[low])),
        1 => match low {
            0 => (TextKind::Text, Gsm7, Lang::Prefix),
            1 => (TextKind::Text, Ucs2, Lang::Prefix),
            _ => text7,
        },
        2 => (TextKind::Text, Gsm7, Lang::Name(LANG_0010.get(low).copied().unwrap_or(UNSPECIFIED))),
        // General data coding indication.
        4..=7 => {
            if dcs & 0x20 != 0 {
                (TextKind::Compressed, Gsm7, Lang::Name(UNSPECIFIED))
            } else {
                match (dcs >> 2) & 3 {
                    1 => (TextKind::Data8, Gsm7, Lang::Name(UNSPECIFIED)),
                    2 => (TextKind::Text, Ucs2, Lang::Name(UNSPECIFIED)),
                    // 00 default alphabet; 11 reserved = default alphabet.
                    _ => text7,
                }
            }
        }
        // User data header; I1 protocol; WAP.
        9 | 13 | 14 => (TextKind::NotRead, Gsm7, Lang::Name(UNSPECIFIED)),
        // Data coding / message handling: bit 2 = 8-bit data.
        15 => {
            if dcs & 0x04 != 0 {
                (TextKind::Data8, Gsm7, Lang::Name(UNSPECIFIED))
            } else {
                text7
            }
        }
        // Reserved groups: default alphabet, language unspecified.
        _ => text7,
    }
}

/// The 7-bit characters packed in `o` (TS 23.038 6.1.2.2): as many as fit.
pub fn unpack7(o: &[u8]) -> Vec<u8> {
    let n = o.len() * 8 / 7;
    (0..n)
        .map(|i| {
            let bit = i * 7;
            let (byte, sh) = (bit / 8, bit % 8);
            let mut v = (o[byte] >> sh) as u16;
            if sh > 1 {
                v |= (o[byte + 1] as u16) << (8 - sh);
            }
            (v & 0x7F) as u8
        })
        .collect()
}

/// GSM 7-bit default alphabet (TS 23.038 6.2.1).
const GSM7: [char; 128] = [
    '@', '\u{a3}', '$', '\u{a5}', '\u{e8}', '\u{e9}', '\u{f9}', '\u{ec}', '\u{f2}', '\u{c7}', '\n', '\u{d8}', '\u{f8}', '\r', '\u{c5}', '\u{e5}', //
    '\u{394}', '_', '\u{3a6}', '\u{393}', '\u{39b}', '\u{3a9}', '\u{3a0}', '\u{3a8}', '\u{3a3}', '\u{398}', '\u{39e}', ' ', '\u{c6}', '\u{e6}', '\u{df}', '\u{c9}', //
    ' ', '!', '"', '#', '\u{a4}', '%', '&', '\'', '(', ')', '*', '+', ',', '-', '.', '/', //
    '0', '1', '2', '3', '4', '5', '6', '7', '8', '9', ':', ';', '<', '=', '>', '?', //
    '\u{a1}', 'A', 'B', 'C', 'D', 'E', 'F', 'G', 'H', 'I', 'J', 'K', 'L', 'M', 'N', 'O', //
    'P', 'Q', 'R', 'S', 'T', 'U', 'V', 'W', 'X', 'Y', 'Z', '\u{c4}', '\u{d6}', '\u{d1}', '\u{dc}', '\u{a7}', //
    '\u{bf}', 'a', 'b', 'c', 'd', 'e', 'f', 'g', 'h', 'i', 'j', 'k', 'l', 'm', 'n', 'o', //
    'p', 'q', 'r', 's', 't', 'u', 'v', 'w', 'x', 'y', 'z', '\u{e4}', '\u{f6}', '\u{f1}', '\u{fc}', '\u{e0}',
];

/// Extension table (TS 23.038 6.2.1.1).
fn gsm7_ext(c: u8) -> Option<char> {
    Some(match c {
        // Page break: shown as a line break.
        0x0A => '\n',
        0x14 => '^',
        0x28 => '{',
        0x29 => '}',
        0x2F => '\\',
        0x3C => '[',
        0x3D => '~',
        0x3E => ']',
        0x40 => '|',
        0x65 => '\u{20ac}',
        _ => return None,
    })
}

/// Characters of 7-bit septets; escape 0x1B with the extension table. As
/// TS 23.038 6.2.1.1 says, a code the extension table does not have is
/// shown as the character of the main table, and a second escape (reserved
/// for another table) as a space; a lone escape at the end: a space.
pub fn gsm7_text(s: &[u8]) -> String {
    let mut out = String::with_capacity(s.len());
    let mut i = 0;
    while i < s.len() {
        let c = s[i] & 0x7F;
        if c == 0x1B {
            out.push(match s.get(i + 1).map(|&e| e & 0x7F) {
                Some(0x1B) | None => ' ',
                Some(e) => gsm7_ext(e).unwrap_or(GSM7[e as usize]),
            });
            i += 2;
        } else {
            out.push(GSM7[c as usize]);
            i += 1;
        }
    }
    out
}

/// UCS2 characters (big-endian pairs; an odd last octet is dropped).
pub fn ucs2_text(o: &[u8]) -> String {
    let units = o.as_chunks::<2>().0.iter().map(|p| u16::from_be_bytes(*p));
    char::decode_utf16(units).map(|r| r.unwrap_or('\u{fffd}')).collect()
}

/// Text of one page: (language letters if the coding puts them before the
/// text, text without the trailing carriage returns of the padding).
fn page_text(alpha: Alphabet, lang: Lang, content: &[u8]) -> (Option<String>, String) {
    let (prefix, mut text) = match (alpha, lang) {
        (Alphabet::Gsm7, Lang::Prefix) => {
            let s = unpack7(content);
            let n = s.len().min(2);
            let letters = gsm7_text(&s[..n]);
            // Two letters and a carriage return, then the text.
            (Some(letters), gsm7_text(&s[s.len().min(3)..]))
        }
        (Alphabet::Ucs2, Lang::Prefix) => {
            let n = content.len().min(2);
            let s = unpack7(&content[..n]);
            (Some(gsm7_text(&s[..s.len().min(2)])), ucs2_text(&content[n..]))
        }
        (Alphabet::Gsm7, _) => (None, gsm7_text(&unpack7(content))),
        (Alphabet::Ucs2, _) => (None, ucs2_text(content)),
    };
    while text.ends_with('\r') {
        text.pop();
    }
    (prefix, text)
}

/// Text of a message from its pages in order.
#[derive(Clone, Debug, PartialEq, Default)]
pub struct CbText {
    pub kind: TextKind,
    pub language: String,
    pub text: String,
}

impl CbText {
    pub fn chars(&self) -> usize {
        self.text.chars().count()
    }
}

pub fn decode_text(dcs: u8, pages: &[&[u8]]) -> CbText {
    let (kind, alpha, lang) = coding(dcs);
    let mut t = CbText { kind, language: UNSPECIFIED.into(), text: String::new() };
    if let Lang::Name(n) = lang {
        t.language = n.into();
    }
    if kind != TextKind::Text {
        return t;
    }
    for (i, p) in pages.iter().enumerate() {
        let (prefix, text) = page_text(alpha, lang, p);
        if let (0, Some(l)) = (i, prefix) {
            t.language = l;
        }
        t.text.push_str(&text);
    }
    t
}

/// A JSON string with every character outside printable ASCII as `\uXXXX`
/// (and the usual short escapes).
pub fn json_string(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 2);
    out.push('"');
    for c in s.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            '\u{8}' => out.push_str("\\b"),
            '\u{c}' => out.push_str("\\f"),
            ' '..='~' => out.push(c),
            _ => {
                let mut b = [0u16; 2];
                for u in c.encode_utf16(&mut b) {
                    out.push_str(&format!("\\u{u:04x}"));
                }
            }
        }
    }
    out.push('"');
    out
}

/// Words for a message identifier (TS 23.041 9.4.1.2.2), if any.
pub fn id_words(id: u16) -> Option<&'static str> {
    Some(match id {
        4352 => "earthquake warning",
        4353 => "tsunami warning",
        4354 => "earthquake and tsunami warning",
        4355 => "warning system test",
        4356 => "emergency warning",
        // Required monthly test, exercise (and the same for additional languages).
        4380 | 4393 => "public warning (monthly test)",
        4381 | 4394 => "public warning (exercise)",
        4357..=6399 => "public warning",
        _ => return None,
    })
}

/// One page of a stored message.
#[derive(Clone, Debug, PartialEq)]
pub struct PageRx {
    pub content: Vec<u8>,
    /// Times received.
    pub count: u32,
    pub time: f64,
}

/// A message: key (identifier, scope, message code).
#[derive(Clone, Debug, PartialEq)]
pub struct CbMessage {
    pub id: u16,
    pub scope: u8,
    pub code: u16,
    pub update: u8,
    pub dcs: u8,
    pub total: u8,
    pub pages: Vec<Option<PageRx>>,
    /// Order of listing (None while pages are missing).
    pub listed: Option<u64>,
    /// Stream time of the last page received.
    pub time: f64,
    /// Decoded content (set when listed).
    pub text: CbText,
}

impl CbMessage {
    pub fn complete(&self) -> bool {
        self.pages.iter().all(Option::is_some)
    }

    /// The smallest number of receptions among the pages.
    pub fn heard(&self) -> u32 {
        self.pages.iter().map(|p| p.as_ref().map_or(0, |p| p.count)).min().unwrap_or(0)
    }

    fn decode(&mut self) {
        let pages: Vec<&[u8]> = self.pages.iter().flatten().map(|p| p.content.as_slice()).collect();
        self.text = decode_text(self.dcs, &pages);
    }

    /// The summary line of `--gsm-test`; the text only with `full`.
    pub fn line(&self, full: bool) -> String {
        let mut s = format!(
            "public message: id={} code={} update={} scope={} dcs={:02x} pages={} heard={} language={} kind={} chars={}",
            self.id,
            self.code,
            self.update,
            self.scope,
            self.dcs,
            self.total,
            self.heard(),
            self.text.language,
            self.text.kind.label(),
            self.text.chars()
        );
        if full {
            s.push_str(" text=");
            s.push_str(&json_string(&self.text.text));
        }
        s
    }
}

/// Most messages listed and incomplete kept.
pub const MAX_LISTED: usize = 32;
pub const MAX_INCOMPLETE: usize = 16;

/// The messages read from the channel, and when its blocks were heard.
#[derive(Clone, Debug, PartialEq, Default)]
pub struct CbStore {
    pub messages: Vec<CbMessage>,
    next_order: u64,
    /// Stream time of the first and of the last valid block of the channel.
    pub first_valid: Option<f64>,
    pub last_valid: Option<f64>,
}

/// A message became listed (new key or new update).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CbListed {
    pub time: f64,
    pub id: u16,
    pub pages: u8,
}

impl CbStore {
    pub fn valid_block(&mut self, time: f64) {
        self.first_valid.get_or_insert(time);
        self.last_valid = Some(time);
    }

    /// Listed messages in the order they were first listed.
    pub fn listed(&self) -> Vec<&CbMessage> {
        let mut v: Vec<&CbMessage> = self.messages.iter().filter(|m| m.listed.is_some()).collect();
        v.sort_by_key(|m| m.listed);
        v
    }

    /// Stream time of the last page of any message.
    pub fn last_page(&self) -> Option<f64> {
        self.messages.iter().map(|m| m.time).fold(None, |a, t| Some(a.map_or(t, |a: f64| a.max(t))))
    }

    /// Adds a page; returns the listing when a message becomes listed.
    pub fn add(&mut self, p: &CbPage) -> Option<CbListed> {
        let key = |m: &CbMessage| (m.id, m.scope, m.code) == (p.id, p.scope, p.code);
        if let Some(i) = self.messages.iter().position(key) {
            let m = &self.messages[i];
            if (m.update, m.total, m.dcs) != (p.update, p.total, p.dcs) {
                self.messages.remove(i);
            }
        }
        let i = match self.messages.iter().position(key) {
            Some(i) => i,
            None => {
                self.messages.push(CbMessage {
                    id: p.id,
                    scope: p.scope,
                    code: p.code,
                    update: p.update,
                    dcs: p.dcs,
                    total: p.total,
                    pages: vec![None; p.total as usize],
                    listed: None,
                    time: p.time,
                    text: CbText::default(),
                });
                self.messages.len() - 1
            }
        };
        let m = &mut self.messages[i];
        m.time = p.time;
        let slot = &mut m.pages[p.page as usize - 1];
        let changed = match slot {
            Some(r) => {
                r.count += 1;
                r.time = p.time;
                let c = r.content != p.content;
                if c {
                    r.content.clone_from(&p.content);
                }
                c
            }
            None => {
                *slot = Some(PageRx { content: p.content.clone(), count: 1, time: p.time });
                true
            }
        };
        let mut listed = None;
        if m.complete() {
            if m.listed.is_none() {
                m.listed = Some(self.next_order);
                self.next_order += 1;
                m.decode();
                listed = Some(CbListed { time: p.time, id: m.id, pages: m.total });
            } else if changed {
                m.decode();
            }
        }
        self.bound();
        listed
    }

    fn bound(&mut self) {
        for listed in [true, false] {
            let max = if listed { MAX_LISTED } else { MAX_INCOMPLETE };
            while self.messages.iter().filter(|m| m.listed.is_some() == listed).count() > max {
                let oldest = self
                    .messages
                    .iter()
                    .enumerate()
                    .filter(|(_, m)| m.listed.is_some() == listed)
                    .min_by(|a, b| a.1.time.total_cmp(&b.1.time))
                    .map(|(i, _)| i);
                match oldest {
                    Some(i) => {
                        self.messages.remove(i);
                    }
                    None => break,
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Packs 7-bit characters as TS 23.038 6.1.2.2.
    fn pack7(s: &[u8]) -> Vec<u8> {
        let mut out = vec![0u8; (s.len() * 7).div_ceil(8)];
        for (i, &c) in s.iter().enumerate() {
            for b in 0..7 {
                if c >> b & 1 == 1 {
                    let k = i * 7 + b;
                    out[k / 8] |= 1 << (k % 8);
                }
            }
        }
        out
    }

    /// A page of 7-bit text padded with CR to 82 octets.
    fn page7(text: &[u8]) -> Vec<u8> {
        let mut s = text.to_vec();
        s.resize(93, 0x0D);
        let mut o = pack7(&s);
        o.resize(82, 0);
        o
    }

    #[test]
    fn unpack_plain_and_padding() {
        let o = page7(b"Hello");
        assert_eq!(o.len(), 82);
        let t = decode_text(0x0F, &[&o]);
        assert_eq!(t.text, "Hello");
        assert_eq!(t.chars(), 5);
        assert_eq!(t.language, "unspecified");
        // The classic example: "hellohello" packs to E8 32 9B FD 46 97 D9 EC 37.
        assert_eq!(pack7(b"hellohello"), vec![0xE8, 0x32, 0x9B, 0xFD, 0x46, 0x97, 0xD9, 0xEC, 0x37]);
        assert_eq!(unpack7(&[0xE8, 0x32, 0x9B, 0xFD, 0x46, 0x97, 0xD9, 0xEC, 0x37]), b"hellohello".to_vec());
        // Main table specials.
        assert_eq!(gsm7_text(&[0x00, 0x01, 0x04, 0x10, 0x7F, 0x5F]), "@\u{a3}\u{e8}\u{394}\u{e0}\u{a7}");
        // Line breaks inside are kept, only the trailing padding goes.
        assert_eq!(decode_text(0x0F, &[&page7(b"a\rb\n\r")]).text, "a\rb\n");
    }

    #[test]
    fn extension_table() {
        assert_eq!(gsm7_text(&[0x1B, 0x28, 0x1B, 0x29, 0x1B, 0x65, 0x1B, 0x14, 0x1B, 0x3C, 0x1B, 0x3E, 0x1B, 0x3D, 0x1B, 0x40, 0x1B, 0x2F]), "{}\u{20ac}^[]~|\\");
        // Unknown extension: the main table's character; a second escape and
        // a lone escape at the end: a space.
        assert_eq!(gsm7_text(&[b'a', 0x1B, 0x41, b'b', 0x1B, 0x1B, b'c', 0x1B]), "aAb c ");
        assert_eq!(gsm7_text(&[0x1B, 0x04]), "\u{e8}");
        let t = decode_text(0x0F, &[&page7(&[b'x', 0x1B, 0x28, b'y'])]);
        assert_eq!((t.text.as_str(), t.chars()), ("x{y", 3));
    }

    #[test]
    fn ucs2() {
        let mut o: Vec<u8> = "Test \u{2014} caf\u{e9} \u{8bd5}".encode_utf16().flat_map(|u| u.to_be_bytes()).collect();
        while o.len() < 82 {
            o.extend([0x00, 0x0D]);
        }
        let t = decode_text(0x48, &[&o]);
        assert_eq!(t.text, "Test \u{2014} caf\u{e9} \u{8bd5}");
        assert_eq!(t.kind, TextKind::Text);
        assert_eq!(json_string(&t.text), "\"Test \\u2014 caf\\u00e9 \\u8bd5\"");
        assert_eq!(json_string("a\"b\\c\nd\u{7f}"), "\"a\\\"b\\\\c\\nd\\u007f\"");
        assert_eq!(json_string("\u{1f600}"), "\"\\ud83d\\ude00\"");
    }

    #[test]
    fn coding_scheme_groups() {
        let lang = |d: u8| decode_text(d, &[&page7(b"x")]);
        // Group 0000: the table of languages.
        assert_eq!(lang(0x00).language, "German");
        assert_eq!(lang(0x01).language, "English");
        assert_eq!(lang(0x02).language, "Italian");
        assert_eq!(lang(0x0E).language, "Polish");
        assert_eq!(lang(0x0F).language, "unspecified");
        // Group 0001: language before the text (7-bit: two letters and CR; UCS2: two letters in two octets).
        let t = decode_text(0x10, &[&page7(b"it\rCiao")]);
        assert_eq!((t.language.as_str(), t.text.as_str(), t.kind), ("it", "Ciao", TextKind::Text));
        let mut o = pack7(b"en");
        o.extend("Hi \u{2713}".encode_utf16().flat_map(|u| u.to_be_bytes()));
        o.extend([0x00, 0x0D, 0x00, 0x0D]);
        let t = decode_text(0x11, &[&o]);
        assert_eq!((t.language.as_str(), t.text.as_str()), ("en", "Hi \u{2713}"));
        assert_eq!((lang(0x12).language.as_str(), lang(0x12).text.as_str()), ("unspecified", "x"), "reserved: default alphabet");
        // Group 0010.
        assert_eq!(lang(0x20).language, "Czech");
        assert_eq!(lang(0x23).language, "Russian");
        assert_eq!(lang(0x24).language, "Icelandic");
        assert_eq!(lang(0x25).language, "unspecified");
        // Group 0011: reserved, default alphabet.
        assert_eq!((lang(0x31).kind, lang(0x31).text.as_str()), (TextKind::Text, "x"));
        // General data coding.
        assert_eq!((lang(0x40).kind, lang(0x40).text.as_str()), (TextKind::Text, "x"));
        assert_eq!((lang(0x44).kind, lang(0x44).chars()), (TextKind::Data8, 0));
        assert_eq!(lang(0x60).kind, TextKind::Compressed);
        assert_eq!(lang(0x68).kind, TextKind::Compressed);
        assert_eq!(lang(0x4C).kind, TextKind::Text, "reserved character set: default alphabet");
        // Reserved groups, user data header, I1, WAP, data coding.
        assert_eq!(lang(0x80).kind, TextKind::Text);
        assert_eq!(lang(0xA3).kind, TextKind::Text);
        assert_eq!(lang(0x91).kind, TextKind::NotRead);
        assert_eq!(lang(0xD0).kind, TextKind::NotRead);
        assert_eq!(lang(0xE0).kind, TextKind::NotRead);
        assert_eq!((lang(0xF0).kind, lang(0xF0).text.as_str()), (TextKind::Text, "x"));
        assert_eq!(lang(0xF4).kind, TextKind::Data8);
    }

    #[test]
    fn identifier_words() {
        assert_eq!(id_words(4352), Some("earthquake warning"));
        assert_eq!(id_words(4355), Some("warning system test"));
        assert_eq!(id_words(4356), Some("emergency warning"));
        assert_eq!(id_words(4357), Some("public warning"));
        assert_eq!(id_words(4370), Some("public warning"));
        assert_eq!(id_words(4380), Some("public warning (monthly test)"));
        assert_eq!(id_words(4394), Some("public warning (exercise)"));
        assert_eq!(id_words(6399), Some("public warning"));
        assert_eq!(id_words(6400), None);
        assert_eq!(id_words(50), None);
    }

    /// Block octets: type and 22 octets.
    fn blk(t: u8, fill: u8) -> [u8; 23] {
        let mut o = [fill; 23];
        o[0] = t;
        o
    }

    /// Frame number of TB `tb` of cycle `c` (frame 8 of the multiframe).
    fn fn_of(c: u32, tb: u32) -> u32 {
        (c * 8 + tb) * 51 + 8
    }

    fn header(id: u16, code: u16, update: u8, dcs: u8, page: u8) -> [u8; 23] {
        let mut o = [0x0Du8; 23];
        o[0] = 0x20;
        o[1] = 0x40 | (code >> 4) as u8;
        o[2] = ((code as u8 & 0x0F) << 4) | update;
        o[3..5].copy_from_slice(&id.to_be_bytes());
        o[5] = dcs;
        o[6] = page;
        o
    }

    #[test]
    fn page_assembly() {
        let mut a = Assembler::default();
        // Four blocks in TB 0..3.
        assert!(a.push(fn_of(0, 0), &header(50, 1, 0, 0x01, 0x11)).is_none());
        assert!(a.push(fn_of(0, 1), &blk(0x21, 1)).is_none());
        assert!(a.push(fn_of(0, 2), &blk(0x22, 2)).is_none());
        let p = a.push(fn_of(0, 3), &blk(0x23, 3)).unwrap();
        assert_eq!(p.len(), 88);
        let pg = CbPage::parse(&p, 0, 0.0, CbChan::Basic).unwrap();
        assert_eq!((pg.id, pg.code, pg.update, pg.scope, pg.dcs, pg.page, pg.total), (50, 1, 0, 1, 0x01, 1, 1));
        assert_eq!(pg.content.len(), 82);
        // Last-block bit early: the octets so far.
        a.push(fn_of(1, 0), &header(51, 2, 0, 0x0F, 0x11));
        let p = a.push(fn_of(1, 1), &blk(0x31, 1)).unwrap();
        assert_eq!(p.len(), 44);
        // Last-block bit on the first block.
        let p = a.push(fn_of(2, 0), &{
            let mut h = header(51, 2, 0, 0x0F, 0x11);
            h[0] = 0x30;
            h
        });
        assert_eq!(p.map(|p| p.len()), Some(22));
        // Block out of place: a second in TB 2 ends the page.
        a.push(fn_of(3, 0), &header(50, 1, 0, 0x01, 0x11));
        assert!(a.push(fn_of(3, 2), &blk(0x21, 1)).is_none());
        assert!(a.push(fn_of(3, 3), &blk(0x23, 1)).is_none());
        // Failed block in the middle.
        a.push(fn_of(4, 0), &header(50, 1, 0, 0x01, 0x11));
        a.end(CbChan::Basic);
        assert!(a.push(fn_of(4, 1), &blk(0x21, 1)).is_none());
        assert!(a.push(fn_of(4, 2), &blk(0x22, 1)).is_none());
        assert!(a.push(fn_of(4, 3), &blk(0x23, 1)).is_none());
        // Another kind (null) ends it; a reserved number is ignored and the
        // page cannot go on (a slot is missing).
        a.push(fn_of(5, 0), &header(50, 1, 0, 0x01, 0x11));
        a.push(fn_of(5, 1), &blk(0x2F, 0x2B));
        assert!(a.push(fn_of(5, 2), &blk(0x22, 1)).is_none());
        a.push(fn_of(6, 0), &header(50, 1, 0, 0x01, 0x11));
        a.push(fn_of(6, 1), &blk(0x25, 0));
        assert!(a.push(fn_of(6, 2), &blk(0x22, 1)).is_none());
        // Basic and extended channels independently: interleaved by TB.
        let mut a = Assembler::default();
        a.push(fn_of(7, 0), &header(1, 1, 0, 0x0F, 0x11));
        a.push(fn_of(7, 1), &blk(0x21, 1));
        a.push(fn_of(7, 4), &header(2, 2, 0, 0x0F, 0x11));
        a.push(fn_of(7, 2), &blk(0x22, 1));
        let p = a.push(fn_of(7, 3), &blk(0x33, 1)).unwrap();
        assert_eq!(&p[2..4], &[0, 1]);
        a.push(fn_of(7, 5), &blk(0x21, 1));
        a.push(fn_of(7, 6), &blk(0x22, 1));
        let p = a.push(fn_of(7, 7), &blk(0x23, 1)).unwrap();
        assert_eq!(&p[2..4], &[0, 2]);
        // A first block in TB 1 is out of place.
        assert!(a.push(fn_of(8, 1), &header(1, 1, 0, 0x0F, 0x10)).is_none());
        // Other protocol.
        assert_eq!(CbKind::of(0x01), CbKind::Other);
        assert_eq!(CbKind::of(0x41), CbKind::Other);
        assert_eq!(CbKind::of(0xA0), CbKind::First, "spare bit ignored");
        assert_eq!(CbKind::of(0x28), CbKind::Schedule);
        assert_eq!(CbKind::of(0x2F), CbKind::Null);
        assert_eq!(CbKind::of(0x24), CbKind::Reserved);
    }

    #[test]
    fn page_parameter() {
        let mut o = header(51, 3, 0, 0x0F, 0x00).to_vec();
        o.remove(0);
        o.resize(88, 0x0D);
        let p = CbPage::parse(&o, 0, 0.0, CbChan::Basic).unwrap();
        assert_eq!((p.page, p.total), (1, 1));
        o[5] = 0x20;
        assert_eq!(CbPage::parse(&o, 0, 0.0, CbChan::Basic).map(|p| (p.page, p.total)), Some((1, 1)));
        o[5] = 0x32;
        assert!(CbPage::parse(&o, 0, 0.0, CbChan::Basic).is_none(), "page 3 of 2 ignored");
        o[5] = 0x23;
        assert_eq!(CbPage::parse(&o, 0, 0.0, CbChan::Basic).map(|p| (p.page, p.total)), Some((2, 3)));
    }

    fn page(id: u16, code: u16, update: u8, page: u8, total: u8, t: f64, text: &[u8]) -> CbPage {
        CbPage { fn_: 0, time: t, chan: CbChan::Basic, id, scope: 3, code, update, dcs: 0x0F, page, total, content: page7(text) }
    }

    #[test]
    fn messages_update_and_heard() {
        let mut s = CbStore::default();
        assert!(s.add(&page(4370, 9, 2, 1, 2, 1.0, b"one ")).is_none());
        let l = s.add(&page(4370, 9, 2, 2, 2, 2.0, b"two")).unwrap();
        assert_eq!((l.id, l.pages), (4370, 2));
        assert_eq!(s.listed()[0].text.text, "one two");
        assert_eq!(s.listed()[0].heard(), 1);
        s.add(&page(4370, 9, 2, 1, 2, 3.0, b"one "));
        s.add(&page(4370, 9, 2, 1, 2, 4.0, b"one "));
        assert_eq!(s.listed()[0].heard(), 1, "the minimum over the pages");
        assert!(s.add(&page(4370, 9, 2, 2, 2, 5.0, b"two")).is_none());
        assert_eq!(s.listed()[0].heard(), 2);
        // A new update replaces it: the old one disappears.
        assert!(s.add(&page(4370, 9, 3, 1, 1, 6.0, b"new")).is_some());
        assert_eq!(s.listed().len(), 1);
        assert_eq!((s.listed()[0].update, s.listed()[0].text.text.as_str()), (3, "new"));
        // Another total or coding scheme replaces it too.
        let mut p = page(4370, 9, 3, 1, 1, 7.0, b"newer");
        p.dcs = 0x02;
        s.add(&p);
        assert_eq!((s.messages.len(), s.listed()[0].text.language.as_str()), (1, "Italian"));
        // Another message code is another message, listed after.
        s.add(&page(4370, 10, 0, 1, 1, 8.0, b"b"));
        assert_eq!(s.listed().iter().map(|m| m.code).collect::<Vec<_>>(), [9, 10]);
    }

    #[test]
    fn store_bounds() {
        let mut s = CbStore::default();
        for k in 0..40u16 {
            s.add(&page(100 + k, 1, 0, 1, 1, k as f64, b"x"));
        }
        let l = s.listed();
        assert_eq!(l.len(), MAX_LISTED);
        assert_eq!(l[0].id, 108, "the ones heard longest ago are dropped");
        for k in 0..20u16 {
            s.add(&page(500 + k, 1, 0, 1, 2, 100.0 + k as f64, b"x"));
        }
        let inc: Vec<u16> = s.messages.iter().filter(|m| m.listed.is_none()).map(|m| m.id).collect();
        assert_eq!(inc.len(), MAX_INCOMPLETE);
        assert_eq!(inc[0], 504);
        assert_eq!(s.listed().len(), MAX_LISTED);
    }

    #[test]
    fn channel_states() {
        use crate::gsm::msg::{parse_si, SysInfo};
        // SI 4 with a channel description (invented area), from hand-made octets.
        let si4 = |a: u8, b: u8, c: u8| {
            let mut o = [0x2Bu8; 23];
            o[..13].copy_from_slice(&[0x41, 0x06, 0x1C, 0x22, 0xF2, 0x10, 0x30, 0x39, 0x45, 0x46, 0x68, 0x00, 0x00]);
            o[13..17].copy_from_slice(&[0x64, a, b, c]);
            match parse_si(&o) {
                Some(SysInfo::Si4(s)) => s.cbch,
                _ => panic!("SI 4"),
            }
        };
        // SDCCH/8 sub-channel 2 (01010), timeslot 1, TSC 7, channel 70: read.
        let c = si4(0x51, 0xE0, 70);
        assert_eq!(channel_from(c.as_ref(), Some(false), Some(70)), CbChannel::Read { timeslot: 1, tsc: 7, first: 8 });
        // Hopping.
        assert_eq!(channel_from(si4(0x51, 0xF0, 0x46).as_ref(), Some(false), Some(70)), CbChannel::Hopping);
        // Another carrier.
        assert_eq!(channel_from(c.as_ref(), Some(false), Some(71)), CbChannel::OtherCarrier(70));
        assert_eq!(CbChannel::OtherCarrier(81).words(), "on 951.2 MHz: not read from this carrier");
        // SDCCH/8 with another sub-channel (01001).
        assert_eq!(channel_from(si4(0x49, 0xE0, 70).as_ref(), Some(false), Some(70)), CbChannel::Unexpected);
        // SDCCH/8 on timeslot 4.
        assert_eq!(channel_from(si4(0x54, 0xE0, 70).as_ref(), Some(false), Some(70)), CbChannel::Unexpected);
        // SDCCH/4 sub-channel 2 (00110) on timeslot 0: read on a combined cell only.
        let c4 = si4(0x30, 0x60, 70);
        assert_eq!(channel_from(c4.as_ref(), Some(true), Some(70)), CbChannel::Read { timeslot: 0, tsc: 3, first: 32 });
        assert_eq!(channel_from(c4.as_ref(), Some(false), Some(70)), CbChannel::Unexpected);
        assert_eq!(channel_from(None, Some(false), Some(70)), CbChannel::NotAnnounced);
    }
}
