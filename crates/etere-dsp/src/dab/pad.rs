//! Programme associated data of a DAB+ access unit (TS 102 563 clause 5.4,
//! EN 300 401 clause 7.4): the PAD in the first data_stream_element, F-PAD,
//! short and variable X-PAD with their contents indicators ([`XPad`]), and
//! the dynamic label (the station text, application types 2 and 3) with the
//! tags that go with it (Dynamic Label Plus, TS 102 980). The pictures of the
//! other application types are in [`super::mot`].

use super::coding::crc16_ok;
use super::text::{cut_text, decode_text};

/// Lengths of the variable X-PAD data sub-fields by length index.
const SUBFIELD_LEN: [usize; 8] = [4, 6, 8, 12, 16, 24, 32, 48];

/// The PAD field of an access unit (CRC excluded): the bytes of its first
/// element when that is a data_stream_element (TS 102 563 clause 5.4.3).
pub fn pad_of_au(au: &[u8]) -> Option<&[u8]> {
    if au.len() < 2 || au[0] >> 5 != 4 {
        return None;
    }
    // id_syn_ele (3), element_instance_tag (4), data_byte_align_flag (1),
    // count (8) [, esc_count (8)]; aligned from there on.
    let mut count = au[1] as usize;
    let mut p = 2;
    if count == 255 {
        count += *au.get(2)? as usize;
        p = 3;
    }
    let d = au.get(p..p + count)?;
    (d.len() >= 2).then_some(d)
}

/// Not a type on air (they have 5 bits): the rest of a length indicator,
/// which a short X-PAD brings in two sub-fields.
pub const LENGTH_CONTINUED: u8 = 0x81;

/// Splits the X-PAD of successive access units into the data sub-fields of
/// the applications.
#[derive(Clone, Debug, Default)]
pub struct XPad {
    /// Application type of the last X-PAD data sub-field of the previous
    /// access unit (what a sub-field without contents indicator continues).
    last_app: u8,
    /// Length of the previous X-PAD field (variable size).
    last_len: usize,
}

impl XPad {
    /// Forget what was being continued.
    pub fn reset(&mut self) {
        *self = XPad::default();
    }

    /// The PAD field of one access unit with a valid CRC. `each` receives the
    /// application type and the octets of every sub-field in order; for a
    /// sub-field that only continues the one before, the type is the one of
    /// the continuation (3 for the label, 13 for the pictures,
    /// [`LENGTH_CONTINUED`] for their length indicator, 0 for the others).
    pub fn read(&mut self, pad: &[u8], mut each: impl FnMut(u8, &[u8])) {
        let n = pad.len();
        if n < 2 {
            return;
        }
        let (l1, l) = (pad[n - 2], pad[n - 1]);
        let fpad_type = l1 >> 6;
        let xpad_ind = (l1 >> 4) & 3;
        let ci_flag = l & 2 != 0;
        if fpad_type != 0 {
            return;
        }
        // X-PAD in logical order: the bytes before the F-PAD, reversed.
        let x: Vec<u8> = pad[..n - 2].iter().rev().copied().collect();
        match xpad_ind {
            1 if x.len() < 4 => {}
            1 if ci_flag => {
                self.last_app = x[0] & 0x1F;
                each(self.last_app, &x[1..4]);
            }
            1 => each(self.continued(), &x[..4]),
            2 => self.variable(&x, ci_flag, each),
            _ => self.last_app = 0,
        }
    }

    /// The type of a sub-field that continues the last one.
    fn continued(&self) -> u8 {
        match self.last_app {
            2 | 3 => 3,
            12 | 13 => 13,
            1 => LENGTH_CONTINUED,
            _ => 0,
        }
    }

    fn variable(&mut self, x: &[u8], ci: bool, mut each: impl FnMut(u8, &[u8])) {
        if !ci {
            // One sub-field continuing the last application, same length.
            if x.len() == self.last_len && !x.is_empty() {
                each(self.continued(), x);
            } else {
                self.last_app = 0;
            }
            return;
        }
        let mut cis: Vec<(usize, u8)> = Vec::with_capacity(4);
        let mut p = 0;
        while p < x.len() && p < 4 {
            let c = x[p];
            p += 1;
            let app = c & 0x1F;
            if app == 0 {
                break;
            }
            cis.push((SUBFIELD_LEN[(c >> 5) as usize], app));
        }
        let total: usize = cis.iter().map(|c| c.0).sum();
        if p + total > x.len() {
            // The contents indicators do not fit the field: discarded.
            self.last_app = 0;
            return;
        }
        self.last_len = x.len();
        for (len, app) in cis {
            each(app, &x[p..p + len]);
            self.last_app = app;
            p += len;
        }
    }
}

/// What a DL data group turned out to be.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum DlEvent {
    /// A complete text differing from the one shown (or after a clear).
    Text(String),
    /// The clear-display command.
    Clear,
    /// The tags of the text shown (content type, the piece of text), when
    /// they or the text are not those of the event before.
    Tags { toggle: bool, running: bool, new_text: bool, tags: Vec<(u8, String)> },
}

/// Collects the station text from the X-PAD of successive access units.
#[derive(Clone, Debug, Default)]
pub struct DynamicLabel {
    /// The DL data group being collected (None: not inside one).
    group: Option<Vec<u8>>,
    /// Segments of the message being collected: toggle, charset, pieces.
    toggle: Option<bool>,
    charset: u8,
    segs: [Option<(Vec<u8>, bool)>; 8],
    /// Segments received since one of them last changed under the same
    /// toggle: the message is of one piece once they are all here.
    fresh: u8,
    /// Text shown now ("" after a clear).
    shown: Option<String>,
    /// Segments of the tags command: its toggle, link bit, pieces. It comes
    /// after its text (TS 102 980 clause 7.4): a new text drops it.
    command: Option<(bool, bool)>,
    command_segs: [Option<(Vec<u8>, bool)>; 8],
    /// Command and message octets of the last tags reported.
    tagged: (Vec<u8>, Vec<u8>),
    /// Data groups with a wrong CRC, right CRC.
    pub bad: u64,
    pub good: u64,
}

impl DynamicLabel {
    pub fn new() -> DynamicLabel {
        DynamicLabel::default()
    }

    /// Forget everything (another station, a hole in the stream).
    pub fn reset(&mut self) {
        let (bad, good) = (self.bad, self.good);
        *self = DynamicLabel { bad, good, ..Default::default() };
    }

    /// The text shown now.
    pub fn shown(&self) -> Option<&str> {
        self.shown.as_deref().filter(|s| !s.is_empty())
    }

    /// A sub-field of application type 2 (start) or 3 (continuation); the
    /// others are not for the label.
    pub fn subfield(&mut self, app: u8, d: &[u8], out: &mut Vec<DlEvent>) {
        match app {
            2 => {
                // Start of a DL data group: whatever was being collected
                // without completing is dropped.
                self.group = Some(Vec::with_capacity(24));
                self.add(d, out);
            }
            3 => self.add(d, out),
            _ => {}
        }
    }

    fn add(&mut self, d: &[u8], out: &mut Vec<DlEvent>) {
        let Some(g) = self.group.as_mut() else {
            return;
        };
        g.extend_from_slice(d);
        if g.len() < 2 {
            return;
        }
        let c = g[0] & 0x10 != 0;
        let need = if !c {
            2 + (g[0] & 0x0F) as usize + 1 + 2
        } else {
            match g[0] & 0x0F {
                1 => 4,
                // DL Plus: field 3 is the length of the command field less one.
                2 => 2 + (g[1] & 0x0F) as usize + 1 + 2,
                _ => 4,
            }
        };
        if g.len() < need {
            return;
        }
        let grp: Vec<u8> = g[..need].to_vec();
        self.group = None;
        if !crc16_ok(&grp) {
            self.bad += 1;
            return;
        }
        self.good += 1;
        self.segment(&grp[..need - 2], out);
    }

    /// One DL segment with a valid CRC (header and data, CRC excluded).
    pub fn segment(&mut self, s: &[u8], out: &mut Vec<DlEvent>) {
        let toggle = s[0] & 0x80 != 0;
        let first = s[0] & 0x40 != 0;
        let last = s[0] & 0x20 != 0;
        if s[0] & 0x10 != 0 {
            if s[0] & 0x0F == 1 {
                // Clear display.
                if self.shown.as_deref().is_some_and(|t| !t.is_empty()) {
                    out.push(DlEvent::Clear);
                }
                self.shown = Some(String::new());
                self.segs = Default::default();
                self.fresh = 0;
            } else if s[0] & 0x0F == 2 && s.len() > 2 {
                self.command_segment(s, toggle, first, last);
                self.cut(out);
            }
            return;
        }
        if self.toggle != Some(toggle) {
            self.toggle = Some(toggle);
            self.segs = Default::default();
            self.fresh = 0;
            self.command = None;
        }
        let num = if first {
            self.charset = s[1] >> 4;
            0
        } else {
            ((s[1] >> 4) & 7) as usize
        };
        if !first && num == 0 {
            return;
        }
        let new = Some((s[2..].to_vec(), last));
        if self.segs[num].is_some() && self.segs[num] != new {
            // Another message under the same toggle (the one between was
            // lost): the tags received were not for it.
            self.fresh = 0;
            self.command = None;
        }
        self.fresh |= 1 << num;
        self.segs[num] = new;
        // Complete: segments 0..=k present, k marked last.
        let mut bytes = Vec::with_capacity(128);
        for seg in &self.segs {
            match seg {
                Some((v, true)) => {
                    bytes.extend_from_slice(v);
                    let text = decode_text(&bytes, self.charset);
                    if self.shown.as_deref() != Some(text.as_str()) {
                        self.shown = Some(text.clone());
                        out.push(DlEvent::Text(text));
                    }
                    self.cut(out);
                    return;
                }
                Some((v, false)) => bytes.extend_from_slice(v),
                None => return,
            }
        }
    }

    fn command_segment(&mut self, s: &[u8], toggle: bool, first: bool, last: bool) {
        let link = s[1] & 0x80 != 0;
        if self.command != Some((toggle, link)) {
            self.command = Some((toggle, link));
            self.command_segs = Default::default();
        }
        let num = if first { 0 } else { (s[1] >> 4 & 7) as usize };
        if !first && num == 0 {
            return;
        }
        let new = Some((s[2..].to_vec(), last));
        if self.command_segs[num].is_some() && self.command_segs[num] != new {
            self.command_segs = Default::default();
        }
        self.command_segs[num] = new;
    }

    /// The octets of a message whose segments are all here, and how many.
    fn whole(segs: &[Option<(Vec<u8>, bool)>; 8]) -> Option<(Vec<u8>, usize)> {
        let mut bytes = Vec::with_capacity(128);
        for (i, seg) in segs.iter().enumerate() {
            let (v, last) = seg.as_ref()?;
            bytes.extend_from_slice(v);
            if *last {
                return Some((bytes, i + 1));
            }
        }
        None
    }

    /// Cuts the tagged pieces out of the text once the text and the command
    /// linked to it are both whole.
    fn cut(&mut self, out: &mut Vec<DlEvent>) {
        if self.command.is_none_or(|c| Some(c.1) != self.toggle) {
            return;
        }
        let (Some((text, n)), Some((c, _))) = (Self::whole(&self.segs), Self::whole(&self.command_segs)) else { return };
        // A tags command (identifier 0), and a text all of the same message.
        if c[0] >> 4 != 0 || self.fresh & ((1u16 << n) - 1) as u8 != ((1u16 << n) - 1) as u8 {
            return;
        }
        if self.tagged.0 == c && self.tagged.1 == text {
            return;
        }
        let new_text = self.tagged.1 != text;
        let tags = c[1..]
            .as_chunks::<3>()
            .0
            .iter()
            .take((c[0] & 3) as usize + 1)
            .filter(|t| t[0] & 0x7F != 0)
            // Outside the text: ignored.
            .filter_map(|t| Some((t[0] & 0x7F, cut_text(&text, self.charset, (t[1] & 0x7F) as usize, (t[2] & 0x7F) as usize + 1)?)))
            .collect();
        out.push(DlEvent::Tags { toggle: c[0] & 8 != 0, running: c[0] & 4 != 0, new_text, tags });
        self.tagged = (c, text);
    }
}
