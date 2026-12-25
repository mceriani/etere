//! RadioText Plus: title and artist cut out of the RadioText by the tags of
//! the group that a group 3A announces (application 4BD7).
//!
//! Text and tags arrive on their own and stations change them in either
//! order, some without the A/B flag of the text. A cut is made only when tags
//! and text belong together:
//! - every piece of text under the tags has been received again since the
//!   text last changed anywhere, and since the tags first appeared;
//! - tags already used on another text, or known before the present text
//!   began, are tags left over: they wait;
//! - new tags on the text already used are tags in advance: they wait for the
//!   next text.
//!
//! What waits is accepted after [`WAIT_BITS`] without any change: then it is
//! what the station means (fixed fields, or a correction).

use super::rds_char;
use crate::plus::{OnAir, TagStore};

/// RadioText in pieces of two characters, as confirmed (`None`: not yet).
pub type Text = [Option<[u8; 2]>; 32];

/// The application of RadioText Plus in group 3A.
pub const AID: u16 = 0x4BD7;
/// Tags and text that may not belong together: accepted after this long
/// unchanged (20 s of 1187.5 bit/s).
const WAIT_BITS: u64 = 23_750;
/// No tags for this long (60 s): what they said goes.
const SILENCE_BITS: u64 = 71_250;
/// A tag message not received for this long (15 s) counts as new.
const GAP_BITS: u64 = 17_812;
/// Tag messages remembered.
const ENTRIES: usize = 4;

/// One tag message and its history (times in bits of the stream).
#[derive(Clone, Copy)]
struct Entry {
    key: u64,
    n: u8,
    first: u64,
    last: u64,
    /// A text was cut with it.
    used: bool,
    /// Arrived while the text before was still on: it is for the next one.
    ahead: bool,
}

impl Entry {
    fn toggle(&self) -> bool {
        self.key >> 36 & 1 == 1
    }
    fn running(&self) -> bool {
        self.key >> 35 & 1 == 1
    }
    /// The two tags: content type, first character, one past the last.
    fn tags(&self) -> [(u8, usize, usize); 2] {
        let k = |sh: u32, n: u32| (self.key >> sh & ((1 << n) - 1)) as usize;
        let (t1, s1, l1) = (k(29, 6), k(23, 6), k(17, 6));
        let (t2, s2, l2) = (k(11, 6), k(5, 6), k(0, 5));
        [(t1 as u8, s1, s1 + l1 + 1), (t2 as u8, s2, s2 + l2 + 1)]
    }
}

/// How a tag stands on the present text.
enum Cut {
    /// Not all its characters are confirmed yet.
    NotYet,
    /// Outside the text.
    Outside,
    Text(String),
}

#[derive(Default)]
pub struct RtPlus {
    /// Group type (version A) that carries the tags.
    group: Option<u8>,
    entries: Vec<Entry>,
    /// When each piece was last received as confirmed, 0 = not since the
    /// text changed.
    seen: [u64; 32],
    /// The text last changed.
    changed_at: u64,
    /// The text last cut, and the tag messages used on it.
    used_text: Option<(Text, Vec<u64>)>,
    last_tags: u64,
    store: TagStore,
}

impl RtPlus {
    pub fn clear(&mut self) {
        *self = RtPlus::default();
    }

    pub fn now(&self) -> &OnAir {
        self.store.now()
    }

    pub fn group(&self) -> Option<u8> {
        self.group
    }

    /// Group 3A: `code` = the group type code of its block B (4 bits of type,
    /// 1 of version).
    pub fn announced(&mut self, code: u8) {
        // Types with a fixed use, or no block C of their own (version B).
        let group = Some(code >> 1).filter(|g| code & 1 == 0 && matches!(g, 5..=9 | 11..=13));
        if group != self.group {
            self.group = group;
            self.entries.clear();
        }
    }

    /// The text starts again (A/B flag).
    pub fn text_restarts(&mut self, now: u64) {
        self.seen = [0; 32];
        self.changed_at = now;
    }

    /// Piece `i` received; `changed`: other than the last time it was
    /// received, `shown`: now confirmed.
    pub fn piece(&mut self, i: usize, changed: bool, shown: bool, now: u64) {
        if changed {
            self.text_restarts(now);
        }
        self.seen[i] = if shown { now } else { 0 };
    }

    /// The group with the tags (blocks B, C, D). True if [`RtPlus::now`]
    /// changed.
    pub fn tags(&mut self, b: u16, c: u16, d: u16, text: &Text, now: u64) -> bool {
        self.last_tags = now;
        let key = (b as u64 & 31) << 32 | (c as u64) << 16 | d as u64;
        let i = match self.entries.iter().position(|e| e.key == key) {
            Some(i) => i,
            None => {
                if self.entries.len() == ENTRIES {
                    let old = (0..ENTRIES).min_by_key(|&i| self.entries[i].last).unwrap_or(0);
                    self.entries.swap_remove(old);
                }
                self.entries.push(Entry { key, n: 0, first: now, last: now, used: false, ahead: false });
                self.entries.len() - 1
            }
        };
        let e = &mut self.entries[i];
        if now - e.last > GAP_BITS {
            *e = Entry { key, n: 0, first: now, last: now, used: false, ahead: false };
        }
        e.n = e.n.saturating_add(1);
        e.last = now;
        if e.n < 2 {
            return false;
        }
        let (toggle, running) = (e.toggle(), e.running());
        let mut changed = self.store.flags(toggle, running);
        self.entries.retain(|e| e.toggle() == toggle && e.running() == running || e.n < 2);
        changed |= self.cut(text);
        changed
    }

    /// After a piece of text. True if [`RtPlus::now`] changed.
    pub fn cut(&mut self, text: &Text) -> bool {
        let mut changed = false;
        for i in 0..self.entries.len() {
            let e = self.entries[i];
            let done = e.used && self.used_text.as_ref().is_some_and(|u| u.1.contains(&e.key)) && self.same_text(text);
            if e.n >= 2 && !done {
                changed |= self.cut_one(i, text);
            }
        }
        changed
    }

    /// The text is, as far as received since it changed, the one last used.
    fn same_text(&self, text: &Text) -> bool {
        self.used_text.as_ref().is_some_and(|(u, _)| (0..32).all(|i| self.seen[i] == 0 || u[i].is_none() || u[i] == text[i]))
    }

    fn cut_one(&mut self, i: usize, text: &Text) -> bool {
        let e = self.entries[i];
        // Left from before the present text, not received with it.
        if e.last < self.changed_at {
            return false;
        }
        let mut tags = Vec::new();
        for (code, a, b) in e.tags() {
            if code == 0 {
                continue;
            }
            match self.text_of(text, a, b, e.first) {
                Cut::NotYet => return false,
                Cut::Outside => {}
                Cut::Text(s) => tags.push((code, s)),
            }
        }
        if tags.is_empty() {
            return false;
        }
        let same = self.same_text(text);
        let sure = if same {
            // The same again (after a pause), or one of several tag messages
            // for one text, which come in turns.
            let keys = self.used_text.as_ref().map_or(&[][..], |u| &u.1);
            keys.contains(&e.key) || (!e.used && self.entries.iter().any(|o| o.used && keys.contains(&o.key) && o.last > e.first && e.last > o.first))
        } else {
            !e.used && (e.first >= self.changed_at || e.ahead)
        };
        // Still received all that time.
        if !sure && e.last.saturating_sub(self.changed_at.max(e.first)) < WAIT_BITS {
            self.entries[i].ahead |= same;
            return false;
        }
        let mut t = *text;
        for (p, s) in t.iter_mut().zip(&self.seen) {
            if *s == 0 {
                *p = None;
            }
        }
        let mut keys = self.used_text.take().filter(|_| same).map_or(Vec::new(), |u| u.1);
        if !keys.contains(&e.key) && keys.len() < ENTRIES {
            keys.push(e.key);
        }
        self.used_text = Some((t, keys));
        self.entries[i].used = true;
        self.store.apply(!same, &tags)
    }

    /// Characters `a..b` of the text, if all are confirmed since `since`.
    fn text_of(&self, text: &Text, a: usize, b: usize, since: u64) -> Cut {
        if b > 64 {
            return Cut::Outside;
        }
        let end = text.iter().flat_map(|p| p.unwrap_or([0; 2])).position(|c| c == 0x0D);
        if let Some(n) = end.filter(|&n| b > n) {
            return if self.seen[n / 2] == 0 { Cut::NotYet } else { Cut::Outside };
        }
        if (a / 2..=(b - 1) / 2).any(|k| self.seen[k] == 0 || self.seen[k] < since) {
            return Cut::NotYet;
        }
        Cut::Text((a..b).map(|k| rds_char(text[k / 2].unwrap_or([b' '; 2])[k % 2])).collect())
    }

    /// Time passes (once per group). True if [`RtPlus::now`] changed.
    pub fn tick(&mut self, now: u64) -> bool {
        if now - self.last_tags > SILENCE_BITS && !self.entries.is_empty() {
            self.entries.clear();
            self.used_text = None;
            return self.store.clear();
        }
        false
    }
}
