//! Other frequencies of the programme (group 0A block C), methods A and B of
//! EN 50067 clause 3.2.1.6. The method is not signalled: in method B every
//! pair after the head of a list repeats the frequency of the head.

/// Most frequencies shown.
pub const MAX_SHOWN: usize = 60;
/// Heads and pairs remembered.
const MAX_HEADS: usize = 32;
const MAX_PAIRS: usize = 160;
const FILLER: u8 = 205;
const LF_MF: u8 = 250;

/// Frequency code (1 to 204) of a VHF frequency, Hz.
pub fn code_of(hz: f64) -> Option<u8> {
    let c = ((hz - 87.5e6) / 1e5).round();
    (1.0..=204.0).contains(&c).then_some(c as u8)
}

fn vhf(c: u8) -> bool {
    (1..=204).contains(&c)
}

struct Pair {
    word: u16,
    /// Times received (saturating).
    n: u8,
    /// Lists it was received in, a bit each (order of `heads`).
    lists: u32,
}

/// What group 0A said of the other frequencies.
pub struct OtherFrequencies {
    tuned: Option<u8>,
    /// First frequency of each list and times received. Lists with the same
    /// one are pieces of one list (of more than 25 frequencies).
    heads: Vec<(u8, u8)>,
    pairs: Vec<Pair>,
    /// The list being received and frequencies still to come, while no block
    /// has been lost since its head.
    cur: Option<(usize, u8)>,
    /// The next pair is the first after the head just received.
    after_head: bool,
    /// The next code is a long or medium wave one.
    skip_next: bool,
    like_a: u32,
    like_b: u32,
}

impl Default for OtherFrequencies {
    fn default() -> Self {
        OtherFrequencies {
            tuned: None,
            heads: Vec::with_capacity(MAX_HEADS),
            pairs: Vec::with_capacity(MAX_PAIRS),
            cur: None,
            after_head: false,
            skip_next: false,
            like_a: 0,
            like_b: 0,
        }
    }
}

impl OtherFrequencies {
    pub fn clear(&mut self) {
        self.heads.clear();
        self.pairs.clear();
        self.lost();
        (self.like_a, self.like_b) = (0, 0);
    }

    /// The frequency being listened to. True if it is another one: what was
    /// received belongs to another station.
    pub fn set_tuned(&mut self, hz: f64) -> bool {
        let t = code_of(hz);
        let other = t != self.tuned;
        if other {
            self.tuned = t;
            self.clear();
        }
        other
    }

    /// A block of the sequence was lost: what follows cannot be ascribed to
    /// a list until the next head.
    pub fn lost(&mut self) {
        self.cur = None;
        self.after_head = false;
        self.skip_next = false;
    }

    fn method_b(&self) -> bool {
        self.like_b > self.like_a
    }

    /// Block C of a group 0A. True if the list shown may have changed.
    pub fn pair(&mut self, word: u16) -> bool {
        let [mut x, y] = word.to_be_bytes();
        if (225..=249).contains(&x) {
            self.lost();
            if !vhf(y) && y != LF_MF {
                return false;
            }
            self.skip_next = y == LF_MF;
            let i = match self.heads.iter().position(|h| h.0 == y) {
                Some(i) => i,
                None if self.heads.len() < MAX_HEADS => {
                    self.heads.push((y, 0));
                    self.heads.len() - 1
                }
                None => return false,
            };
            self.heads[i].1 = self.heads[i].1.saturating_add(1);
            self.cur = Some((i, x - 224 - 1));
            self.after_head = true;
            return self.heads[i].1 == 2;
        }
        if x == LF_MF {
            // The code beside it is a long or medium wave frequency.
            self.take(1);
            return false;
        }
        if self.skip_next {
            self.skip_next = false;
            x = FILLER;
        }
        if y == LF_MF {
            self.skip_next = true;
        }
        if !vhf(x) && !vhf(y) {
            return false;
        }
        let mut changed = false;
        if let Some((i, _)) = self.cur.filter(|_| self.after_head) {
            let first = self.heads[i].0;
            if vhf(first) {
                let was = self.method_b();
                if x == first || y == first {
                    self.like_b += 1;
                } else {
                    self.like_a += 1;
                }
                changed = was != self.method_b();
            }
        }
        self.after_head = false;
        let word = u16::from_be_bytes([if vhf(x) { x } else { FILLER }, if vhf(y) { y } else { FILLER }]);
        let list = self.cur.map_or(0, |(i, _)| 1u32 << i);
        match self.pairs.iter_mut().find(|p| p.word == word) {
            Some(p) => {
                p.n = p.n.saturating_add(1);
                changed |= p.n == 2 || (p.n > 2 && list & !p.lists != 0);
                p.lists |= list;
            }
            None => {
                if self.pairs.len() == MAX_PAIRS && self.method_b() {
                    let t = self.tuned.unwrap_or(0);
                    self.pairs.retain(|p| p.word.to_be_bytes().contains(&t));
                }
                if self.pairs.len() < MAX_PAIRS {
                    self.pairs.push(Pair { word, n: 1, lists: list });
                }
            }
        }
        // Method B: each pair is one more frequency; method A: each code is.
        self.take(if self.method_b() { 1 } else { u8::from(vhf(x)) + u8::from(vhf(y)) });
        changed
    }

    /// `n` frequencies of the list received; at its end no more are ascribed
    /// to it.
    fn take(&mut self, n: u8) {
        self.cur = self.cur.and_then(|(i, left)| (left > n).then(|| (i, left - n)));
    }

    /// The list of the frequency listened to, kHz, sorted; empty while it is
    /// not known.
    pub fn list(&self) -> Vec<u32> {
        let mut there = [false; 256];
        let heads = || self.heads.iter().enumerate().filter(|(_, h)| h.1 >= 2);
        let sure = || self.pairs.iter().filter(|p| p.n >= 2);
        let tuned = self.tuned.unwrap_or(0);
        if self.method_b() {
            if !heads().any(|(_, h)| h.0 == tuned) {
                return Vec::new();
            }
            for p in sure().filter(|p| p.word.to_be_bytes().contains(&tuned)) {
                p.word.to_be_bytes().iter().for_each(|&c| there[c as usize] = true);
            }
            there[tuned as usize] = true;
        } else {
            let one = heads().count() == 1;
            for (i, h) in heads() {
                let mine = || sure().filter(move |p| one || p.lists >> i & 1 == 1);
                if one || h.0 == tuned || mine().any(|p| p.word.to_be_bytes().contains(&tuned)) {
                    there[h.0 as usize] = true;
                    for p in mine() {
                        p.word.to_be_bytes().iter().for_each(|&c| there[c as usize] = true);
                    }
                }
            }
        }
        (1..=204).filter(|&c| there[c]).take(MAX_SHOWN).map(|c| 87_500 + 100 * c as u32).collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn c(mhz: f64) -> u8 {
        code_of(mhz * 1e6).unwrap()
    }

    fn feed(o: &mut OtherFrequencies, codes: &[u8], times: usize) {
        for _ in 0..times {
            for p in codes.chunks(2) {
                o.pair(u16::from_be_bytes([p[0], p[1]]));
            }
        }
    }

    #[test]
    fn method_a_with_filler_and_medium_wave() {
        let mut o = OtherFrequencies::default();
        o.set_tuned(99.0e6);
        // Three VHF frequencies and one medium wave (code 100 there is not 97.5).
        let l = [228, c(89.1), c(99.0), c(101.5), 250, 100, 205, 205];
        feed(&mut o, &l, 1);
        assert!(o.list().is_empty(), "once is not enough");
        feed(&mut o, &l, 1);
        assert_eq!(o.list(), [89_100, 99_000, 101_500]);
        assert!(o.set_tuned(99.1e6) && o.list().is_empty());
    }

    #[test]
    fn no_other_frequency() {
        let mut o = OtherFrequencies::default();
        o.set_tuned(99.0e6);
        feed(&mut o, &[224, 205], 9);
        assert!(o.list().is_empty());
    }

    const B: [u8; 14] = [227, 20, 20, 30, 10, 20, 228, 50, 50, 60, 50, 40, 50, 20];

    #[test]
    fn method_b_keeps_the_list_of_the_tuned_frequency() {
        let hz = |c: u8| 87.5e6 + c as f64 * 1e5;
        for (tuned, want) in [(20, vec![10, 20, 30, 50]), (50, vec![20, 40, 50, 60]), (70, vec![])] {
            let mut o = OtherFrequencies::default();
            o.set_tuned(hz(tuned));
            feed(&mut o, &B, 3);
            assert_eq!(o.list(), want.iter().map(|&c| 87_500 + 100 * c).collect::<Vec<u32>>(), "tuned {tuned}");
        }
    }

    #[test]
    fn several_lists_of_method_a() {
        let lists = [227, 1, 2, 3, 227, 11, 12, 13];
        // One list in pieces: the same first frequency.
        let mut o = OtherFrequencies::default();
        o.set_tuned(88.7e6);
        feed(&mut o, &[227, 1, 2, 3, 226, 1, 12, 205], 3);
        assert_eq!(o.list(), [87_600, 87_700, 87_800, 88_700]);
        for (tuned, want) in [(88.7e6, vec![88_600, 88_700, 88_800]), (100e6, vec![])] {
            let mut o = OtherFrequencies::default();
            o.set_tuned(tuned);
            feed(&mut o, &lists, 3);
            assert_eq!(o.list(), want);
        }
    }

    /// Any words, in any order: no panic, never more than the limit.
    #[test]
    fn any_input() {
        let mut o = OtherFrequencies::default();
        o.set_tuned(100e6);
        let mut x = 1u32;
        for _ in 0..200_000 {
            x = x.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            if x >> 28 == 0 {
                o.lost();
            }
            o.pair((x >> 8) as u16);
        }
        assert!(o.list().len() <= MAX_SHOWN);
    }
}
