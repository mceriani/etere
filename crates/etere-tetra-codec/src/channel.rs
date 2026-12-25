//! TCH/S channel coding (EN 300 395-2 clause 5).
//!
//! Bit conventions: speech frames are 137 bits (0/1) in the order the speech
//! coder produces them; coded bits are 0/1; received soft values are `f32`
//! with positive = 0 (the convention of `etere-dsp`'s demodulator), their
//! magnitude the confidence.
//!
//! A full traffic slot (432 type-4 bits) carries two speech frames:
//! class 0 (2 x 51 bits, unprotected), class 1 (2 x 56 bits, rate 8/12),
//! class 2 (2 x 30 bits + 8 CRC bits + 4 tail bits, rate 8/18); the two
//! frames' bits alternate within each class. With frame stealing the first
//! half slot carries signalling and the second half (216 bits) one speech
//! frame: class 0 51 bits, class 1 56 bits at 8/12, class 2 30 bits + 4 CRC
//! bits + 4 tail bits at 8/17; that frame is the second speech frame of the
//! slot.

use crate::tables::*;

/// Bits of one speech frame (30 ms).
pub const FRAME_BITS: usize = 137;
/// Type-4 bits of a full traffic slot.
pub const SLOT_BITS: usize = 432;
/// Type-4 bits of a half slot.
pub const HALF_BITS: usize = 216;

const N0: usize = 51;
const N1: usize = 56;
const N2: usize = 30;
/// Tail bits emptying the encoder (constraint length 5).
const TAIL: usize = 4;
/// Generator polynomials; bit 4 = current input, bit 0 = oldest.
const G: [u8; 3] = [0x1F, 0x1B, 0x15];
/// Puncturing period.
const PERIOD: usize = 8;
/// Interleaver matrix of a full slot.
const LINES: usize = 24;
const COLUMNS: usize = 18;
/// Block interleaver of the half slot.
const HALF_A: usize = 101;

/// Longest trellis: class 1 + class 2 + CRC + tail of a full slot.
const MAX_STEPS: usize = 2 * N1 + 2 * N2 + 8 + TAIL;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Mode {
    /// Full slot, two speech frames.
    Full,
    /// Second half slot after a stolen first half, one speech frame.
    Stolen,
}

struct Geometry {
    /// Speech frames carried.
    frames: usize,
    crc: &'static [&'static [u8]],
    class2_punct: &'static [u8; 24],
    coded: usize,
}

const CRC_FULL: [&[u8]; 8] = [&TAB_CRC1, &TAB_CRC2, &TAB_CRC3, &TAB_CRC4, &TAB_CRC5, &TAB_CRC6, &TAB_CRC7, &TAB_CRC8];
const CRC_STOLEN: [&[u8]; 4] = [&FS_TAB_CRC1, &FS_TAB_CRC2, &FS_TAB_CRC3, &FS_TAB_CRC4];

impl Mode {
    fn geometry(self) -> Geometry {
        match self {
            Mode::Full => Geometry { frames: 2, crc: &CRC_FULL, class2_punct: &A2, coded: SLOT_BITS },
            Mode::Stolen => Geometry { frames: 1, crc: &CRC_STOLEN, class2_punct: &FS_A2, coded: HALF_BITS },
        }
    }
}

impl Geometry {
    fn n0(&self) -> usize {
        N0 * self.frames
    }
    fn n1(&self) -> usize {
        N1 * self.frames
    }
    fn n2(&self) -> usize {
        N2 * self.frames
    }
    /// Information bits through the convolutional code (with the tail).
    fn steps(&self) -> usize {
        self.n1() + self.n2() + self.crc.len() + TAIL
    }
    /// Puncturing pattern of trellis step `t` (rows: generator 1, 2, 3).
    fn pattern(&self, t: usize) -> [bool; 3] {
        let (tab, i) = if t < self.n1() { (&A1, t % PERIOD) } else { (self.class2_punct, (t - self.n1()) % PERIOD) };
        [tab[i] != 0, tab[PERIOD + i] != 0, tab[2 * PERIOD + i] != 0]
    }
}

/// Coded bits of the 5-bit register `reg` (bit 4 = current input).
fn outputs(reg: u8) -> [u8; 3] {
    G.map(|g| ((reg & g).count_ones() & 1) as u8)
}

/// Reorders the speech frames into the classes: `ordered` receives class 0,
/// class 1, class 2 (frames alternating when there are two).
fn build_classes(frames: &[[u8; FRAME_BITS]], ordered: &mut [u8]) {
    let k = frames.len();
    let mut pos = 0;
    for tab in [&TAB0[..], &TAB1[..], &TAB2[..]] {
        for &b in tab {
            for f in frames {
                ordered[pos] = f[b as usize - 1];
                pos += 1;
            }
        }
    }
    debug_assert_eq!(pos, k * FRAME_BITS);
}

/// Inverse of [`build_classes`].
fn unbuild_classes(ordered: &[u8], frames: &mut [[u8; FRAME_BITS]]) {
    let mut pos = 0;
    for tab in [&TAB0[..], &TAB1[..], &TAB2[..]] {
        for &b in tab {
            for f in frames.iter_mut() {
                f[b as usize - 1] = ordered[pos];
                pos += 1;
            }
        }
    }
}

/// CRC bits of class 2 (`class2` = the class 2 bits in transmission order).
fn crc_bits(g: &Geometry, class2: &[u8], out: &mut [u8]) {
    for (j, sel) in g.crc.iter().enumerate() {
        out[j] = sel.iter().fold(0u8, |a, &r| a ^ class2[r as usize - 1]);
    }
}

/// Type-3 bits (before interleaving) of the frames.
fn encode_type3(mode: Mode, frames: &[[u8; FRAME_BITS]], out: &mut [u8]) {
    let g = mode.geometry();
    assert_eq!(frames.len(), g.frames);
    let mut ordered = [0u8; 2 * FRAME_BITS + 8 + TAIL];
    let n = g.frames * FRAME_BITS;
    build_classes(frames, &mut ordered[..n]);
    let (head, crc) = ordered.split_at_mut(n);
    crc_bits(&g, &head[g.n0() + g.n1()..], &mut crc[..g.crc.len()]);
    // Tail bits are already zero.
    let n0 = g.n0();
    out[..n0].copy_from_slice(&ordered[..n0]);
    let mut o = n0;
    let mut state = 0u8;
    for t in 0..g.steps() {
        let u = ordered[n0 + t];
        let reg = (u << 4) | state;
        let c = outputs(reg);
        for (k, keep) in g.pattern(t).into_iter().enumerate() {
            if keep {
                out[o] = c[k];
                o += 1;
            }
        }
        state = reg >> 1;
    }
    assert_eq!(o, g.coded, "puncturing does not fill the block");
}

/// Type-4 bits of a full traffic slot carrying `frames`.
pub fn encode_full(frames: &[[u8; FRAME_BITS]; 2]) -> [u8; SLOT_BITS] {
    let mut t3 = [0u8; SLOT_BITS];
    encode_type3(Mode::Full, frames, &mut t3);
    let mut t4 = [0u8; SLOT_BITS];
    for l in 0..LINES {
        for c in 0..COLUMNS {
            t4[c * LINES + l] = t3[l * COLUMNS + c];
        }
    }
    t4
}

/// Type-4 bits of the second half slot carrying `frame` when the first half
/// is stolen.
pub fn encode_stolen(frame: &[u8; FRAME_BITS]) -> [u8; HALF_BITS] {
    let mut t3 = [0u8; HALF_BITS];
    encode_type3(Mode::Stolen, std::slice::from_ref(frame), &mut t3);
    let mut t4 = [0u8; HALF_BITS];
    for (i, &b) in t3.iter().enumerate() {
        t4[(HALF_A * (i + 1)) % HALF_BITS] = b;
    }
    t4
}

/// Two speech frames of a full slot with their bad frame indicators.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SlotFrames {
    pub frames: [[u8; FRAME_BITS]; 2],
    pub bfi: [bool; 2],
}

/// Channel decoder: scratch buffers kept between calls (no allocation per
/// slot). One per timeslot is not required (no state between slots), but
/// cheap.
pub struct ChannelDecoder {
    t3: [f32; SLOT_BITS],
    decisions: [u16; MAX_STEPS],
    ordered: [u8; 2 * FRAME_BITS + 8 + TAIL],
}

impl Default for ChannelDecoder {
    fn default() -> Self {
        Self::new()
    }
}

/// Trellis: for arrival state `s` (bit 3 = newest input) and the bit
/// `lsb` shifted out of the departure state, the departure state and the
/// three coded bits.
struct Trellis {
    prev: [[u8; 2]; 16],
    out: [[[u8; 3]; 2]; 16],
}

const fn trellis() -> Trellis {
    let mut prev = [[0u8; 2]; 16];
    let mut out = [[[0u8; 3]; 2]; 16];
    let mut s = 0;
    while s < 16 {
        let mut lsb = 0;
        while lsb < 2 {
            let old = (((s & 7) << 1) | lsb) as u8;
            let reg = (((s >> 3) as u8) << 4) | old;
            prev[s][lsb] = old;
            let mut k = 0;
            while k < 3 {
                out[s][lsb][k] = ((reg & G[k]).count_ones() & 1) as u8;
                k += 1;
            }
            lsb += 1;
        }
        s += 1;
    }
    Trellis { prev, out }
}

const TRELLIS: Trellis = trellis();

impl ChannelDecoder {
    pub fn new() -> Self {
        ChannelDecoder { t3: [0.0; SLOT_BITS], decisions: [0; MAX_STEPS], ordered: [0; 2 * FRAME_BITS + 8 + TAIL] }
    }

    /// Decodes the de-interleaved soft bits in `self.t3`; returns whether
    /// the CRC fails (bad frame indicator). The class bits end up in
    /// `self.ordered`.
    fn decode_type3(&mut self, mode: Mode) -> bool {
        let g = mode.geometry();
        let n0 = g.n0();
        for i in 0..n0 {
            self.ordered[i] = (self.t3[i] < 0.0) as u8;
        }
        let steps = g.steps();
        let mut metric = [f32::NEG_INFINITY; 16];
        metric[0] = 0.0;
        let mut r = n0;
        for t in 0..steps {
            let pat = g.pattern(t);
            let mut rx = [0f32; 3];
            for k in 0..3 {
                if pat[k] {
                    rx[k] = self.t3[r];
                    r += 1;
                }
            }
            let mut next = [f32::NEG_INFINITY; 16];
            let mut dec = 0u16;
            for (s, nx) in next.iter_mut().enumerate() {
                let mut best = f32::NEG_INFINITY;
                for lsb in 0..2 {
                    let p = TRELLIS.prev[s][lsb] as usize;
                    let o = TRELLIS.out[s][lsb];
                    // Positive soft value = 0.
                    let bm: f32 = (0..3).map(|k| if o[k] == 0 { rx[k] } else { -rx[k] }).sum();
                    let m = metric[p] + bm;
                    if m > best {
                        best = m;
                        if lsb == 1 {
                            dec |= 1 << s;
                        }
                    }
                }
                *nx = best;
            }
            self.decisions[t] = dec;
            metric = next;
        }
        debug_assert_eq!(r, g.coded);
        // Terminated trellis: trace back from state 0.
        let mut s = 0usize;
        for t in (0..steps).rev() {
            self.ordered[n0 + t] = (s >> 3) as u8;
            let lsb = (self.decisions[t] >> s) as usize & 1;
            s = TRELLIS.prev[s][lsb] as usize;
        }
        let n = g.frames * FRAME_BITS;
        let mut crc = [0u8; 8];
        crc_bits(&g, &self.ordered[n0 + g.n1()..n], &mut crc[..g.crc.len()]);
        crc[..g.crc.len()] != self.ordered[n..n + g.crc.len()]
    }

    /// Decodes a full traffic slot (432 type-4 soft bits, descrambled).
    pub fn decode_full(&mut self, soft: &[f32; SLOT_BITS]) -> SlotFrames {
        for l in 0..LINES {
            for c in 0..COLUMNS {
                self.t3[l * COLUMNS + c] = soft[c * LINES + l];
            }
        }
        let bad = self.decode_type3(Mode::Full);
        let mut frames = [[0u8; FRAME_BITS]; 2];
        unbuild_classes(&self.ordered[..2 * FRAME_BITS], &mut frames);
        SlotFrames { frames, bfi: [bad; 2] }
    }

    /// Decodes the second half slot after a stolen first half (216 type-4
    /// soft bits, descrambled): the slot's second speech frame and its bad
    /// frame indicator.
    pub fn decode_stolen(&mut self, soft: &[f32; HALF_BITS]) -> ([u8; FRAME_BITS], bool) {
        for i in 0..HALF_BITS {
            self.t3[i] = soft[(HALF_A * (i + 1)) % HALF_BITS];
        }
        let bad = self.decode_type3(Mode::Stolen);
        let mut frame = [[0u8; FRAME_BITS]; 1];
        unbuild_classes(&self.ordered[..FRAME_BITS], &mut frame);
        (frame[0], bad)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// xorshift64*.
    struct Rng(u64);
    impl Rng {
        fn next(&mut self) -> u64 {
            self.0 ^= self.0 >> 12;
            self.0 ^= self.0 << 25;
            self.0 ^= self.0 >> 27;
            self.0.wrapping_mul(0x2545_F491_4F6C_DD1D)
        }
        fn bit(&mut self) -> u8 {
            (self.next() >> 63) as u8
        }
        fn unit(&mut self) -> f64 {
            (self.next() >> 11) as f64 / (1u64 << 53) as f64
        }
        fn gauss(&mut self) -> f64 {
            let (u, v) = (self.unit().max(1e-300), self.unit());
            (-2.0 * u.ln()).sqrt() * (2.0 * std::f64::consts::PI * v).cos()
        }
        fn frame(&mut self) -> [u8; FRAME_BITS] {
            std::array::from_fn(|_| self.bit())
        }
    }

    fn soft<const N: usize>(bits: &[u8; N]) -> [f32; N] {
        bits.map(|b| if b == 0 { 1.0 } else { -1.0 })
    }

    #[test]
    fn tables_are_a_partition_of_the_frame() {
        let mut seen = [0u8; FRAME_BITS];
        for &b in TAB0.iter().chain(&TAB1).chain(&TAB2) {
            seen[b as usize - 1] += 1;
        }
        assert!(seen.iter().all(|&n| n == 1));
        // Coded sizes: 102 + 168 + 162 = 432; 51 + 84 + 81 = 216.
        for (mode, n) in [(Mode::Full, SLOT_BITS), (Mode::Stolen, HALF_BITS)] {
            let g = mode.geometry();
            let coded: usize = (0..g.steps()).map(|t| g.pattern(t).iter().filter(|&&p| p).count()).sum();
            assert_eq!(g.n0() + coded, n, "{mode:?}");
        }
    }

    #[test]
    fn interleavers_are_permutations() {
        let mut seen = [false; HALF_BITS];
        for i in 0..HALF_BITS {
            let k = (HALF_A * (i + 1)) % HALF_BITS;
            assert!(!seen[k]);
            seen[k] = true;
        }
    }

    /// K3: round trip without errors, 1000 slots in each mode.
    #[test]
    fn round_trip_exact() {
        let mut rng = Rng(0x7e7a);
        let mut dec = ChannelDecoder::new();
        for _ in 0..1000 {
            let fr = [rng.frame(), rng.frame()];
            let got = dec.decode_full(&soft(&encode_full(&fr)));
            assert_eq!(got, SlotFrames { frames: fr, bfi: [false, false] });
            let f = rng.frame();
            assert_eq!(dec.decode_stolen(&soft(&encode_stolen(&f))), (f, false));
        }
    }

    /// K3: 1 % random errors on hard bits. Class 0 has no protection at
    /// all (102 of the 432 bits of a full slot, 51 of 216 with stealing),
    /// so a whole slot comes back exact only when no error hits class 0:
    /// expected 0.99^102 = 35.9 % (full) and 0.99^51 = 59.9 % (stolen).
    /// Class 1 is coded at rate 2/3 and not covered by the CRC; class 2
    /// (rate 4/9 or 8/17) is the class the CRC checks. The test prints the
    /// three figures and asserts only what the code guarantees here: class
    /// 2 survives and the CRC does not flag good class 2 bits.
    #[test]
    fn one_percent_hard_errors() {
        let mut rng = Rng(99);
        let mut dec = ChannelDecoder::new();
        let n = 1000;
        let (mut exact, mut c1_ok, mut c2_ok, mut bfi0) = ([0u32; 2], [0u32; 2], [0u32; 2], [0u32; 2]);
        let class = |t: &[u8]| -> Vec<usize> { t.iter().map(|&b| b as usize - 1).collect() };
        let (c1, c2) = (class(&TAB1), class(&TAB2));
        let same = |a: &[u8; FRAME_BITS], b: &[u8; FRAME_BITS], idx: &[usize]| idx.iter().all(|&i| a[i] == b[i]);
        for _ in 0..n {
            let fr = [rng.frame(), rng.frame()];
            let mut s = soft(&encode_full(&fr));
            for v in s.iter_mut() {
                if rng.unit() < 0.01 {
                    *v = -*v;
                }
            }
            let got = dec.decode_full(&s);
            exact[0] += (got.frames == fr) as u32;
            c1_ok[0] += (same(&got.frames[0], &fr[0], &c1) && same(&got.frames[1], &fr[1], &c1)) as u32;
            c2_ok[0] += (same(&got.frames[0], &fr[0], &c2) && same(&got.frames[1], &fr[1], &c2)) as u32;
            bfi0[0] += !got.bfi[0] as u32;
            let f = rng.frame();
            let mut s = soft(&encode_stolen(&f));
            for v in s.iter_mut() {
                if rng.unit() < 0.01 {
                    *v = -*v;
                }
            }
            let (g, bad) = dec.decode_stolen(&s);
            exact[1] += (g == f) as u32;
            c1_ok[1] += same(&g, &f, &c1) as u32;
            c2_ok[1] += same(&g, &f, &c2) as u32;
            bfi0[1] += !bad as u32;
        }
        eprintln!(
            "K3 1 % errors, {n} slots [full, stolen]: whole frames exact {exact:?}, class 1 exact {c1_ok:?}, class 2 exact {c2_ok:?}, BFI 0 {bfi0:?}"
        );
        assert!(c2_ok[0] >= 990 && c2_ok[1] >= 990, "{c2_ok:?}");
        assert!(bfi0[0] >= c2_ok[0] - 5 && bfi0[1] >= c2_ok[1] - 5, "{bfi0:?}");
    }

    /// Every single error in the coded classes is corrected (the code's
    /// free distance is above 2), in both modes and at every position.
    #[test]
    fn every_single_error_is_corrected() {
        let mut rng = Rng(3);
        let mut dec = ChannelDecoder::new();
        let fr = [rng.frame(), rng.frame()];
        let clean = soft(&encode_full(&fr));
        let mut t3_of_t4 = [0usize; SLOT_BITS];
        for l in 0..LINES {
            for c in 0..COLUMNS {
                t3_of_t4[c * LINES + l] = l * COLUMNS + c;
            }
        }
        for k in 0..SLOT_BITS {
            if t3_of_t4[k] < 2 * N0 {
                continue;
            }
            let mut s = clean;
            s[k] = -s[k];
            assert_eq!(dec.decode_full(&s).frames, fr, "full, type-4 bit {k}");
        }
        let f = rng.frame();
        let clean = soft(&encode_stolen(&f));
        for i in N0..HALF_BITS {
            let mut s = clean;
            let k = (HALF_A * (i + 1)) % HALF_BITS;
            s[k] = -s[k];
            assert_eq!(dec.decode_stolen(&s), (f, false), "stolen, type-3 bit {i}");
        }
    }

    /// K3: random input sets the bad frame indicator. The CRC has 8 bits in
    /// a full slot (a random frame passes with probability 1/256) and only
    /// 4 with frame stealing (1/16): expected 99.6 % and 93.75 %.
    #[test]
    fn random_input_sets_the_bfi() {
        let mut rng = Rng(5);
        let mut dec = ChannelDecoder::new();
        let n = 10_000;
        let (mut full, mut stolen) = (0u32, 0u32);
        for _ in 0..n {
            let s: [f32; SLOT_BITS] = std::array::from_fn(|_| rng.gauss() as f32);
            full += dec.decode_full(&s).bfi[0] as u32;
            let h: [f32; HALF_BITS] = std::array::from_fn(|_| rng.gauss() as f32);
            stolen += dec.decode_stolen(&h).1 as u32;
        }
        eprintln!("random input, {n} slots: BFI set full {full}, stolen {stolen}");
        assert!(full as f64 >= 0.98 * n as f64, "{full}");
        assert!((0.92..0.955).contains(&(stolen as f64 / n as f64)), "{stolen}");
    }

    /// Soft decoding with Gaussian noise: Eb/N0 of the channel bits about
    /// 3 dB still gives mostly good frames.
    #[test]
    fn soft_decisions_help() {
        let mut rng = Rng(17);
        let mut dec = ChannelDecoder::new();
        let mut good = 0;
        for _ in 0..500 {
            let fr = [rng.frame(), rng.frame()];
            let s = soft(&encode_full(&fr)).map(|v| v + 0.5 * rng.gauss() as f32);
            let got = dec.decode_full(&s);
            good += (!got.bfi[0]) as u32;
        }
        assert!(good >= 450, "{good}");
    }
}
