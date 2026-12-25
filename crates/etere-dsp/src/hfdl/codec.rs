//! Sequences, frame check, convolutional code and interleaver of HFDL
//! (ICAO AMCP/5, 1998, appendix C, 2.2.2).

use num_complex::Complex32;

/// Data rates and slot lengths, with the M1 shift that announces them
/// (figure A.1).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Format {
    /// User bits per second: 300, 600, 1200 or 1800.
    pub rate: u32,
    /// 1 (1.8 s of data) or 2 (4.2 s).
    pub slots: u8,
    /// Shift of the M1 sequence, symbols.
    pub shift: usize,
}

pub const FORMATS: [Format; 8] = [
    Format { rate: 300, slots: 1, shift: 72 },
    Format { rate: 600, slots: 1, shift: 82 },
    Format { rate: 1200, slots: 1, shift: 113 },
    Format { rate: 1800, slots: 1, shift: 123 },
    Format { rate: 300, slots: 2, shift: 61 },
    Format { rate: 600, slots: 2, shift: 103 },
    Format { rate: 1200, slots: 2, shift: 93 },
    Format { rate: 1800, slots: 2, shift: 9 },
];

/// Data symbols and known symbols of a frame.
pub const FRAME_DATA: usize = 30;
pub const FRAME: usize = 45;
/// Known symbols before the data: A A M1 M2 T x 9.
pub const PREAMBLE: usize = 531;
/// Symbols of plain tone before them.
pub const PREKEY: usize = 448;
pub const SYMBOL_RATE: f64 = 1800.0;

impl Format {
    /// Frames of 45 symbols.
    pub fn frames(self) -> usize {
        if self.slots == 1 {
            72
        } else {
            168
        }
    }
    /// Coded chips per symbol (the constellation has 2^k points).
    pub fn k(self) -> usize {
        match self.rate {
            1800 => 3,
            1200 => 2,
            _ => 1,
        }
    }
    /// Coded chips of the burst.
    pub fn chips(self) -> usize {
        self.frames() * FRAME_DATA * self.k()
    }
    /// Bits of the burst (user, flush and fill).
    pub fn bits(self) -> usize {
        self.chips() / if self.rate == 300 { 4 } else { 2 }
    }
    /// Symbols from the first A to the end.
    pub fn symbols(self) -> usize {
        PREAMBLE + self.frames() * FRAME
    }
}

fn bits(s: &str) -> Vec<u8> {
    s.bytes().filter(|b| *b != b' ').map(|b| b - b'0').collect()
}

/// The 127-symbol sequence A.
pub fn seq_a() -> Vec<u8> {
    bits("010 1101 1101 1110 0011 1010 0010 1011 1000 0001 1110 1100 1100 0100 1001 1100 1111 1001 0000 0100 0110 1010 1001 1011 0100 1010 0001 0110 0001 1001 0111 1111")
}

/// The 127-symbol sequence M1, unshifted. The document's print lacks 7 of
/// its bits near the end: it is the 7-stage shift-register sequence whose
/// recurrence the printed part follows.
pub fn seq_m1() -> Vec<u8> {
    let mut v = bits("0111011");
    while v.len() < 127 {
        let n = v.len();
        v.push(M1_TAPS.iter().fold(0, |a, &t| a ^ v[n - t]));
    }
    v
}

/// b(n) = b(n-1) + b(n-2) + b(n-3) + b(n-7).
const M1_TAPS: [usize; 4] = [1, 2, 3, 7];

/// The 15-symbol known part of every frame.
pub const SEQ_T: [u8; 15] = [0, 0, 0, 1, 0, 0, 1, 1, 0, 1, 0, 1, 1, 1, 1];

/// Scrambling pattern of the data symbols, period 120, most significant
/// bit first.
const SCRAMBLE: u128 = 0x0013_1BC4_250F_8C15_EFCD_6AEC_996E_2368;

/// +1 or -1 for data symbol `i` of the burst.
pub fn scramble(i: usize) -> f32 {
    if SCRAMBLE >> (119 - i % 120) & 1 == 1 {
        -1.0
    } else {
        1.0
    }
}

/// The 531 known symbols of a format (+1 / -1).
pub fn preamble(f: Format) -> Vec<f32> {
    let (a, m) = (seq_a(), seq_m1());
    let m1: Vec<u8> = (0..127).map(|i| m[(i + f.shift) % 127]).collect();
    let mut v = Vec::with_capacity(PREAMBLE);
    v.extend_from_slice(&a);
    v.extend_from_slice(&a);
    v.extend_from_slice(&m1);
    v.extend_from_slice(&m1[..15]);
    for _ in 0..9 {
        v.extend_from_slice(&SEQ_T);
    }
    v.into_iter().map(|b| 1.0 - 2.0 * b as f32).collect()
}

/// X.25 register after `data` (seeded with ones, not complemented).
pub fn crc(data: &[u8]) -> u16 {
    let mut r = 0xFFFFu16;
    for &o in data {
        r ^= o as u16;
        for _ in 0..8 {
            r = if r & 1 != 0 { r >> 1 ^ 0x8408 } else { r >> 1 };
        }
    }
    r
}

/// A frame followed by its two octets of FCS.
pub fn fcs_ok(b: &[u8]) -> bool {
    b.len() > 2 && !crc(&b[..b.len() - 2]) == u16::from_le_bytes([b[b.len() - 2], b[b.len() - 1]])
}

/// For every coded chip of the encoder, its place in the order of sending.
pub fn interleave_map(f: Format) -> Vec<u32> {
    let n = f.chips();
    let cols = n / 40;
    let dec = if f.slots == 1 { 17 } else { 23 };
    // Read order: the column steps back at every row, and at the end of
    // the 40 rows goes on from where it was, plus one.
    let mut place = vec![0u32; n];
    let (mut row, mut col) = (0usize, 0usize);
    for i in 0..n {
        place[row * cols + col] = i as u32;
        col = (col + cols - dec % cols) % cols;
        row += 1;
        if row == 40 {
            row = 0;
            col = (col + 1) % cols;
        }
    }
    // Write order: rows 0, 9, 18 ... of one column after the other.
    (0..n).map(|j| place[(j * 9) % 40 * cols + j / 40]).collect()
}

/// Constellation point of `k` chips, bit 0 of `chips` the first chip out of
/// the interleaver (the right-most of the document's table).
pub fn point(k: usize, chips: usize) -> Complex32 {
    let eighths = match k {
        1 => [0, 4][chips],
        2 => [0, 2, 6, 4][chips],
        _ => [0, 1, 3, 2, 7, 6, 4, 5][chips],
    };
    Complex32::from_polar(1.0, eighths as f32 * std::f32::consts::FRAC_PI_4)
}

/// Encoder outputs (G1 = 133, G2 = 171 octal) for the register `x`: the
/// new bit on top, then the six before it.
fn chips_of(x: usize) -> (u8, u8) {
    (((x & 0o133).count_ones() & 1) as u8, ((x & 0o171).count_ones() & 1) as u8)
}

/// Rate 1/2 encoder (register starting from zeros), for the tests.
#[cfg(test)]
pub fn encode(bits: &[u8]) -> Vec<u8> {
    let mut s = 0usize;
    let mut out = Vec::with_capacity(2 * bits.len());
    for &b in bits {
        let x = (b as usize) << 6 | s;
        let (c1, c2) = chips_of(x);
        out.extend([c1, c2]);
        s = x >> 1;
    }
    out
}

const STATES: usize = 64;
const FAR: f32 = -1e9;

/// Soft decoder of the rate 1/2 code. All soft values are log-likelihood
/// ratios, positive for 0.
pub struct Fec {
    /// Signs of the two chips for register `2 s' + o` (new state `s'`, the
    /// oldest bit `o`), split by `o`.
    s1: [[f32; STATES]; 2],
    s2: [[f32; STATES]; 2],
    alpha: Vec<[f32; STATES]>,
}

impl Default for Fec {
    fn default() -> Self {
        let mut f = Fec { s1: [[0.0; STATES]; 2], s2: [[0.0; STATES]; 2], alpha: Vec::new() };
        for s in 0..STATES {
            for o in 0..2 {
                let (a, b) = chips_of(s << 1 | o);
                f.s1[o][s] = 0.5 - a as f32;
                f.s2[o][s] = 0.5 - b as f32;
            }
        }
        f
    }
}

/// Old states splayed for the new ones: those reached with oldest bit 0
/// and with 1.
fn splay(m: &[f32; STATES]) -> ([f32; STATES], [f32; STATES]) {
    let (mut a, mut b) = ([0.0; STATES], [0.0; STATES]);
    for t in 0..32 {
        a[t] = m[2 * t];
        a[t + 32] = m[2 * t];
        b[t] = m[2 * t + 1];
        b[t + 32] = m[2 * t + 1];
    }
    (a, b)
}

impl Fec {
    /// The most likely bits (Viterbi, from and to the zero state).
    pub fn viterbi(&self, l: &[f32]) -> Vec<u8> {
        let n = l.len() / 2;
        let mut m = [FAR; STATES];
        m[0] = 0.0;
        let mut back = vec![0u64; n];
        for (i, bk) in back.iter_mut().enumerate() {
            let (l1, l2) = (l[2 * i], l[2 * i + 1]);
            let (a, b) = splay(&m);
            let mut take = [0u8; STATES];
            let mut top = f32::NEG_INFINITY;
            for s in 0..STATES {
                let x = a[s] + self.s1[0][s] * l1 + self.s2[0][s] * l2;
                let y = b[s] + self.s1[1][s] * l1 + self.s2[1][s] * l2;
                take[s] = (y > x) as u8;
                m[s] = x.max(y);
            }
            for v in &m {
                top = top.max(*v);
            }
            for v in &mut m {
                *v -= top;
            }
            *bk = take.iter().enumerate().fold(0, |w, (s, &t)| w | (t as u64) << s);
        }
        let mut out = vec![0u8; n];
        let mut s = 0usize;
        for i in (0..n).rev() {
            out[i] = (s >> 5) as u8;
            s = (s << 1 & 63) | (back[i] >> s & 1) as usize;
        }
        out
    }

    /// Soft output (max-log BCJR): the a-posteriori values of the coded
    /// chips into `app`; the bits decided. Bits from `zero_from` on are
    /// known to be 0 (fill bits).
    pub fn soft(&mut self, l: &[f32], zero_from: usize, app: &mut Vec<f32>) -> Vec<u8> {
        let n = l.len() / 2;
        let mut alpha = std::mem::take(&mut self.alpha);
        alpha.clear();
        alpha.reserve(n + 1);
        let mut m = [FAR; STATES];
        m[0] = 0.0;
        alpha.push(m);
        for i in 0..n {
            let (l1, l2) = (l[2 * i], l[2 * i + 1]);
            let (a, b) = splay(&m);
            for s in 0..STATES {
                let x = a[s] + self.s1[0][s] * l1 + self.s2[0][s] * l2;
                let y = b[s] + self.s1[1][s] * l1 + self.s2[1][s] * l2;
                m[s] = x.max(y);
            }
            if i >= zero_from {
                m[32..].fill(FAR);
            }
            let top = m.iter().fold(f32::NEG_INFINITY, |a, &v| a.max(v));
            for v in &mut m {
                *v = (*v - top).max(FAR);
            }
            alpha.push(m);
        }
        app.clear();
        app.resize(2 * n, 0.0);
        let mut out = vec![0u8; n];
        let mut beta = [FAR; STATES];
        beta[0] = 0.0;
        for i in (0..n).rev() {
            let (l1, l2) = (l[2 * i], l[2 * i + 1]);
            if i >= zero_from {
                beta[32..].fill(FAR);
            }
            let (a, b) = splay(&alpha[i]);
            // Metrics of the 128 branches, split by the oldest bit.
            let (mut x, mut y) = ([0.0f32; STATES], [0.0f32; STATES]);
            let (mut gx, mut gy) = ([0.0f32; STATES], [0.0f32; STATES]);
            for s in 0..STATES {
                gx[s] = beta[s] + self.s1[0][s] * l1 + self.s2[0][s] * l2;
                gy[s] = beta[s] + self.s1[1][s] * l1 + self.s2[1][s] * l2;
                x[s] = a[s] + gx[s];
                y[s] = b[s] + gy[s];
            }
            let best = |sx: &[f32; STATES], sy: &[f32; STATES]| {
                let (mut p, mut q) = ([f32::NEG_INFINITY; 8], [f32::NEG_INFINITY; 8]);
                for g in 0..8 {
                    for k in 0..8 {
                        let s = 8 * g + k;
                        let (u, v) = (x[s], y[s]);
                        p[k] = p[k].max(if sx[s] > 0.0 { u } else { f32::NEG_INFINITY }).max(if sy[s] > 0.0 { v } else { f32::NEG_INFINITY });
                        q[k] = q[k].max(if sx[s] < 0.0 { u } else { f32::NEG_INFINITY }).max(if sy[s] < 0.0 { v } else { f32::NEG_INFINITY });
                    }
                }
                let f = |z: &[f32; 8]| z.iter().fold(f32::NEG_INFINITY, |a, &v| a.max(v));
                (f(&p) - f(&q)).clamp(-200.0, 200.0)
            };
            app[2 * i] = best(&self.s1[0], &self.s1[1]);
            app[2 * i + 1] = best(&self.s2[0], &self.s2[1]);
            let top = |r: std::ops::Range<usize>| r.fold(f32::NEG_INFINITY, |a, s| a.max(x[s]).max(y[s]));
            out[i] = (top(32..64) > top(0..32)) as u8;
            // Old state 2t + o leads to t and t + 32.
            let mut t_max = f32::NEG_INFINITY;
            for t in 0..32 {
                beta[2 * t] = gx[t].max(gx[t + 32]);
                beta[2 * t + 1] = gy[t].max(gy[t + 32]);
                t_max = t_max.max(beta[2 * t]).max(beta[2 * t + 1]);
            }
            for v in &mut beta {
                *v = (*v - t_max).max(FAR);
            }
        }
        self.alpha = alpha;
        out
    }

    pub fn heap_bytes(&self) -> usize {
        self.alpha.capacity() * STATES * 4
    }

    /// Gives back the memory of a long burst.
    pub fn release(&mut self) {
        self.alpha = Vec::new();
    }
}

/// Octets of a bit stream, least significant bit first.
pub fn octets(bits: &[u8]) -> Vec<u8> {
    bits.as_chunks::<8>().0.iter().map(|c| c.iter().rev().fold(0, |a, &b| a << 1 | b)).collect()
}
