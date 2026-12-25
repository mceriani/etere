//! Channel coding of DAB (ETSI EN 300 401): CRC (annex E), energy dispersal
//! (clause 10), the convolutional mother code and its puncturing (clause 11,
//! tables 13, 18 and 20), Viterbi decoding, time interleaving (clause 12).

/// CRC of the FIBs, of the X-PAD data groups and of the DAB+ access units:
/// G(x) = x^16 + x^12 + x^5 + 1, registers set to one, complemented.
pub fn crc16(data: &[u8]) -> u16 {
    let mut c: u16 = 0xFFFF;
    for &b in data {
        c ^= (b as u16) << 8;
        for _ in 0..8 {
            c = if c & 0x8000 != 0 { (c << 1) ^ 0x1021 } else { c << 1 };
        }
    }
    !c
}

/// Whether `data` ends with the right CRC of what precedes it.
pub fn crc16_ok(data: &[u8]) -> bool {
    if data.len() < 2 {
        return false;
    }
    let n = data.len() - 2;
    crc16(&data[..n]) == u16::from_be_bytes([data[n], data[n + 1]])
}

/// The energy dispersal sequence (clause 10.1): P(X) = X^9 + X^5 + 1, all
/// stages at one; `n` bits, one per byte.
pub fn prbs(n: usize) -> Vec<u8> {
    let mut reg: u16 = 0x1FF;
    let mut out = Vec::with_capacity(n);
    for _ in 0..n {
        let b = (((reg >> 8) ^ (reg >> 4)) & 1) as u8;
        reg = ((reg << 1) | b as u16) & 0x1FF;
        out.push(b);
    }
    out
}

/// Puncturing vectors PI = 1..24 (table 13): bit 31 is v(PI,0).
const PUNCT: [u32; 24] = [
    0b1100_1000_1000_1000_1000_1000_1000_1000,
    0b1100_1000_1000_1000_1100_1000_1000_1000,
    0b1100_1000_1100_1000_1100_1000_1000_1000,
    0b1100_1000_1100_1000_1100_1000_1100_1000,
    0b1100_1100_1100_1000_1100_1000_1100_1000,
    0b1100_1100_1100_1000_1100_1100_1100_1000,
    0b1100_1100_1100_1100_1100_1100_1100_1000,
    0b1100_1100_1100_1100_1100_1100_1100_1100,
    0b1110_1100_1100_1100_1100_1100_1100_1100,
    0b1110_1100_1100_1100_1110_1100_1100_1100,
    0b1110_1100_1110_1100_1110_1100_1100_1100,
    0b1110_1100_1110_1100_1110_1100_1110_1100,
    0b1110_1110_1110_1100_1110_1100_1110_1100,
    0b1110_1110_1110_1100_1110_1110_1110_1100,
    0b1110_1110_1110_1110_1110_1110_1110_1100,
    0b1110_1110_1110_1110_1110_1110_1110_1110,
    0b1111_1110_1110_1110_1110_1110_1110_1110,
    0b1111_1110_1110_1110_1111_1110_1110_1110,
    0b1111_1110_1111_1110_1111_1110_1110_1110,
    0b1111_1110_1111_1110_1111_1110_1111_1110,
    0b1111_1111_1111_1110_1111_1110_1111_1110,
    0b1111_1111_1111_1110_1111_1111_1111_1110,
    0b1111_1111_1111_1111_1111_1111_1111_1110,
    0b1111_1111_1111_1111_1111_1111_1111_1111,
];

/// Puncturing vector of the 24 tail bits.
const TAIL: [u8; 24] = [1, 1, 0, 0, 1, 1, 0, 0, 1, 1, 0, 0, 1, 1, 0, 0, 1, 1, 0, 0, 1, 1, 0, 0];

/// Bit `i` (0..32) of the vector of `pi`.
fn kept(pi: u8, i: usize) -> bool {
    PUNCT[pi as usize - 1] >> (31 - i) & 1 == 1
}

/// A protection profile: consecutive runs of 128-bit blocks with their
/// puncturing index, the tail, and the padding bits after it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Profile {
    pub runs: Vec<(usize, u8)>,
    pub padding: usize,
}

impl Profile {
    /// The FIC (clause 11.2.1): 21 blocks at PI 16, 3 at PI 15.
    pub fn fic() -> Profile {
        Profile { runs: vec![(21, 16), (3, 15)], padding: 0 }
    }

    /// Equal error protection, set A (table 18), level 1..4, bit rate 8n kbit/s.
    pub fn eep_a(level: u8, n: usize) -> Option<Profile> {
        if n == 0 {
            return None;
        }
        let runs = match level {
            1 => vec![(6 * n - 3, 24), (3, 23)],
            2 if n == 1 => vec![(5, 13), (1, 12)],
            2 => vec![(2 * n - 3, 14), (4 * n + 3, 13)],
            3 => vec![(6 * n - 3, 8), (3, 7)],
            4 => vec![(4 * n - 3, 3), (2 * n + 3, 2)],
            _ => return None,
        };
        Some(Profile { runs, padding: 0 })
    }

    /// Equal error protection, set B (table 20), level 1..4, bit rate 32n kbit/s.
    pub fn eep_b(level: u8, n: usize) -> Option<Profile> {
        if n == 0 {
            return None;
        }
        let pi = match level {
            1 => (10, 9),
            2 => (6, 5),
            3 => (4, 3),
            4 => (2, 1),
            _ => return None,
        };
        Some(Profile { runs: vec![(24 * n - 3, pi.0), (3, pi.1)], padding: 0 })
    }

    /// Information bits I (128-bit blocks = 32 information bits each).
    pub fn info_bits(&self) -> usize {
        32 * self.runs.iter().map(|r| r.0).sum::<usize>()
    }

    /// Length of the convolutional codeword (bits).
    pub fn coded_bits(&self) -> usize {
        self.runs.iter().map(|&(l, pi)| l * 4 * (8 + pi as usize)).sum::<usize>() + 12 + self.padding
    }
}

/// Outputs of the mother code for state `s` (bit k = a(i-1-k)) and input `a`:
/// bits 3..0 = x0, x1, x2, x3.
fn outputs(s: usize, a: usize) -> u8 {
    let b = |k: usize| (s >> k) & 1;
    let x0 = a ^ b(1) ^ b(2) ^ b(4) ^ b(5);
    let x1 = a ^ b(0) ^ b(1) ^ b(2) ^ b(5);
    let x2 = a ^ b(0) ^ b(3) ^ b(5);
    ((x0 << 3) | (x1 << 2) | (x2 << 1) | x0) as u8
}

/// The mother codeword of `bits` (one per byte), 4 (I + 6) bits.
pub fn conv_encode(bits: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(4 * (bits.len() + 6));
    let mut s = 0usize;
    for &a in bits.iter().chain([0u8; 6].iter()) {
        let o = outputs(s, a as usize);
        for k in (0..4).rev() {
            out.push((o >> k) & 1);
        }
        s = ((s << 1) | a as usize) & 63;
    }
    out
}

/// Punctures a mother codeword (`4 (I + 6)` bits) with `p`.
pub fn puncture(mother: &[u8], p: &Profile) -> Vec<u8> {
    let mut out = Vec::with_capacity(p.coded_bits());
    let mut pos = 0;
    for &(l, pi) in &p.runs {
        for _ in 0..4 * l {
            for i in 0..32 {
                if kept(pi, i) {
                    out.push(mother[pos + i]);
                }
            }
            pos += 32;
        }
    }
    for (i, &t) in TAIL.iter().enumerate() {
        if t == 1 {
            out.push(mother[pos + i]);
        }
    }
    out.extend(std::iter::repeat_n(0u8, p.padding));
    out
}

/// Soft values of the punctured codeword back in the places of the mother
/// codeword (erased bits = 0). `soft`: positive = bit 0.
pub fn depuncture(soft: &[i8], p: &Profile, out: &mut Vec<i8>) {
    let info = p.info_bits();
    out.clear();
    out.resize(4 * (info + 6), 0);
    let mut src = 0;
    let mut pos = 0;
    for &(l, pi) in &p.runs {
        let v = PUNCT[pi as usize - 1];
        for _ in 0..4 * l {
            for i in 0..32 {
                if v >> (31 - i) & 1 == 1 {
                    out[pos + i] = soft.get(src).copied().unwrap_or(0);
                    src += 1;
                }
            }
            pos += 32;
        }
    }
    for (i, &t) in TAIL.iter().enumerate() {
        if t == 1 {
            out[pos + i] = soft.get(src).copied().unwrap_or(0);
            src += 1;
        }
    }
}

/// Viterbi decoder of the mother code (64 states, terminated in state 0).
pub struct Viterbi {
    /// Output pattern of each (state, input).
    table: [[u8; 2]; 64],
    decisions: Vec<u64>,
}

impl Default for Viterbi {
    fn default() -> Self {
        Self::new()
    }
}

impl Viterbi {
    pub fn new() -> Viterbi {
        let mut table = [[0u8; 2]; 64];
        for (s, t) in table.iter_mut().enumerate() {
            *t = [outputs(s, 0), outputs(s, 1)];
        }
        Viterbi { table, decisions: Vec::new() }
    }

    /// Decodes `soft` (4 (I + 6) values, positive = bit 0) into `I` bits
    /// (one per byte) appended to `out`.
    pub fn decode(&mut self, soft: &[i8], out: &mut Vec<u8>) {
        let steps = soft.len() / 4;
        if steps < 6 {
            return;
        }
        self.forward(soft);
        self.trace(0, steps - 6, out);
    }

    /// The first `keep` bits only, from the start of a longer stream:
    /// `soft` holds them plus some 100 steps more; traced back from the best
    /// state at its end.
    pub fn decode_prefix(&mut self, soft: &[i8], keep: usize, out: &mut Vec<u8>) {
        let steps = soft.len() / 4;
        if steps < keep {
            return;
        }
        let pm = self.forward(soft);
        let best = (0..64).max_by_key(|&s| pm[s]).unwrap_or(0);
        self.trace(best, keep, out);
    }

    /// Path metrics over `soft`, the decisions kept for the trace.
    fn forward(&mut self, soft: &[i8]) -> [i32; 64] {
        let steps = soft.len() / 4;
        const NEG: i32 = i32::MIN / 4;
        let mut pm = [NEG; 64];
        pm[0] = 0;
        let mut next = [0i32; 64];
        self.decisions.clear();
        self.decisions.reserve(steps);
        for t in 0..steps {
            let q = &soft[4 * t..4 * t + 4];
            let (s0, s1, s2, s3) = (q[0] as i32, q[1] as i32, q[2] as i32, q[3] as i32);
            let mut bm = [0i32; 16];
            for (pat, m) in bm.iter_mut().enumerate() {
                let f = |bit: usize, v: i32| if (pat >> bit) & 1 == 0 { v } else { -v };
                *m = f(3, s0) + f(2, s1) + f(1, s2) + f(0, s3);
            }
            let mut dec = 0u64;
            for (ns, nx) in next.iter_mut().enumerate() {
                let a = ns & 1;
                let p0 = ns >> 1;
                let p1 = p0 | 32;
                let m0 = pm[p0] + bm[self.table[p0][a] as usize];
                let m1 = pm[p1] + bm[self.table[p1][a] as usize];
                if m1 > m0 {
                    *nx = m1;
                    dec |= 1 << ns;
                } else {
                    *nx = m0;
                }
            }
            pm = next;
            if t % 256 == 255 {
                let mx = *pm.iter().max().unwrap_or(&0);
                for v in pm.iter_mut() {
                    *v = (*v - mx).max(NEG);
                }
            }
            self.decisions.push(dec);
        }
        pm
    }

    /// Traces back from state `s` at the end, appending the first `info`
    /// bits to `out`.
    fn trace(&self, mut s: usize, info: usize, out: &mut Vec<u8>) {
        let steps = self.decisions.len();
        let start = out.len();
        out.resize(start + info, 0);
        for t in (0..steps).rev() {
            let a = (s & 1) as u8;
            if t < info {
                out[start + t] = a;
            }
            let hi = (self.decisions[t] >> s) & 1;
            s = (s >> 1) | ((hi as usize) << 5);
        }
    }
}

/// Delay (in logical frames) of bit `i mod 16` (table 21).
pub const TI_DELAY: [usize; 16] = [0, 8, 4, 12, 2, 10, 6, 14, 1, 9, 5, 13, 3, 11, 7, 15];

/// Time de-interleaver of one sub-channel (clause 12): CIFs in, logical
/// frames out 15 CIFs later.
pub struct Deinterleaver {
    n: usize,
    ring: Vec<i8>,
    /// CIFs pushed since the start (or the last reset).
    count: u64,
}

impl Deinterleaver {
    pub fn new(n: usize) -> Deinterleaver {
        Deinterleaver { n, ring: vec![0; 16 * n], count: 0 }
    }

    pub fn len(&self) -> usize {
        self.n
    }

    pub fn is_empty(&self) -> bool {
        self.n == 0
    }

    pub fn reset(&mut self) {
        self.count = 0;
    }

    pub fn memory_bytes(&self) -> usize {
        self.ring.capacity()
    }

    /// Pushes the sub-channel's soft bits of one CIF; once 16 CIFs are in,
    /// writes the de-interleaved codeword of the CIF 15 before into `out`.
    pub fn push(&mut self, cif: &[i8], out: &mut Vec<i8>) -> bool {
        let n = self.n;
        let r = self.count;
        let slot = (r % 16) as usize;
        let dst = &mut self.ring[slot * n..(slot + 1) * n];
        let m = cif.len().min(n);
        dst[..m].copy_from_slice(&cif[..m]);
        dst[m..].fill(0);
        self.count += 1;
        if r < 15 {
            return false;
        }
        let s = r - 15;
        out.clear();
        out.resize(n, 0);
        for (i, o) in out.iter_mut().enumerate() {
            let from = ((s + TI_DELAY[i % 16] as u64) % 16) as usize;
            *o = self.ring[from * n + i];
        }
        true
    }
}

/// The transmitter's interleaver (tests and the synthetic transmitter).
pub struct Interleaver {
    n: usize,
    ring: Vec<u8>,
    count: u64,
}

impl Interleaver {
    pub fn new(n: usize) -> Interleaver {
        Interleaver { n, ring: vec![0; 16 * n], count: 0 }
    }

    /// One codeword in, the CIF's bits out: c_r[i] = b_(r - d(i))[i].
    pub fn push(&mut self, b: &[u8]) -> Vec<u8> {
        let n = self.n;
        let r = self.count;
        let slot = (r % 16) as usize;
        self.ring[slot * n..(slot + 1) * n].copy_from_slice(&b[..n]);
        self.count += 1;
        (0..n)
            .map(|i| {
                let d = TI_DELAY[i % 16] as u64;
                if d > r {
                    0
                } else {
                    self.ring[(((r - d) % 16) as usize) * n + i]
                }
            })
            .collect()
    }
}

/// Packs bits (one per byte, MSB first) into bytes.
pub fn pack(bits: &[u8]) -> Vec<u8> {
    bits.chunks(8).map(|c| c.iter().fold(0u8, |a, &b| (a << 1) | (b & 1)) << (8 - c.len())).collect()
}

/// Unpacks bytes into bits (MSB first).
pub fn unpack(bytes: &[u8]) -> Vec<u8> {
    bytes.iter().flat_map(|&b| (0..8).rev().map(move |k| (b >> k) & 1)).collect()
}

// ---------------------------------------------------------------------------
// DAB+ (ETSI TS 102 563): Fire code of the super-frame header, Reed-Solomon.
// ---------------------------------------------------------------------------

/// The Fire code of a super-frame (clause 5.2): G(x) = x^16 + x^14 + x^13 +
/// x^12 + x^11 + x^5 + x^3 + x^2 + x + 1 over bytes 2..10, registers at zero.
pub fn fire_code(bytes: &[u8]) -> u16 {
    let mut c: u16 = 0;
    for &b in bytes {
        c ^= (b as u16) << 8;
        for _ in 0..8 {
            c = if c & 0x8000 != 0 { (c << 1) ^ 0x782F } else { c << 1 };
        }
    }
    c
}

/// Whether the first 11 bytes of a super-frame carry a valid Fire code.
pub fn fire_ok(sf: &[u8]) -> bool {
    sf.len() >= 11 && fire_code(&sf[2..11]) == u16::from_be_bytes([sf[0], sf[1]]) && sf[..11].iter().any(|&b| b != 0)
}

/// GF(2^8) with P(x) = x^8 + x^4 + x^3 + x^2 + 1, alpha = 2.
struct Gf {
    exp: [u8; 512],
    log: [u8; 256],
}

impl Gf {
    fn new() -> Gf {
        let mut exp = [0u8; 512];
        let mut log = [0u8; 256];
        let mut x: u16 = 1;
        for (i, e) in exp.iter_mut().enumerate().take(255) {
            *e = x as u8;
            log[x as usize] = i as u8;
            x <<= 1;
            if x & 0x100 != 0 {
                x ^= 0x11D;
            }
        }
        for i in 255..512 {
            exp[i] = exp[i - 255];
        }
        Gf { exp, log }
    }

    fn mul(&self, a: u8, b: u8) -> u8 {
        if a == 0 || b == 0 {
            0
        } else {
            self.exp[self.log[a as usize] as usize + self.log[b as usize] as usize]
        }
    }

    fn div(&self, a: u8, b: u8) -> u8 {
        if a == 0 {
            0
        } else {
            self.exp[(self.log[a as usize] as usize + 255 - self.log[b as usize] as usize) % 255]
        }
    }

    fn pow(&self, e: i64) -> u8 {
        self.exp[e.rem_euclid(255) as usize]
    }
}

/// Reed-Solomon RS(120, 110, t = 5) shortened from RS(255, 245): generator
/// with roots alpha^0..alpha^9 (TS 102 563 clause 6.1).
pub struct Rs {
    gf: Gf,
    gen: [u8; 11],
}

impl Default for Rs {
    fn default() -> Self {
        Self::new()
    }
}

/// Parity bytes and correction capability.
const NPAR: usize = 10;
const RS_T: usize = 5;

impl Rs {
    pub fn new() -> Rs {
        let gf = Gf::new();
        // gen(x) = prod (x + alpha^i), coefficients highest power first.
        let mut g = vec![1u8];
        for i in 0..NPAR {
            let r = gf.pow(i as i64);
            let mut ng = vec![0u8; g.len() + 1];
            for (j, &c) in g.iter().enumerate() {
                ng[j] ^= c;
                ng[j + 1] ^= gf.mul(c, r);
            }
            g = ng;
        }
        let mut gen = [0u8; 11];
        gen.copy_from_slice(&g);
        Rs { gf, gen }
    }

    /// The 10 parity bytes of 110 data bytes.
    pub fn parity(&self, data: &[u8]) -> [u8; NPAR] {
        let mut rem = [0u8; NPAR];
        for &d in data {
            let f = d ^ rem[0];
            for j in 0..NPAR - 1 {
                rem[j] = rem[j + 1] ^ self.gf.mul(f, self.gen[j + 1]);
            }
            rem[NPAR - 1] = self.gf.mul(f, self.gen[NPAR]);
        }
        rem
    }

    /// Corrects one codeword in place (120 bytes, first byte = highest
    /// power): Some(bytes corrected) or None when it cannot be corrected.
    pub fn correct(&self, cw: &mut [u8]) -> Option<usize> {
        let n = cw.len();
        let gf = &self.gf;
        let mut synd = [0u8; NPAR];
        let mut any = false;
        for (i, s) in synd.iter_mut().enumerate() {
            let a = gf.pow(i as i64);
            let mut v = 0u8;
            for &c in cw.iter() {
                v = gf.mul(v, a) ^ c;
            }
            *s = v;
            any |= v != 0;
        }
        if !any {
            return Some(0);
        }
        // Berlekamp-Massey: error locator sigma(x), sigma[0] = 1.
        let mut sigma = [0u8; NPAR + 1];
        let mut prev = [0u8; NPAR + 1];
        sigma[0] = 1;
        prev[0] = 1;
        let (mut l, mut m, mut b) = (0usize, 1usize, 1u8);
        for k in 0..NPAR {
            let mut d = synd[k];
            for i in 1..=l {
                d ^= gf.mul(sigma[i], synd[k - i]);
            }
            if d == 0 {
                m += 1;
                continue;
            }
            let coef = gf.div(d, b);
            let old = sigma;
            for i in m..=NPAR {
                sigma[i] ^= gf.mul(coef, prev[i - m]);
            }
            if 2 * l <= k {
                l = k + 1 - l;
                prev = old;
                b = d;
                m = 1;
            } else {
                m += 1;
            }
        }
        if l > RS_T {
            return None;
        }
        // Chien search over the n positions: position j (0 = first byte)
        // has power p = n - 1 - j, locator X = alpha^p.
        let mut locs = Vec::with_capacity(l);
        for j in 0..n {
            let p = (n - 1 - j) as i64;
            let xinv = gf.pow(-p);
            let mut v = 0u8;
            let mut xp = 1u8;
            for &s in sigma.iter().take(l + 1) {
                v ^= gf.mul(s, xp);
                xp = gf.mul(xp, xinv);
            }
            if v == 0 {
                locs.push((j, p));
            }
        }
        if locs.len() != l {
            return None;
        }
        // Forney: omega(x) = S(x) sigma(x) mod x^NPAR, with S(x) = sum S_i x^i
        // (roots from alpha^0: e = X * omega(X^-1) / sigma'(X^-1)).
        let mut omega = [0u8; NPAR];
        for i in 0..NPAR {
            let mut v = 0u8;
            for j in 0..=i.min(l) {
                v ^= gf.mul(sigma[j], synd[i - j]);
            }
            omega[i] = v;
        }
        for &(j, p) in &locs {
            let xinv = gf.pow(-p);
            let x = gf.pow(p);
            let mut num = 0u8;
            let mut xp = 1u8;
            for &o in omega.iter() {
                num ^= gf.mul(o, xp);
                xp = gf.mul(xp, xinv);
            }
            // sigma'(x): odd terms.
            let mut den = 0u8;
            let mut xp = 1u8;
            for i in (1..=l).step_by(2) {
                if i > 1 {
                    xp = gf.mul(xp, gf.mul(xinv, xinv));
                }
                den ^= gf.mul(sigma[i], xp);
            }
            if den == 0 {
                return None;
            }
            let e = gf.mul(x, gf.div(num, den));
            cw[j] ^= e;
        }
        Some(locs.len())
    }
}
