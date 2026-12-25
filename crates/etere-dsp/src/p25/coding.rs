//! The codes of P25 phase 1: network identifier (BCH), Reed-Solomon words
//! over GF(64) with their inner Hamming and Golay codes, the rate 1/2
//! trellis of the control messages and packets, the packets' CRC-32. The
//! Golay code, the CRC-16, the trellis' constellation and its interleaver
//! are DMR's ([`crate::dmr::fec`]).
//!
//! Soft values: positive = bit 1, about +-1 for a symbol on its level.

use crate::dmr::fec::{golay24_encode, trellis_interleave, TRELLIS_POINTS};
use std::sync::OnceLock;

// ------------------------------------------------------------------ NID

/// BCH (63,16,23) generator, degree 47.
const NID_GEN: u64 = 0o6331141367235453;
/// More wrong bits than this in the 64 of a network identifier: not read
/// (the code's distance is 23: within 11 the word is the only one).
pub const NID_MAX_ERRORS: u32 = 11;

/// The 64 bits of a network identifier (first bit most significant): NAC
/// 12, DUID 4, 47 check bits, and a bit that depends on the DUID.
pub fn nid_encode(nac: u16, duid: u8) -> u64 {
    let m = (nac as u64 & 0xFFF) << 4 | (duid as u64 & 15);
    let mut r = m << 47;
    for b in (47..63).rev() {
        if r >> b & 1 == 1 {
            r ^= NID_GEN << (b - 47);
        }
    }
    let last = matches!(duid & 15, 1 | 2 | 5 | 6 | 8 | 9 | 10 | 13 | 14);
    (m << 47 | r) << 1 | last as u64
}

/// The identifier within [`NID_MAX_ERRORS`] of the received word: NAC,
/// DUID, wrong bits. `near`: the NAC to try first (no other result, less
/// work).
pub fn nid_decode(w: u64, near: Option<u16>) -> Option<(u16, u8, u32)> {
    let hit = |nac: u16, duid: u8| {
        let e = (nid_encode(nac, duid) ^ w).count_ones();
        (e <= NID_MAX_ERRORS).then_some((nac, duid, e))
    };
    if let Some(r) = near.and_then(|n| (0..16).find_map(|d| hit(n, d))) {
        return Some(r);
    }
    // The information bits as received.
    if let Some(r) = hit((w >> 52) as u16 & 0xFFF, (w >> 48) as u8 & 15) {
        return Some(r);
    }
    // Every word of the code, one information bit changed at a time (the
    // code is linear); the last bit apart (it is not part of it).
    let rows: [u64; 16] = std::array::from_fn(|i| nid_encode((1u32 << i >> 4) as u16, (1u32 << i & 15) as u8) & !1);
    let mut c = 0u64;
    let mut info = 0u32;
    for i in 1..65_536u32 {
        let b = i.trailing_zeros();
        c ^= rows[b as usize];
        info ^= 1 << b;
        if ((c ^ w) & !1).count_ones() <= NID_MAX_ERRORS {
            return hit((info >> 4) as u16, (info & 15) as u8);
        }
    }
    None
}

// ------------------------------------------------------------------ GF(64)

struct Gf {
    exp: [u8; 126],
    log: [u8; 64],
}

/// GF(64), x^6 + x + 1.
static GF: Gf = gf64();

const fn gf64() -> Gf {
    let mut g = Gf { exp: [0; 126], log: [0; 64] };
    let mut v = 1u8;
    let mut i = 0;
    while i < 63 {
        g.exp[i] = v;
        g.exp[i + 63] = v;
        g.log[v as usize] = i as u8;
        v <<= 1;
        if v & 64 != 0 {
            v ^= 0x43;
        }
        i += 1;
    }
    g
}

fn mul(a: u8, b: u8) -> u8 {
    if a == 0 || b == 0 {
        0
    } else {
        GF.exp[GF.log[a as usize] as usize + GF.log[b as usize] as usize]
    }
}

fn div(a: u8, b: u8) -> u8 {
    if a == 0 {
        0
    } else {
        GF.exp[GF.log[a as usize] as usize + 63 - GF.log[b as usize] as usize]
    }
}

/// Value at a^`j` of the polynomial with `w[0]` its highest power.
fn eval_word(w: &[u8], j: usize) -> u8 {
    let x = GF.exp[j % 63];
    w.iter().fold(0, |s, &c| mul(s, x) ^ c)
}

/// Value at a^`j` of the polynomial with `p[0]` its constant term.
fn eval_poly(p: &[u8], j: usize) -> u8 {
    p.iter().enumerate().fold(0, |s, (k, &c)| s ^ mul(c, GF.exp[k * j % 63]))
}

/// Reed-Solomon word of `data` (6-bit symbols) with `check` check symbols:
/// generator with the roots a^1 .. a^`check`.
pub fn rs_encode(data: &[u8], check: usize) -> Vec<u8> {
    let mut g = vec![1u8];
    for &root in &GF.exp[1..=check] {
        g.push(0);
        for i in (1..g.len()).rev() {
            g[i] ^= mul(g[i - 1], root);
        }
    }
    let mut r = data.to_vec();
    r.resize(data.len() + check, 0);
    for i in 0..data.len() {
        let c = r[i];
        for (k, &x) in g.iter().enumerate() {
            r[i + k] ^= mul(c, x);
        }
    }
    r[..data.len()].copy_from_slice(data);
    r
}

/// Corrects up to `check` / 2 symbols of `w` in place (Berlekamp-Massey,
/// Chien, Forney): the symbols corrected, `None` when there are more.
pub fn rs_decode(w: &mut [u8], check: usize) -> Option<usize> {
    let n = w.len();
    let s: Vec<u8> = (1..=check).map(|j| eval_word(w, j)).collect();
    if s.iter().all(|&v| v == 0) {
        return Some(0);
    }
    // Error locator.
    let (mut c, mut b) = (vec![1u8], vec![1u8]);
    let (mut l, mut m, mut bd) = (0usize, 1usize, 1u8);
    for i in 0..check {
        let mut d = s[i];
        for k in 1..=l.min(c.len() - 1) {
            d ^= mul(c[k], s[i - k]);
        }
        if d == 0 {
            m += 1;
            continue;
        }
        let f = div(d, bd);
        let before = c.clone();
        if c.len() < b.len() + m {
            c.resize(b.len() + m, 0);
        }
        for (k, &x) in b.iter().enumerate() {
            c[k + m] ^= mul(f, x);
        }
        if 2 * l <= i {
            l = i + 1 - l;
            b = before;
            bd = d;
            m = 1;
        } else {
            m += 1;
        }
    }
    if l > check / 2 {
        return None;
    }
    // Its roots inside the (shortened) word; error values.
    let pos: Vec<usize> = (0..n).filter(|p| eval_poly(&c, (63 - p) % 63) == 0).collect();
    if pos.len() != l {
        return None;
    }
    let omega: Vec<u8> = (0..check).map(|i| (0..=i.min(c.len() - 1)).fold(0, |a, k| a ^ mul(c[k], s[i - k]))).collect();
    let deriv: Vec<u8> = (1..c.len()).map(|k| if k % 2 == 1 { c[k] } else { 0 }).collect();
    let mut fixed = w.to_vec();
    for &p in &pos {
        let inv = (63 - p) % 63;
        let den = eval_poly(&deriv, inv);
        if den == 0 {
            return None;
        }
        fixed[n - 1 - p] ^= div(eval_poly(&omega, inv), den);
    }
    if (1..=check).any(|j| eval_word(&fixed, j) != 0) {
        return None;
    }
    w.copy_from_slice(&fixed);
    Some(l)
}

// ------------------------------------------------------------------ inner codes

/// Hamming (10,6,3): the six bits, then four check bits.
pub fn hamming_encode(d: u8) -> u16 {
    const ROWS: [u16; 6] = [0b1110, 0b1101, 0b1011, 0b0111, 0b0011, 0b1100];
    (0..6).filter(|i| d >> (5 - i) & 1 == 1).fold((d as u16 & 63) << 4, |c, i| c ^ ROWS[i])
}

/// Golay (18,6,8): the (24,12,8) code with six zero bits left out.
pub fn golay18_encode(d: u8) -> u32 {
    golay24_encode(d as u16 & 63)
}

/// The words of the two short codes with their `n` bits as signs.
fn book(enc: impl Fn(u8) -> u32, n: usize) -> Vec<[f32; 18]> {
    (0..64u8).map(|d| std::array::from_fn(|i| if i < n && enc(d) >> (n - 1 - i) & 1 == 1 { 1.0 } else { -1.0 })).collect()
}

/// The most likely six bits of a soft word of one of the short codes, and
/// the received bits that differ from its word.
fn best64(book: &[[f32; 18]], soft: &[f32]) -> (u8, u32) {
    let mut best = (0u8, f32::MIN);
    for (d, w) in book.iter().enumerate() {
        let r: f32 = w.iter().zip(soft).map(|(a, b)| a * b).sum();
        if r > best.1 {
            best = (d as u8, r);
        }
    }
    (best.0, book[best.0 as usize].iter().zip(soft).filter(|(a, b)| (**a > 0.0) != (**b > 0.0)).count() as u32)
}

/// Six bits from the ten soft values of a Hamming word.
pub fn hamming_decode(soft: &[f32]) -> (u8, u32) {
    static B: OnceLock<Vec<[f32; 18]>> = OnceLock::new();
    best64(B.get_or_init(|| book(|d| hamming_encode(d) as u32, 10)), &soft[..10])
}

/// Six bits from the eighteen soft values of a Golay word.
pub fn golay18_decode(soft: &[f32]) -> (u8, u32) {
    static B: OnceLock<Vec<[f32; 18]>> = OnceLock::new();
    best64(B.get_or_init(|| book(golay18_encode, 18)), &soft[..18])
}

// ------------------------------------------------------------------ trellis

/// Constellation point sent in state `s` (the previous dibit) for a dibit.
const TRELLIS_HALF: [[u8; 4]; 4] = [[0, 15, 12, 3], [4, 11, 8, 7], [13, 2, 1, 14], [9, 6, 5, 10]];
/// Dibits of a coded block on the air.
pub const BLOCK_SYMBOLS: usize = 98;
/// A block whose path differs from more received symbols than this is not
/// one (its CRC decides below that).
const TRELLIS_MAX_ERRORS: u32 = 30;

/// The 98 symbol levels of a block of 12 octets.
pub fn trellis_encode(block: &[u8; 12]) -> [i8; BLOCK_SYMBOLS] {
    let il = trellis_interleave();
    let mut x = [0i8; BLOCK_SYMBOLS];
    let mut s = 0usize;
    for t in 0..49 {
        let d = if t < 48 { (block[t / 4] >> (6 - 2 * (t % 4)) & 3) as usize } else { 0 };
        let p = TRELLIS_POINTS[TRELLIS_HALF[s][d] as usize];
        (x[2 * t], x[2 * t + 1]) = p;
        s = d;
    }
    std::array::from_fn(|i| x[il[i]])
}

/// A block from its 98 received levels (level units): the most likely 12
/// octets and the symbols that differ from the path. The CRC is the
/// caller's.
pub fn trellis_decode(rx: &[f32]) -> Option<([u8; 12], u32)> {
    let il = trellis_interleave();
    let mut x = [0f32; BLOCK_SYMBOLS];
    for (i, &v) in rx.iter().enumerate().take(BLOCK_SYMBOLS) {
        // Beyond the outer levels nothing speaks against them.
        x[il[i]] = v.clamp(-3.0, 3.0);
    }
    const FAR: f32 = 1e9;
    let mut metric = [0.0, FAR, FAR, FAR];
    let mut from = [[0u8; 4]; 49];
    for t in 0..49 {
        let mut next = [f32::MAX; 4];
        for s in 0..4 {
            for d in 0..4 {
                let p = TRELLIS_POINTS[TRELLIS_HALF[s][d] as usize];
                let m = metric[s] + (p.0 as f32 - x[2 * t]).powi(2) + (p.1 as f32 - x[2 * t + 1]).powi(2);
                if m < next[d] {
                    next[d] = m;
                    from[t][d] = s as u8;
                }
            }
        }
        metric = next;
    }
    // The last dibit is 0.
    let mut path = [0u8; 50];
    for t in (0..49).rev() {
        path[t] = from[t][path[t + 1] as usize];
    }
    let mut out = [0u8; 12];
    let mut errors = 0;
    for t in 0..49 {
        let (s, d) = (path[t] as usize, path[t + 1] as usize);
        let p = TRELLIS_POINTS[TRELLIS_HALF[s][d] as usize];
        errors += (crate::nx::nearest_level(x[2 * t]) != p.0) as u32 + (crate::nx::nearest_level(x[2 * t + 1]) != p.1) as u32;
        if t < 48 {
            out[t / 4] |= (d as u8) << (6 - 2 * (t % 4));
        }
    }
    (errors <= TRELLIS_MAX_ERRORS).then_some((out, errors))
}

/// CRC-32 of a packet: generator 0x04C11DB7, register zero, inverted, sent
/// most significant octet first.
pub fn crc32(d: &[u8]) -> u32 {
    !d.iter().fold(0u32, |c, &b| (0..8).fold(c ^ (b as u32) << 24, |c, _| if c >> 31 == 1 { c << 1 ^ 0x04C1_1DB7 } else { c << 1 }))
}
