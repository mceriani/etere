//! Reed-Solomon code of the RS41 frames: RS(255, 231) over GF(2^8), field
//! polynomial x^8 + x^4 + x^3 + x^2 + 1 (0x11D), 24 parity symbols, roots
//! alpha^0 .. alpha^23 (first consecutive root 0, primitive element alpha = 2).
//! The field polynomial and the first root were **confirmed on the
//! recording** of 2026-12-13: with them the syndromes of every frame whose
//! blocks all have a valid CRC are zero.
//!
//! Codewords are stored by degree: `cw[k]` is the coefficient of x^k. A
//! shortened codeword is simply a slice shorter than 255 (the missing high
//! degrees are zero). Written for Etere from the textbook algorithms
//! (Berlekamp-Massey with erasures, Chien search, Forney).

/// Number of parity symbols.
pub const NROOTS: usize = 24;
/// First consecutive root (power of alpha).
pub const FCR: usize = 0;
const POLY: u16 = 0x11D;

struct Gf {
    exp: [u8; 512],
    log: [u8; 256],
}

const fn tables() -> Gf {
    let mut exp = [0u8; 512];
    let mut log = [0u8; 256];
    let mut x: u16 = 1;
    let mut i = 0;
    while i < 255 {
        exp[i] = x as u8;
        log[x as usize] = i as u8;
        x <<= 1;
        if x & 0x100 != 0 {
            x ^= POLY;
        }
        i += 1;
    }
    while i < 512 {
        exp[i] = exp[i - 255];
        i += 1;
    }
    Gf { exp, log }
}

static GF: Gf = tables();

#[inline]
fn mul(a: u8, b: u8) -> u8 {
    if a == 0 || b == 0 {
        0
    } else {
        GF.exp[GF.log[a as usize] as usize + GF.log[b as usize] as usize]
    }
}

#[inline]
fn inv(a: u8) -> u8 {
    GF.exp[255 - GF.log[a as usize] as usize]
}

/// alpha^e for any e >= 0.
#[inline]
fn pow(e: usize) -> u8 {
    GF.exp[e % 255]
}

/// Value of the polynomial `p` (by degree) at alpha^e.
fn eval_at(p: &[u8], e: usize) -> u8 {
    if e.is_multiple_of(255) {
        return p.iter().fold(0, |a, &c| a ^ c);
    }
    let x = pow(e);
    let lx = GF.log[x as usize] as usize;
    let mut s = 0u8;
    for &c in p.iter().rev() {
        // s = s * x + c
        s = if s == 0 { c } else { GF.exp[GF.log[s as usize] as usize + lx] ^ c };
    }
    s
}

/// Generator polynomial prod_{k} (x - alpha^(FCR+k)), by degree.
fn generator() -> [u8; NROOTS + 1] {
    let mut g = [0u8; NROOTS + 1];
    g[0] = 1;
    for k in 0..NROOTS {
        let r = pow(FCR + k);
        for i in (1..=k + 1).rev() {
            g[i] = g[i - 1] ^ mul(g[i], r);
        }
        g[0] = mul(g[0], r);
    }
    g
}

/// Systematic encoding: `cw[NROOTS..]` holds the message (degrees
/// NROOTS..), the parity is written to `cw[..NROOTS]`.
pub fn encode(cw: &mut [u8]) {
    assert!(cw.len() <= 255 && cw.len() > NROOTS);
    let g = generator();
    let mut rem = cw.to_vec();
    rem[..NROOTS].fill(0);
    for i in (NROOTS..rem.len()).rev() {
        let c = rem[i];
        if c != 0 {
            for (j, &gj) in g.iter().enumerate() {
                rem[i - NROOTS + j] ^= mul(c, gj);
            }
        }
    }
    cw[..NROOTS].copy_from_slice(&rem[..NROOTS]);
}

/// True if all syndromes are zero.
pub fn is_codeword(cw: &[u8]) -> bool {
    (0..NROOTS).all(|k| eval_at(cw, FCR + k) == 0)
}

/// Errors-and-erasures decoding in place (`erasures`: degrees known to be
/// unreliable, at most NROOTS). Returns the positions changed (count =
/// `Some(len)`), or None when the word cannot be decoded (it is then left
/// unchanged). A word is decoded only if 2*errors + erasures <= NROOTS.
pub fn decode(cw: &mut [u8], erasures: &[usize], fixed: &mut Vec<usize>) -> Option<usize> {
    fixed.clear();
    let n = cw.len();
    if n > 255 || n <= NROOTS || erasures.len() > NROOTS || erasures.iter().any(|&p| p >= n) {
        return None;
    }
    // Syndromes S_1..S_2t stored as s[0..2t].
    let mut s = [0u8; NROOTS];
    let mut any = false;
    for (k, v) in s.iter_mut().enumerate() {
        *v = eval_at(cw, FCR + k);
        any |= *v != 0;
    }
    if !any {
        return Some(0);
    }
    let ne = erasures.len();
    // Erasure locator Gamma(x) = prod (1 + X_k x).
    let mut lambda = [0u8; NROOTS + 1];
    lambda[0] = 1;
    for &p in erasures {
        let x = pow(p);
        for i in (1..=NROOTS).rev() {
            lambda[i] ^= mul(lambda[i - 1], x);
        }
    }
    let mut b = lambda;
    let mut l = ne;
    // Berlekamp-Massey, steps r = ne+1 ..= 2t (1-based).
    for r in ne + 1..=NROOTS {
        let mut delta = 0u8;
        for j in 0..=NROOTS.min(r - 1) {
            delta ^= mul(lambda[j], s[r - 1 - j]);
        }
        // x * B
        let mut xb = [0u8; NROOTS + 1];
        xb[1..].copy_from_slice(&b[..NROOTS]);
        if delta == 0 {
            b = xb;
            continue;
        }
        let mut t = lambda;
        for i in 0..=NROOTS {
            t[i] ^= mul(delta, xb[i]);
        }
        if 2 * l < r + ne {
            let di = inv(delta);
            for i in 0..=NROOTS {
                b[i] = mul(lambda[i], di);
            }
            l = r + ne - l;
        } else {
            b = xb;
        }
        lambda = t;
    }
    let deg = (0..=NROOTS).rev().find(|&i| lambda[i] != 0).unwrap_or(0);
    if deg == 0 || deg != l || 2 * (deg - ne.min(deg)) + ne > NROOTS {
        return None;
    }
    // Omega(x) = S(x) Lambda(x) mod x^2t.
    let mut omega = [0u8; NROOTS];
    for i in 0..NROOTS {
        let mut v = 0u8;
        for j in 0..=i.min(deg) {
            v ^= mul(lambda[j], s[i - j]);
        }
        omega[i] = v;
    }
    // Chien search over the positions that exist in the (shortened) word.
    let mut errs: [(usize, u8); NROOTS] = [(0, 0); NROOTS];
    let mut found = 0;
    for pos in 0..n {
        let xinv_e = (255 - pos % 255) % 255;
        if eval_at(&lambda[..=deg], xinv_e) != 0 {
            continue;
        }
        if found == deg {
            return None;
        }
        // Forney: e = X^(1-FCR) * Omega(X^-1) / Lambda'(X^-1).
        let num = eval_at(&omega, xinv_e);
        let xinv = pow(xinv_e);
        let mut den = 0u8;
        let mut xp = 1u8; // X^-(i-1) for odd i
        let x2 = mul(xinv, xinv);
        let mut i = 1;
        while i <= deg {
            den ^= mul(lambda[i], xp);
            xp = mul(xp, x2);
            i += 2;
        }
        if den == 0 {
            return None;
        }
        let xpow = pow((pos * (256 - FCR)) % 255); // X^(1-FCR)
        let e = mul(mul(num, inv(den)), xpow);
        errs[found] = (pos, e);
        found += 1;
    }
    if found != deg {
        return None;
    }
    for &(p, e) in &errs[..found] {
        cw[p] ^= e;
    }
    if !is_codeword(cw) {
        for &(p, e) in &errs[..found] {
            cw[p] ^= e;
        }
        return None;
    }
    for &(p, e) in &errs[..found] {
        if e != 0 {
            fixed.push(p);
        }
    }
    Some(fixed.len())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn lcg(s: &mut u64) -> u64 {
        *s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        *s >> 33
    }

    #[test]
    fn corrects_up_to_twelve_errors() {
        let mut seed = 7u64;
        let mut fixed = Vec::new();
        for n in [156usize, 255] {
            for nerr in 0..=12 {
                for _ in 0..20 {
                    let mut cw: Vec<u8> = (0..n).map(|_| lcg(&mut seed) as u8).collect();
                    encode(&mut cw);
                    assert!(is_codeword(&cw));
                    let orig = cw.clone();
                    let mut pos: Vec<usize> = Vec::new();
                    while pos.len() < nerr {
                        let p = lcg(&mut seed) as usize % n;
                        if !pos.contains(&p) {
                            pos.push(p);
                        }
                    }
                    for &p in &pos {
                        cw[p] ^= 1 + (lcg(&mut seed) % 255) as u8;
                    }
                    assert_eq!(decode(&mut cw, &[], &mut fixed), Some(nerr), "n {n} errors {nerr}");
                    assert_eq!(cw, orig);
                }
            }
        }
    }

    #[test]
    fn corrects_errors_and_erasures() {
        let mut seed = 11u64;
        let mut fixed = Vec::new();
        for (ne, nr) in [(24usize, 0usize), (20, 2), (10, 7), (2, 11)] {
            for _ in 0..20 {
                let mut cw: Vec<u8> = (0..156).map(|_| lcg(&mut seed) as u8).collect();
                encode(&mut cw);
                let orig = cw.clone();
                let mut pos: Vec<usize> = Vec::new();
                while pos.len() < ne + nr {
                    let p = lcg(&mut seed) as usize % 156;
                    if !pos.contains(&p) {
                        pos.push(p);
                    }
                }
                for &p in &pos {
                    cw[p] ^= 1 + (lcg(&mut seed) % 255) as u8;
                }
                assert!(decode(&mut cw, &pos[..ne], &mut fixed).is_some(), "erasures {ne} errors {nr}");
                assert_eq!(cw, orig);
            }
        }
    }

    #[test]
    fn too_many_errors_never_returns_a_wrong_word_silently() {
        // Beyond the capacity the decoder either fails or lands on another
        // codeword; it must never return Some with a non-codeword.
        let mut seed = 3u64;
        let mut fixed = Vec::new();
        for _ in 0..300 {
            let mut cw: Vec<u8> = (0..156).map(|_| lcg(&mut seed) as u8).collect();
            encode(&mut cw);
            for _ in 0..13 + (lcg(&mut seed) % 20) as usize {
                let p = lcg(&mut seed) as usize % 156;
                cw[p] ^= 1 + (lcg(&mut seed) % 255) as u8;
            }
            let before = cw.clone();
            match decode(&mut cw, &[], &mut fixed) {
                Some(_) => assert!(is_codeword(&cw)),
                None => assert_eq!(cw, before),
            }
        }
    }
}
