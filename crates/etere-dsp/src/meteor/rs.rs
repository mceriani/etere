//! Reed-Solomon (255, 223) of the frames: field x^8 + x^7 + x^2 + x + 1,
//! roots beta^(112..143) with beta = alpha^11, conventional basis, the
//! first byte of a word the highest power. Corrects up to 16 bytes a word.

use super::consts::{RS_CHECK, RS_FIRST_ROOT, RS_N, RS_POLY, RS_ROOT_STEP};

pub struct Rs {
    exp: [u8; 512],
    log: [u16; 256],
    /// Generator polynomial, highest power first (33 coefficients).
    gen: [u8; RS_CHECK + 1],
}

impl Default for Rs {
    fn default() -> Self {
        Self::new()
    }
}

impl Rs {
    pub fn new() -> Rs {
        let mut exp = [0u8; 512];
        let mut log = [0u16; 256];
        let mut x: u16 = 1;
        for (i, e) in exp.iter_mut().enumerate().take(255) {
            *e = x as u8;
            log[x as usize] = i as u16;
            x <<= 1;
            if x & 0x100 != 0 {
                x ^= RS_POLY;
            }
        }
        for i in 255..512 {
            exp[i] = exp[i - 255];
        }
        let mut rs = Rs { exp, log, gen: [0; RS_CHECK + 1] };
        // g(x) = prod (x - root_k), lowest power first while building.
        let mut g = vec![1u8];
        for k in 0..RS_CHECK {
            let r = rs.root(k);
            let mut ng = vec![0u8; g.len() + 1];
            for (i, &c) in g.iter().enumerate() {
                ng[i + 1] ^= c;
                ng[i] ^= rs.mul(c, r);
            }
            g = ng;
        }
        for (i, &c) in g.iter().enumerate() {
            rs.gen[RS_CHECK - i] = c;
        }
        rs
    }

    #[inline]
    pub fn mul(&self, a: u8, b: u8) -> u8 {
        if a == 0 || b == 0 {
            0
        } else {
            self.exp[self.log[a as usize] as usize + self.log[b as usize] as usize]
        }
    }

    #[inline]
    fn div(&self, a: u8, b: u8) -> u8 {
        if a == 0 {
            0
        } else {
            self.exp[(self.log[a as usize] as usize + 255 - self.log[b as usize] as usize) % 255]
        }
    }

    /// beta^e (any integer exponent).
    #[inline]
    fn beta(&self, e: i64) -> u8 {
        self.exp[((e * RS_ROOT_STEP as i64).rem_euclid(255)) as usize]
    }

    /// The k-th root (k = 0..31).
    pub fn root(&self, k: usize) -> u8 {
        self.beta((RS_FIRST_ROOT + k) as i64)
    }

    /// The 32 check bytes of 223 data bytes (for the test transmitter).
    pub fn encode(&self, data: &[u8], check: &mut [u8]) {
        let mut rem = [0u8; RS_CHECK];
        for &d in data {
            let fb = d ^ rem[0];
            rem.copy_within(1.., 0);
            rem[RS_CHECK - 1] = 0;
            if fb != 0 {
                for i in 0..RS_CHECK {
                    rem[i] ^= self.mul(fb, self.gen[i + 1]);
                }
            }
        }
        check.copy_from_slice(&rem);
    }

    /// Corrects a 255-byte word in place; returns the bytes corrected, or
    /// None when the word cannot be corrected.
    pub fn decode(&self, w: &mut [u8; RS_N]) -> Option<usize> {
        let mut s = [0u8; RS_CHECK];
        let mut any = false;
        for (k, sk) in s.iter_mut().enumerate() {
            let r = self.root(k);
            let mut acc = 0u8;
            for &b in w.iter() {
                acc = self.mul(acc, r) ^ b;
            }
            *sk = acc;
            any |= acc != 0;
        }
        if !any {
            return Some(0);
        }
        // Berlekamp-Massey: error locator (lowest power first).
        let mut lam = [0u8; RS_CHECK + 1];
        let mut b = [0u8; RS_CHECK + 1];
        lam[0] = 1;
        b[0] = 1;
        let (mut l, mut m, mut bb) = (0usize, 1usize, 1u8);
        for n in 0..RS_CHECK {
            let mut d = s[n];
            for i in 1..=l {
                d ^= self.mul(lam[i], s[n - i]);
            }
            if d == 0 {
                m += 1;
                continue;
            }
            let coef = self.div(d, bb);
            let t = lam;
            for i in m..=RS_CHECK {
                lam[i] ^= self.mul(coef, b[i - m]);
            }
            if 2 * l <= n {
                l = n + 1 - l;
                b = t;
                bb = d;
                m = 1;
            } else {
                m += 1;
            }
        }
        if l > RS_CHECK / 2 {
            return None;
        }
        // Omega = S * Lambda mod x^32.
        let mut om = [0u8; RS_CHECK];
        for i in 0..RS_CHECK {
            let mut acc = 0u8;
            for j in 0..=i.min(l) {
                acc ^= self.mul(lam[j], s[i - j]);
            }
            om[i] = acc;
        }
        // Chien search: position of power p is byte 254 - p; X = beta^p.
        let mut found = 0usize;
        for p in 0..RS_N as i64 {
            let xinv = self.beta(-p);
            let mut v = 0u8;
            let mut xp = 1u8;
            for &c in lam.iter().take(l + 1) {
                v ^= self.mul(c, xp);
                xp = self.mul(xp, xinv);
            }
            if v != 0 {
                continue;
            }
            // Forney: e = X^(1 - fcr) Omega(X^-1) / Lambda'(X^-1).
            let mut o = 0u8;
            let mut xp = 1u8;
            for &c in om.iter() {
                o ^= self.mul(c, xp);
                xp = self.mul(xp, xinv);
            }
            let mut dl = 0u8;
            let x2 = self.mul(xinv, xinv);
            let mut xp = 1u8;
            for i in (1..=l).step_by(2) {
                dl ^= self.mul(lam[i], xp);
                xp = self.mul(xp, x2);
            }
            if dl == 0 {
                return None;
            }
            let e = self.mul(self.beta(p * (1 - RS_FIRST_ROOT as i64)), self.div(o, dl));
            w[(RS_N as i64 - 1 - p) as usize] ^= e;
            found += 1;
        }
        if found != l {
            return None;
        }
        Some(found)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn codeword(rs: &Rs, seed: u64) -> [u8; RS_N] {
        let mut x = seed | 1;
        let mut w = [0u8; RS_N];
        for v in w.iter_mut().take(223) {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            *v = x as u8;
        }
        let (d, c) = w.split_at_mut(223);
        rs.encode(d, c);
        w
    }

    #[test]
    fn roots_and_corrections() {
        let rs = Rs::new();
        // alpha^11 is primitive: the 32 roots are distinct.
        let mut roots: Vec<u8> = (0..32).map(|k| rs.root(k)).collect();
        roots.sort();
        roots.dedup();
        assert_eq!(roots.len(), 32);
        let w = codeword(&rs, 99);
        for k in 0..32 {
            let mut acc = 0u8;
            for &b in w.iter() {
                acc = rs.mul(acc, rs.root(k)) ^ b;
            }
            assert_eq!(acc, 0, "root {k}");
        }
        for errors in [0usize, 1, 5, 16] {
            let mut r = w;
            for e in 0..errors {
                r[(e * 37 + 3) % RS_N] ^= (e as u8).wrapping_mul(29) | 1;
            }
            assert_eq!(rs.decode(&mut r), Some(errors));
            assert_eq!(r, w);
        }
        let mut r = w;
        for e in 0..20 {
            r[(e * 11 + 1) % RS_N] ^= 0x5A;
        }
        let res = rs.decode(&mut r);
        assert!(res.is_none() || r != w);
    }
}
