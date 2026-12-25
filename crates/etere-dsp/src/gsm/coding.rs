//! Channel coding of the GSM broadcast and common control channels
//! (TS 45.003 clauses 4.1 and 4.7) and the burst layouts of TS 45.002
//! clause 5.2. Bits are `u8` 0/1; soft values are `f32` log-likelihood
//! ratios, positive for a 0 bit.

// Trellis and filter loops index several arrays with the same state number.
#![allow(clippy::needless_range_loop)]

/// Training sequences of the normal burst, bits 61-86 (TS 45.002 5.2.3).
pub const TSC: [[u8; 26]; 8] = [
    [0, 0, 1, 0, 0, 1, 0, 1, 1, 1, 0, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 1, 0, 1, 1, 1],
    [0, 0, 1, 0, 1, 1, 0, 1, 1, 1, 0, 1, 1, 1, 1, 0, 0, 0, 1, 0, 1, 1, 0, 1, 1, 1],
    [0, 1, 0, 0, 0, 0, 1, 1, 1, 0, 1, 1, 1, 0, 1, 0, 0, 1, 0, 0, 0, 0, 1, 1, 1, 0],
    [0, 1, 0, 0, 0, 1, 1, 1, 1, 0, 1, 1, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1, 1, 1, 1, 0],
    [0, 0, 0, 1, 1, 0, 1, 0, 1, 1, 1, 0, 0, 1, 0, 0, 0, 0, 0, 1, 1, 0, 1, 0, 1, 1],
    [0, 1, 0, 0, 1, 1, 1, 0, 1, 0, 1, 1, 0, 0, 0, 0, 0, 1, 0, 0, 1, 1, 1, 0, 1, 0],
    [1, 0, 1, 0, 0, 1, 1, 1, 1, 1, 0, 1, 1, 0, 0, 0, 1, 0, 1, 0, 0, 1, 1, 1, 1, 1],
    [1, 1, 1, 0, 1, 1, 1, 1, 0, 0, 0, 1, 0, 0, 1, 0, 1, 1, 1, 0, 1, 1, 1, 1, 0, 0],
];

/// Extended training sequence of the synchronisation burst, bits 42-105
/// (TS 45.002 5.2.5).
pub const SB_TRAINING: [u8; 64] = [
    1, 0, 1, 1, 1, 0, 0, 1, 0, 1, 1, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 0, 0, 1, 0, 1, 1, 0, 1, 0, 1, 0, 0, 0, 1, 0, 1, 0, 1, 1, 1, 0, 1,
    1, 0, 0, 0, 0, 1, 1, 0, 1, 1,
];

/// The frame number wraps at this value (2048 x 26 x 51).
pub const FN_MODULUS: u32 = 2_715_648;
pub const FN_MODULUS_U64: u64 = FN_MODULUS as u64;

/// Bits of a burst (without the guard period).
pub const BURST_BITS: usize = 148;
/// First bit of the training sequence of a normal burst.
pub const NB_TRAINING_START: usize = 61;
/// First bit of the training sequence of a synchronisation burst.
pub const SB_TRAINING_START: usize = 42;

/// Burst position of the coded bit `j` (0..114) of a normal burst
/// (TS 45.003 4.1.5: e(B,j) = i(B,j), e(B,59+j) = i(B,57+j); the flags
/// e57 and e58 sit at bits 60 and 87).
#[inline]
pub fn nb_position(j: usize) -> usize {
    if j < 57 {
        3 + j
    } else {
        88 + (j - 57)
    }
}

/// Burst position of the coded bit `k` (0..78) of a synchronisation burst.
#[inline]
pub fn sb_position(k: usize) -> usize {
    if k < 39 {
        3 + k
    } else {
        106 + (k - 39)
    }
}

/// Remainder of `bits` (first bit = highest degree) times D^deg modulo the
/// generator `low` (the generator without its D^deg term).
fn remainder(bits: &[u8], deg: u32, low: u64) -> u64 {
    let mask = (1u64 << deg) - 1;
    let mut reg = 0u64;
    for &b in bits {
        let fb = ((reg >> (deg - 1)) & 1) as u8 ^ (b & 1);
        reg = (reg << 1) & mask;
        if fb != 0 {
            reg ^= low;
        }
    }
    reg
}

/// SCH parity generator D^10+D^8+D^6+D^5+D^4+D^2+1 without D^10.
const SCH_POLY: u64 = (1 << 8) | (1 << 6) | (1 << 5) | (1 << 4) | (1 << 2) | 1;
/// Fire code generator (D^23+1)(D^17+D^3+1) = D^40+D^26+D^23+D^17+D^3+1 without D^40.
const FIRE_POLY: u64 = (1 << 26) | (1 << 23) | (1 << 17) | (1 << 3) | 1;

/// Ten parity bits p(0)..p(9) of the 25 information bits of the SCH.
pub fn sch_parity(d: &[u8; 25]) -> [u8; 10] {
    let r = remainder(d, 10, SCH_POLY) ^ 0x3FF;
    std::array::from_fn(|i| ((r >> (9 - i)) & 1) as u8)
}

/// Forty parity bits p(0)..p(39) of a 184-bit block (Fire code).
pub fn fire_parity(d: &[u8]) -> [u8; 40] {
    let r = remainder(&d[..184.min(d.len())], 40, FIRE_POLY) ^ ((1u64 << 40) - 1);
    std::array::from_fn(|i| ((r >> (39 - i)) & 1) as u8)
}

/// True when `u` (at least 224 bits: data then parity) passes the Fire check.
pub fn fire_ok(u: &[u8]) -> bool {
    u.len() >= 224 && fire_parity(&u[..184])[..] == u[184..224]
}

/// True when `u` (at least 35 bits) passes the SCH parity check.
pub fn sch_parity_ok(u: &[u8]) -> bool {
    if u.len() < 35 {
        return false;
    }
    let d: [u8; 25] = std::array::from_fn(|i| u[i]);
    sch_parity(&d)[..] == u[25..35]
}

/// Rate 1/2 convolutional code G0 = 1+D^3+D^4, G1 = 1+D+D^3+D^4.
pub fn conv_encode(u: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(2 * u.len());
    let at = |k: isize| if k < 0 { 0 } else { u[k as usize] & 1 };
    for k in 0..u.len() as isize {
        out.push(at(k) ^ at(k - 3) ^ at(k - 4));
        out.push(at(k) ^ at(k - 1) ^ at(k - 3) ^ at(k - 4));
    }
    out
}

/// Outputs (c0, c1) of the encoder in state `s` (bit i = u(k-1-i)) for input `b`.
#[inline]
fn conv_out(s: usize, b: usize) -> (usize, usize) {
    let u1 = s & 1;
    let u3 = (s >> 2) & 1;
    let u4 = (s >> 3) & 1;
    (b ^ u3 ^ u4, b ^ u1 ^ u3 ^ u4)
}

/// Soft-input Viterbi decoder of [`conv_encode`], started and ended in the
/// zero state (the last four input bits are the tail). `soft` holds two
/// values per input bit. Writes the decoded bits into `out` (one per input
/// bit) and returns the number of coded bits whose hard decision disagrees
/// with the re-encoded path.
pub fn viterbi(soft: &[f32], out: &mut [u8]) -> usize {
    let n = out.len().min(soft.len() / 2);
    const NEG: f32 = -1e30;
    let mut metric = [NEG; 16];
    metric[0] = 0.0;
    let mut dec: Vec<u16> = vec![0; n];
    for k in 0..n {
        let (l0, l1) = (soft[2 * k], soft[2 * k + 1]);
        let mut next = [NEG; 16];
        let mut d = 0u16;
        for ns in 0..16usize {
            // ns = (s << 1 | b) & 15: b = ns & 1, predecessors differ in bit 3 of s.
            let b = ns & 1;
            let base = ns >> 1;
            let mut best = NEG;
            let mut pick = 0;
            for hi in 0..2usize {
                let s = base | (hi << 3);
                if metric[s] <= NEG {
                    continue;
                }
                let (c0, c1) = conv_out(s, b);
                let m = metric[s] + if c0 == 0 { l0 } else { -l0 } + if c1 == 0 { l1 } else { -l1 };
                if m > best {
                    best = m;
                    pick = hi;
                }
            }
            next[ns] = best;
            d |= (pick as u16) << ns;
        }
        metric = next;
        dec[k] = d;
    }
    // Trace back from the best final state, so that the tail bits are decided
    // by the signal and the check that they are zero means something.
    let mut s = (0..16).fold(0usize, |b, i| if metric[i] > metric[b] { i } else { b });
    for k in (0..n).rev() {
        out[k] = (s & 1) as u8;
        let hi = ((dec[k] >> s) & 1) as usize;
        s = (s >> 1) | (hi << 3);
    }
    let re = conv_encode(&out[..n]);
    re.iter().zip(soft).filter(|(&c, &l)| (c == 0) != (l >= 0.0)).count()
}

/// Interleaving of a 456-bit block over four bursts (TS 45.003 4.1.4):
/// bit k goes to burst k mod 4 at position 2((49k) mod 57) + ((k mod 8) div 4).
#[inline]
pub fn interleave_position(k: usize) -> (usize, usize) {
    (k % 4, 2 * ((49 * k) % 57) + ((k % 8) / 4))
}

/// The four bursts' 114 coded bits of a 456-bit block.
pub fn interleave(c: &[u8]) -> [[u8; 114]; 4] {
    let mut out = [[0u8; 114]; 4];
    for (k, &b) in c.iter().enumerate().take(456) {
        let (bn, j) = interleave_position(k);
        out[bn][j] = b;
    }
    out
}

/// Inverse of [`interleave`] on soft values.
pub fn deinterleave(i: &[[f32; 114]; 4], c: &mut [f32; 456]) {
    for (k, v) in c.iter_mut().enumerate() {
        let (bn, j) = interleave_position(k);
        *v = i[bn][j];
    }
}

/// The 228 bits (data, Fire parity, tail) of a 23-octet block, octets
/// least significant bit first.
pub fn block_bits(octets: &[u8; 23]) -> [u8; 228] {
    let mut u = [0u8; 228];
    for k in 0..184 {
        u[k] = (octets[k / 8] >> (k % 8)) & 1;
    }
    let p = fire_parity(&u[..184]);
    u[184..224].copy_from_slice(&p);
    u
}

/// Octets of the first 184 decoded bits.
pub fn bits_to_octets(u: &[u8]) -> [u8; 23] {
    let mut o = [0u8; 23];
    for k in 0..184.min(u.len()) {
        o[k / 8] |= (u[k] & 1) << (k % 8);
    }
    o
}

/// Complete normal burst (148 bits) from its 114 coded bits; both stealing
/// flags set to 1.
pub fn normal_burst(i: &[u8; 114], tsc: usize) -> [u8; BURST_BITS] {
    let mut b = [0u8; BURST_BITS];
    for (j, &v) in i.iter().enumerate() {
        b[nb_position(j)] = v;
    }
    b[60] = 1;
    b[87] = 1;
    b[NB_TRAINING_START..NB_TRAINING_START + 26].copy_from_slice(&TSC[tsc & 7]);
    b
}

/// Frame number from the reduced frame number of the SCH:
/// FN = 51*26*T1 + 51*((T3-T2) mod 26) + T3, T3 = 10*T3' + 1.
pub fn frame_number(t1: u32, t2: u32, t3p: u32) -> u32 {
    let t3 = 10 * t3p + 1;
    51 * 26 * t1 + 51 * ((t3 + 26 * 3 - t2) % 26) + t3
}

/// The 25 information bits of the SCH (TS 44.018 9.1.30a, octets sent
/// least significant bit first): BSIC, T1, T2, T3'.
pub fn sch_info_bits(bsic: u8, fn_: u32) -> [u8; 25] {
    let t1 = fn_ / (26 * 51);
    let t2 = fn_ % 26;
    let t3 = fn_ % 51;
    let t3p = t3.saturating_sub(1) / 10;
    let o = [
        ((bsic as u32 & 0x3F) << 2) | ((t1 >> 9) & 3),
        (t1 >> 1) & 0xFF,
        ((t1 & 1) << 7) | ((t2 & 0x1F) << 2) | ((t3p >> 1) & 3),
        t3p & 1,
    ];
    std::array::from_fn(|k| ((o[k / 8] >> (k % 8)) & 1) as u8)
}

/// BSIC and frame number from the 25 information bits of the SCH.
pub fn sch_info_parse(d: &[u8]) -> (u8, u32) {
    let mut o = [0u32; 4];
    for (k, &b) in d.iter().enumerate().take(25) {
        o[k / 8] |= ((b & 1) as u32) << (k % 8);
    }
    let bsic = (o[0] >> 2) as u8 & 0x3F;
    let t1 = ((o[0] & 3) << 9) | (o[1] << 1) | (o[2] >> 7);
    let t2 = (o[2] >> 2) & 0x1F;
    let t3p = ((o[2] & 3) << 1) | (o[3] & 1);
    (bsic, frame_number(t1, t2, t3p))
}

/// The 78 coded bits of a synchronisation burst.
pub fn sch_encode(bsic: u8, fn_: u32) -> Vec<u8> {
    let d = sch_info_bits(bsic, fn_);
    let mut u = [0u8; 39];
    u[..25].copy_from_slice(&d);
    u[25..35].copy_from_slice(&sch_parity(&d));
    conv_encode(&u)
}

/// Complete synchronisation burst from its 78 coded bits.
pub fn sync_burst(e: &[u8]) -> [u8; BURST_BITS] {
    let mut b = [0u8; BURST_BITS];
    for (k, &v) in e.iter().enumerate().take(78) {
        b[sb_position(k)] = v;
    }
    b[SB_TRAINING_START..SB_TRAINING_START + 64].copy_from_slice(&SB_TRAINING);
    b
}

#[cfg(test)]
mod tests {
    use super::*;

    fn soft(bits: &[u8]) -> Vec<f32> {
        bits.iter().map(|&b| if b == 0 { 1.0 } else { -1.0 }).collect()
    }

    #[test]
    fn fire_code_hand_vector() {
        // All-zero data: the parity is the inverted remainder of zero = all ones.
        let d = [0u8; 184];
        assert!(fire_parity(&d).iter().all(|&b| b == 1));
        // Data = 1 in the last position: d(183) D^40, remainder D^40 mod g
        // = D^26+D^23+D^17+D^3+1, inverted.
        let mut d = [0u8; 184];
        d[183] = 1;
        let p = fire_parity(&d);
        let r: u64 = (1 << 26) | (1 << 23) | (1 << 17) | (1 << 3) | 1;
        for i in 0..40 {
            assert_eq!(p[i] as u64, ((r >> (39 - i)) & 1) ^ 1, "bit {i}");
        }
    }

    #[test]
    fn fire_rejects_single_bit_damage() {
        let octets: [u8; 23] = std::array::from_fn(|i| (i as u8).wrapping_mul(37).wrapping_add(5));
        let u = block_bits(&octets);
        assert!(fire_ok(&u));
        for k in 0..224 {
            let mut v = u;
            v[k] ^= 1;
            assert!(!fire_ok(&v), "damage at {k} accepted");
        }
    }

    #[test]
    fn sch_parity_hand_vector() {
        let d = [0u8; 25];
        assert_eq!(sch_parity(&d), [1; 10]);
        // d(24) = 1: D^10 mod g = D^8+D^6+D^5+D^4+D^2+1 -> bits (p0 = D^9)
        // 0 1 0 1 1 1 0 1 0 1, inverted.
        let mut d = [0u8; 25];
        d[24] = 1;
        assert_eq!(sch_parity(&d), [1, 0, 1, 0, 0, 0, 1, 0, 1, 0]);
        let mut u = [0u8; 39];
        let d = sch_info_bits(23, 1_000_010);
        u[..25].copy_from_slice(&d);
        u[25..35].copy_from_slice(&sch_parity(&d));
        assert!(sch_parity_ok(&u));
        for k in 0..35 {
            let mut v = u;
            v[k] ^= 1;
            assert!(!sch_parity_ok(&v), "damage at {k} accepted");
        }
    }

    #[test]
    fn sch_info_round_trip_and_frame_number() {
        for &(bsic, f) in &[(0u8, 1u32), (63, 2_715_647 - 10), (23, 1_000_011), (51, 1_234_567 - (1_234_567 % 51) + 41)] {
            // Only frames carrying an SCH (T3 = 1, 11, 21, 31, 41).
            let f = f - (f % 51) + [1, 11, 21, 31, 41][(f as usize) % 5];
            let d = sch_info_bits(bsic, f);
            assert_eq!(sch_info_parse(&d), (bsic, f));
        }
        // Hand example: T1 = 1, T2 = 0, T3' = 0 (T3 = 1):
        // FN = 1326 + 51 * ((1 - 0) mod 26) + 1 = 1378; check: 1378 mod 26 = 0, mod 51 = 1.
        assert_eq!(frame_number(1, 0, 0), 1378);
        assert_eq!(1378 % 26, 0);
        assert_eq!(1378 % 51, 1);
    }

    #[test]
    fn convolutional_code_round_trip() {
        let mut u = [0u8; 228];
        for (k, v) in u.iter_mut().enumerate().take(224) {
            *v = ((k * 7 + k / 3) % 5 == 1) as u8;
        }
        let c = conv_encode(&u);
        assert_eq!(c.len(), 456);
        // Hand check of the first outputs: u0 = 0, u1 = 0? compute c(2k), c(2k+1).
        for k in 4..20 {
            assert_eq!(c[2 * k], u[k] ^ u[k - 3] ^ u[k - 4]);
            assert_eq!(c[2 * k + 1], u[k] ^ u[k - 1] ^ u[k - 3] ^ u[k - 4]);
        }
        let mut s = soft(&c);
        // A few wrong bits are corrected.
        for &k in &[10, 100, 250, 400] {
            s[k] = -s[k] * 0.5;
        }
        let mut out = [0u8; 228];
        let errs = viterbi(&s, &mut out);
        assert_eq!(out, u);
        assert_eq!(errs, 4);
    }

    #[test]
    fn interleaver_round_trip() {
        let c: Vec<u8> = (0..456).map(|k| ((k * 13) % 7 < 3) as u8).collect();
        let b = interleave(&c);
        // Every position used once.
        let mut seen = [[false; 114]; 4];
        for k in 0..456 {
            let (bn, j) = interleave_position(k);
            assert!(!seen[bn][j]);
            seen[bn][j] = true;
        }
        let s: [[f32; 114]; 4] = std::array::from_fn(|bn| std::array::from_fn(|j| if b[bn][j] == 0 { 1.0 } else { -1.0 }));
        let mut back = [0.0f32; 456];
        deinterleave(&s, &mut back);
        for k in 0..456 {
            assert_eq!((back[k] < 0.0) as u8, c[k]);
        }
        // Hand values: k = 1 -> burst 1, position 2*49 mod 114 = 2*(49 mod 57) = 98.
        assert_eq!(interleave_position(1), (1, 98));
        assert_eq!(interleave_position(4), (0, 2 * (196 % 57) + 1));
    }

    #[test]
    fn burst_layouts() {
        let i: [u8; 114] = std::array::from_fn(|j| (j % 3 == 0) as u8);
        let b = normal_burst(&i, 5);
        assert_eq!(&b[..3], &[0, 0, 0]);
        assert_eq!(&b[145..], &[0, 0, 0]);
        assert_eq!(&b[61..87], &TSC[5]);
        assert_eq!((b[60], b[87]), (1, 1));
        assert_eq!(b[3], i[0]);
        assert_eq!(b[59], i[56]);
        assert_eq!(b[88], i[57]);
        assert_eq!(b[144], i[113]);
        let e = sch_encode(23, 1_000_009);
        let s = sync_burst(&e);
        assert_eq!(&s[42..106], &SB_TRAINING);
        assert_eq!(&s[..3], &[0, 0, 0]);
        assert_eq!(&s[145..], &[0, 0, 0]);
        assert_eq!(s[3], e[0]);
        assert_eq!(s[41], e[38]);
        assert_eq!(s[106], e[39]);
        assert_eq!(s[144], e[77]);
        // Decode it back.
        let soft: Vec<f32> = (0..78).map(|k| if s[sb_position(k)] == 0 { 1.0 } else { -1.0 }).collect();
        let mut u = [0u8; 39];
        assert_eq!(viterbi(&soft, &mut u), 0);
        assert!(sch_parity_ok(&u));
        assert_eq!(sch_info_parse(&u[..25]), (23, 1_000_009));
    }

    #[test]
    fn block_octets_round_trip() {
        let o: [u8; 23] = std::array::from_fn(|i| 0x2B ^ (i as u8 * 11));
        let u = block_bits(&o);
        assert_eq!(bits_to_octets(&u), o);
        // Least significant bit first.
        assert_eq!(u[0], o[0] & 1);
        assert_eq!(u[7], o[0] >> 7);
        assert_eq!(&u[224..], &[0, 0, 0, 0]);
    }
}
