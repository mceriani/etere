//! Sequential (Fano) decoder of WSPR's K = 32, rate 1/2 convolutional code,
//! written from the textbook algorithm (Fano 1963; Lin and Costello, "Error
//! Control Coding", chapter on sequential decoding): the path through the
//! code tree is extended while its metric stays above a running threshold;
//! when it cannot, the decoder backs up to try the other branches, and the
//! threshold is lowered by a step when no branch is left. The number of
//! moves is bounded: a candidate that is noise gives up quickly.

use super::{parity, NBITS, NSYM, POLY};

/// Metrics (bits, rate 1/2 already subtracted) of each code bit being 0
/// or 1, in code order (before interleaving).
pub struct Metrics {
    pub m0: [f32; NSYM],
    pub m1: [f32; NSYM],
}

impl Metrics {
    /// From log-likelihood ratios (ln P(1)/P(0)) of the 162 code bits:
    /// metric of bit b = log2(2 P(b | y)) - 1/2.
    pub fn from_llr(llr: &[f32; NSYM]) -> Metrics {
        let mut m = Metrics { m0: [0.0; NSYM], m1: [0.0; NSYM] };
        for (i, &l) in llr.iter().enumerate() {
            let l = l.clamp(-30.0, 30.0);
            // P(1|y) = 1 / (1 + e^-l)
            let p1 = 1.0 / (1.0 + (-l).exp());
            let p0 = 1.0 - p1;
            m.m1[i] = (2.0 * p1).max(1e-9).log2() - 0.5;
            m.m0[i] = (2.0 * p0).max(1e-9).log2() - 0.5;
        }
        m
    }
}

#[derive(Clone, Copy, Default)]
struct Node {
    /// Encoder register after this node's input bit.
    state: u32,
    /// Path metric up to this node.
    gamma: f32,
    /// Branch metrics of the two inputs, best first, and their inputs.
    tm: [f32; 2],
    bit: [u8; 2],
    /// Branch being tried (0 = best, 1 = the other).
    i: u8,
}

/// Outcome of a decode.
#[derive(Clone, Copy, Debug)]
pub struct Decoded {
    /// The 50 message bits.
    pub msg50: u64,
    /// Path metric of the decoded sequence.
    pub metric: f32,
    /// Moves made.
    pub cycles: usize,
}

fn branch(m: &Metrics, depth: usize, state: u32, bit: u32) -> f32 {
    let r = (state << 1) | bit;
    let a = parity(r & POLY[0]);
    let b = parity(r & POLY[1]);
    let k = 2 * depth;
    (if a == 1 { m.m1[k] } else { m.m0[k] }) + (if b == 1 { m.m1[k + 1] } else { m.m0[k + 1] })
}

fn expand(m: &Metrics, nodes: &mut [Node; NBITS + 1], d: usize) {
    let state = if d == 0 { 0 } else { nodes[d].state };
    let n = &mut nodes[d];
    if d >= 50 {
        // Tail: only zeros.
        let t = branch(m, d, state, 0);
        n.tm = [t, f32::NEG_INFINITY];
        n.bit = [0, 1];
    } else {
        let t0 = branch(m, d, state, 0);
        let t1 = branch(m, d, state, 1);
        if t0 >= t1 {
            n.tm = [t0, t1];
            n.bit = [0, 1];
        } else {
            n.tm = [t1, t0];
            n.bit = [1, 0];
        }
    }
    n.i = 0;
}

/// Decodes with threshold step `delta` (bits) and at most `max_cycles`
/// moves; None when the bound is reached.
pub fn decode(m: &Metrics, delta: f32, max_cycles: usize) -> Option<Decoded> {
    let mut nodes = [Node::default(); NBITS + 1];
    let mut d = 0usize;
    let mut t = 0f32;
    nodes[0].gamma = 0.0;
    nodes[0].state = 0;
    expand(m, &mut nodes, 0);
    let mut cycles = 0usize;
    while cycles < max_cycles {
        cycles += 1;
        let cur = nodes[d];
        let ng = cur.gamma + cur.tm[cur.i as usize];
        if ng >= t {
            // Forward. On a first visit, tighten the threshold.
            if cur.gamma < t + delta {
                while ng >= t + delta {
                    t += delta;
                }
            }
            let state = (cur.state << 1) | cur.bit[cur.i as usize] as u32;
            d += 1;
            nodes[d].gamma = ng;
            nodes[d].state = state;
            if d == NBITS {
                let mut msg = 0u64;
                for n in nodes.iter().take(51).skip(1) {
                    msg = (msg << 1) | (n.state & 1) as u64;
                }
                return Some(Decoded { msg50: msg, metric: ng, cycles });
            }
            expand(m, &mut nodes, d);
            continue;
        }
        // Backward.
        loop {
            if d == 0 || nodes[d - 1].gamma < t {
                // Cannot go back: lower the threshold and start again from
                // this node's best branch.
                t -= delta;
                nodes[d].i = 0;
                break;
            }
            d -= 1;
            if d < 50 && nodes[d].i == 0 {
                nodes[d].i = 1;
                break;
            }
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::super::{encode, message_bits};
    use super::*;

    fn llr_of(code: &[u8; NSYM], flips: &[usize], strength: f32) -> [f32; NSYM] {
        let mut l = [0f32; NSYM];
        for i in 0..NSYM {
            let b = code[i] ^ flips.contains(&i) as u8;
            l[i] = if b == 1 { strength } else { -strength };
        }
        l
    }

    #[test]
    fn decodes_clean_and_with_errors() {
        let msg = message_bits("K1ABC", "FN42", 37).unwrap();
        let code = encode(msg);
        let d = decode(&Metrics::from_llr(&llr_of(&code, &[], 4.0)), 2.0, 100_000).expect("clean");
        assert_eq!(d.msg50, msg);
        // 14 scattered hard errors among weak-ish bits.
        let flips: Vec<usize> = (0..14).map(|k| (k * 23 + 5) % NSYM).collect();
        let d = decode(&Metrics::from_llr(&llr_of(&code, &flips, 1.5)), 2.0, 200_000).expect("with errors");
        assert_eq!(d.msg50, msg);
    }

    #[test]
    fn gives_up_on_random_bits() {
        let mut s = 12345u32;
        let mut l = [0f32; NSYM];
        for v in l.iter_mut() {
            s = s.wrapping_mul(1_103_515_245).wrapping_add(12345);
            *v = ((s >> 16) as f32 / 32768.0 - 1.0) * 1.0;
        }
        assert!(decode(&Metrics::from_llr(&l), 2.0, 20_000).is_none());
    }
}
