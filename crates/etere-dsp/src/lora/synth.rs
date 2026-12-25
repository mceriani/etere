//! A LoRa transmitter, for the tests.

use super::code::{codeword, crc, header_sum, reduced, WHITE};
use num_complex::Complex32;
use std::f64::consts::PI;

/// What is sent, and how.
#[derive(Clone, Debug)]
pub struct Sent {
    pub sf: usize,
    pub cr: usize,
    pub bw: f64,
    pub sync: u8,
    pub preamble: usize,
    /// Carrier offset, Hz, and the sender's clock error, ppm.
    pub offset_hz: f64,
    pub ppm: f64,
    pub crc: bool,
    pub break_crc: bool,
    pub break_header: bool,
}

impl Default for Sent {
    fn default() -> Sent {
        Sent { sf: 7, cr: 1, bw: 125e3, sync: 0x12, preamble: 8, offset_hz: 0.0, ppm: 0.0, crc: true, break_crc: false, break_header: false }
    }
}

/// The data symbols, header first.
pub fn symbols(p: &[u8], s: &Sent) -> Vec<usize> {
    let n = 1usize << s.sf;
    let low = reduced(s.sf, s.bw);
    let (a, b, c) = ((p.len() >> 4) as u8, (p.len() & 15) as u8, (s.cr << 1) as u8 | s.crc as u8);
    let sum = header_sum(a, b, c);
    let mut nib = vec![a, b ^ if s.break_header { 5 } else { 0 }, c, sum >> 4, sum & 15];
    let mut by: Vec<u8> = p.iter().zip(WHITE).map(|(x, w)| x ^ w).collect();
    if s.crc {
        by.extend((crc(p) ^ if s.break_crc { 0x0140 } else { 0 }).to_le_bytes());
    }
    nib.extend(by.iter().flat_map(|x| [x & 15, x >> 4]));
    let mut out = Vec::new();
    let mut block = |ns: &[u8], rows: usize, cr: usize, low: bool| {
        let word: Vec<u8> = (0..rows).map(|i| codeword(ns.get(i).copied().unwrap_or(0), cr)).collect();
        for i in 0..4 + cr {
            let g = (0..rows).fold(0usize, |g, j| g | (((word[(i + rows * 2 - j - 1) % rows] >> i) & 1) as usize) << (rows - 1 - j));
            // Gray code back to its rank.
            let v = (0..rows).fold(0, |v, k| v ^ g >> k);
            out.push((if low { 4 * v } else { v } + 1) % n);
        }
    };
    let rows = s.sf - 2;
    block(&nib[..nib.len().min(rows)], rows, 4, true);
    let rows = if low { s.sf - 2 } else { s.sf };
    for c in nib[(s.sf - 2).min(nib.len())..].chunks(rows) {
        block(c, rows, s.cr, low);
    }
    out
}

/// The packet at unit amplitude, `fs` samples/s, continuous phase.
pub fn wave(p: &[u8], s: &Sent, fs: f64) -> Vec<Complex32> {
    let n = (1usize << s.sf) as f64;
    let bw = s.bw * (1.0 + s.ppm * 1e-6);
    let t = n / bw;
    let up = |v: usize| (v as f64, 1.0, 1.0);
    let mut seq = vec![up(0); s.preamble];
    seq.extend([up((s.sync >> 4) as usize * 8), up((s.sync & 15) as usize * 8), (0.0, -1.0, 1.0), (0.0, -1.0, 1.0), (0.0, -1.0, 0.25)]);
    seq.extend(symbols(p, s).into_iter().map(up));
    let total: f64 = seq.iter().map(|x| x.2 * t).sum();
    let mut out = Vec::with_capacity((total * fs) as usize);
    let (mut k, mut t0, mut ph) = (0, 0.0, 0.0f64);
    for i in 0..(total * fs) as usize {
        let now = i as f64 / fs;
        while k + 1 < seq.len() && now >= t0 + seq[k].2 * t {
            t0 += seq[k].2 * t;
            k += 1;
        }
        let (v, dir, _) = seq[k];
        let f = dir * ((v / n * bw + bw / t * (now - t0)).rem_euclid(bw) - bw / 2.0) + s.offset_hz;
        ph = (ph + f / fs).fract();
        out.push(Complex32::from_polar(1.0, (2.0 * PI * ph) as f32));
    }
    out
}
