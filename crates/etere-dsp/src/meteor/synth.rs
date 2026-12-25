//! A small LRPT transmitter for the tests: strips of flat 8 x 8 blocks,
//! packets, frames with Reed-Solomon and the pseudo-random sequence, the
//! convolutional code, optional differential coding and interleaving, and
//! QPSK / OQPSK with root-raised-cosine pulses, as interleaved i8 I/Q.

use super::consts::*;
use super::demod::Modulation;
use super::jpeg::{encode_flat, Jpeg};
use super::packet::FrameDecoder;
use super::viterbi::Encoder;

#[derive(Clone, Debug)]
pub struct SynthOptions {
    pub strips: usize,
    pub apids: Vec<u16>,
    pub modulation: Modulation,
    pub interleaved: bool,
    pub differential: bool,
    pub rate: f64,
    /// Carrier offset from the centre (Hz).
    pub offset_hz: f64,
    /// Signal to noise per symbol (dB); None: no noise.
    pub esn0_db: Option<f64>,
    /// Seconds of noise before the signal.
    pub lead_s: f64,
    /// Frames without packets after the picture (the interleaved mode needs
    /// about 170 to empty its slowest branch).
    pub tail_frames: usize,
    pub seed: u64,
    pub q: u8,
}

impl Default for SynthOptions {
    fn default() -> Self {
        SynthOptions {
            strips: 12,
            apids: vec![64, 65, 67],
            modulation: Modulation::Oqpsk,
            interleaved: false,
            differential: false,
            rate: 1e6,
            offset_hz: 120_000.0,
            esn0_db: Some(20.0),
            lead_s: 0.5,
            tail_frames: 2,
            seed: 1,
            q: 80,
        }
    }
}

/// What the transmitter sent.
pub struct Sent {
    pub iq: Vec<i8>,
    /// Reference pictures per APID (rows = strips x 8, width 1568), as a
    /// correct receiver rebuilds them.
    pub pictures: Vec<(u16, Vec<u8>)>,
    /// Stream time each strip's first frame starts (s).
    pub strip_start_s: Vec<f64>,
}

struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }

    fn gauss(&mut self) -> f64 {
        let u1 = ((self.next() >> 11) as f64 + 1.0) / 9007199254740993.0;
        let u2 = (self.next() >> 11) as f64 / 9007199254740992.0;
        (-2.0 * u1.ln()).sqrt() * (2.0 * std::f64::consts::PI * u2).cos()
    }
}

/// Level of block `b` (0..195) of strip `s`, channel index `c`.
fn level(s: usize, b: usize, c: usize) -> u8 {
    ((s * 37 + b * 11 + c * 71 + (b / 14) * 5) % 230 + 10) as u8
}

fn packet(apid: u16, seq: u16, ms: u32, payload: &[u8]) -> Vec<u8> {
    let mut body = Vec::with_capacity(8 + payload.len());
    body.extend_from_slice(&9500u16.to_be_bytes());
    body.extend_from_slice(&ms.to_be_bytes());
    body.extend_from_slice(&0u16.to_be_bytes());
    body.extend_from_slice(payload);
    let len = (body.len() - 1) as u16;
    let mut p = vec![(1 << 3) | (apid >> 8) as u8, apid as u8, (3 << 6) | (seq >> 8) as u8, seq as u8, (len >> 8) as u8, len as u8];
    p.extend_from_slice(&body);
    p
}

fn fill(len: usize) -> Vec<u8> {
    let n = (len - 7) as u16;
    let mut p = vec![0x07, 0xFF, 0xC0, 0x00, (n >> 8) as u8, n as u8];
    p.resize(len, 0);
    p
}

pub fn transmit(o: &SynthOptions) -> Sent {
    let jpeg = Jpeg::new();
    let mut pictures: Vec<(u16, Vec<u8>)> = o.apids.iter().map(|&a| (a, vec![0u8; o.strips * STRIP_ROWS * WIDTH])).collect();
    // Packet zone stream, one strip after the other, padded to a fixed size.
    let mut strips: Vec<Vec<u8>> = Vec::new();
    let mut seq: u16 = 1000;
    let period_ms = 500u32;
    for s in 0..o.strips {
        let mut st = Vec::new();
        for (ci, &apid) in o.apids.iter().enumerate() {
            for p in 0..PACKETS_PER_STRIP {
                let mut lv = [0u8; MCUS_PER_PACKET];
                for (k, l) in lv.iter_mut().enumerate() {
                    *l = level(s, p * MCUS_PER_PACKET + k, ci);
                }
                let data = encode_flat(&lv, o.q);
                let mut piece = [0u8; 896];
                assert!(jpeg.decode(&data, o.q, &mut piece));
                let pic = &mut pictures[ci].1;
                for y in 0..STRIP_ROWS {
                    let at = (s * STRIP_ROWS + y) * WIDTH + p * 112;
                    pic[at..at + 112].copy_from_slice(&piece[y * 112..(y + 1) * 112]);
                }
                let mut payload = vec![(p * MCUS_PER_PACKET) as u8, 0, 0, 0xFF, 0xF0, o.q];
                payload.extend_from_slice(&data);
                st.extend(packet(apid, seq, 36_000_000 + s as u32 * period_ms, &payload));
                seq = (seq + 1) % PACKET_COUNTER_MOD as u16;
            }
        }
        st.extend(packet(APID_TELEMETRY, seq, 36_000_000 + s as u32 * period_ms, &[0u8; 20]));
        seq = (seq + 1) % PACKET_COUNTER_MOD as u16;
        strips.push(st);
    }
    let budget = strips.iter().map(|s| s.len()).max().unwrap_or(0) + 40;
    let mut zone = Vec::new();
    let mut starts = Vec::new();
    for st in &strips {
        starts.push(zone.len());
        zone.extend_from_slice(st);
        zone.extend(fill(budget - st.len()));
    }
    let tail = (VCDU_ZONE - zone.len() % VCDU_ZONE) % VCDU_ZONE;
    if tail > 0 {
        let t = if tail < 7 { tail + VCDU_ZONE } else { tail };
        zone.extend(fill(t));
    }
    // Packet starts, for the pointers.
    let mut offs = Vec::new();
    let mut o2 = 0;
    while o2 < zone.len() {
        offs.push(o2);
        o2 += 7 + ((zone[o2 + 4] as usize) << 8 | zone[o2 + 5] as usize);
    }
    let fd = FrameDecoder::new();
    let mut frames: Vec<[u8; CADU_BYTES]> = Vec::new();
    let nz = zone.len() / VCDU_ZONE;
    for (counter, z) in (0..nz + o.tail_frames).enumerate() {
        let counter = counter as u32;
        let mut v = [0u8; VCDU_BYTES];
        let (vcid, ptr) = if z < nz {
            let p = offs.iter().find(|&&x| x >= z * VCDU_ZONE && x < (z + 1) * VCDU_ZONE).map_or(POINTER_NONE as usize, |&x| x - z * VCDU_ZONE);
            v[VCDU_ZONE_AT..].copy_from_slice(&zone[z * VCDU_ZONE..(z + 1) * VCDU_ZONE]);
            (5u8, p)
        } else {
            (0u8, POINTER_NONE as usize)
        };
        v[0] = 0x40;
        v[1] = vcid;
        v[2..5].copy_from_slice(&counter.to_be_bytes()[1..]);
        v[8] = (ptr >> 8) as u8;
        v[9] = ptr as u8;
        let mut cadu = [0u8; CADU_BYTES];
        cadu[..4].copy_from_slice(&SYNC);
        let body = &mut cadu[4..];
        body[..VCDU_BYTES].copy_from_slice(&v);
        for j in 0..RS_DEPTH {
            let data: Vec<u8> = (0..223).map(|k| body[j + RS_DEPTH * k]).collect();
            let mut check = [0u8; RS_CHECK];
            fd.rs().encode(&data, &mut check);
            for (k, &c) in check.iter().enumerate() {
                body[j + RS_DEPTH * (223 + k)] = c;
            }
        }
        for (i, b) in body.iter_mut().enumerate() {
            *b ^= fd.pn()[i % PN_LEN];
        }
        frames.push(cadu);
    }
    let mut coded = Vec::with_capacity(frames.len() * CADU_CODED_BITS);
    let mut enc = Encoder::new();
    for f in &frames {
        enc.bytes(f, &mut coded);
    }
    if o.differential {
        let (mut p0, mut p1) = (0u8, 0u8);
        for (i, b) in coded.iter_mut().enumerate() {
            if i % 2 == 0 {
                p0 ^= *b;
                *b = p0;
            } else {
                p1 ^= *b;
                *b = p1;
            }
        }
    }
    let mut rng = Rng(o.seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1);
    let rs = if o.interleaved { SYMBOL_RATE_INTERLEAVED } else { SYMBOL_RATE };
    if o.interleaved {
        let n = coded.len() - coded.len() % INT_DATA;
        let mut inter: Vec<u8> = (0..n).map(|_| (rng.next() & 1) as u8).collect();
        for (i, &b) in coded[..n].iter().enumerate() {
            let p = i + (i % INT_BRANCHES) * INT_STEP;
            if p < n {
                inter[p] = b;
            }
        }
        coded.clear();
        for g in inter.chunks(INT_DATA) {
            for k in (0..8).rev() {
                coded.push((INT_MARKER >> k) & 1);
            }
            coded.extend_from_slice(g);
        }
    }
    // Strip start times: the frame holding each strip's first byte.
    let frame_s = CADU_CODED_BITS as f64 / 2.0 / SYMBOL_RATE;
    let strip_start_s = starts.iter().map(|&b| o.lead_s + (b / VCDU_ZONE) as f64 * frame_s).collect();
    // Modulation: RRC table at 1/256 symbol.
    let span = 5.0;
    let res = 256usize;
    let nt = (2.0 * span * res as f64) as usize + 1;
    let h: Vec<f64> = (0..nt)
        .map(|i| {
            let t = (i as f64 - span * res as f64) / res as f64;
            let a = ROLL_OFF;
            if t.abs() < 1e-9 {
                1.0 - a + 4.0 * a / std::f64::consts::PI
            } else if ((4.0 * a * t).abs() - 1.0).abs() < 1e-6 {
                a / 2f64.sqrt() * ((1.0 + 2.0 / std::f64::consts::PI) * (std::f64::consts::PI / (4.0 * a)).sin() + (1.0 - 2.0 / std::f64::consts::PI) * (std::f64::consts::PI / (4.0 * a)).cos())
            } else {
                let pt = std::f64::consts::PI * t;
                ((pt * (1.0 - a)).sin() + 4.0 * a * t * (pt * (1.0 + a)).cos()) / (pt * (1.0 - (4.0 * a * t).powi(2)))
            }
        })
        .collect();
    let hat = |t: f64| -> f64 {
        let x = (t + span) * res as f64;
        if x < 0.0 || x >= (nt - 1) as f64 {
            return 0.0;
        }
        let i = x as usize;
        let f = x - i as f64;
        h[i] * (1.0 - f) + h[i + 1] * f
    };
    let nsym = coded.len() / 2;
    let sig_s = nsym as f64 / rs;
    let total = o.lead_s + sig_s + 0.3;
    let n = (total * o.rate) as usize;
    let mut z = vec![(0f64, 0f64); n];
    let delay = if o.modulation == Modulation::Oqpsk { 0.5 } else { 0.0 };
    let mut power = 0.0;
    for (i, zv) in z.iter_mut().enumerate() {
        let t = i as f64 / o.rate - o.lead_s;
        if t < -span / rs || t > sig_s + span / rs {
            continue;
        }
        let ts = t * rs;
        let k0 = ((ts - span).ceil().max(0.0)) as usize;
        let k1 = ((ts + span).floor() as usize).min(nsym - 1);
        let (mut re, mut im) = (0.0, 0.0);
        for k in k0..=k1 {
            let a = 1.0 - 2.0 * coded[2 * k] as f64;
            re += a * hat(ts - k as f64);
        }
        let k0 = ((ts - delay - span).ceil().max(0.0)) as usize;
        let k1 = ((ts - delay + span).floor().max(0.0) as usize).min(nsym - 1);
        for k in k0..=k1 {
            let b = 1.0 - 2.0 * coded[2 * k + 1] as f64;
            im += b * hat(ts - delay - k as f64);
        }
        let ph = 2.0 * std::f64::consts::PI * ((o.offset_hz * i as f64 / o.rate) % 1.0) + 0.7;
        let (c, s) = (ph.cos(), ph.sin());
        *zv = (re * c - im * s, re * s + im * c);
        power += re * re + im * im;
    }
    let sig_n = (sig_s * o.rate).max(1.0);
    let p = power / sig_n;
    let amp = 30.0 / p.sqrt();
    let sigma = o.esn0_db.map_or(0.0, |e| (p * o.rate / rs / (2.0 * 10f64.powf(e / 10.0))).sqrt() * amp);
    let mut iq = Vec::with_capacity(2 * n);
    for &(re, im) in &z {
        let (nr, ni) = if sigma > 0.0 { (rng.gauss() * sigma, rng.gauss() * sigma) } else { (0.0, 0.0) };
        iq.push((re * amp + nr).round().clamp(-127.0, 127.0) as i8);
        iq.push((im * amp + ni).round().clamp(-127.0, 127.0) as i8);
    }
    Sent { iq, pictures, strip_start_s }
}
