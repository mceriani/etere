//! Test transmitter: an SSTV transmission of a picture as real audio, with
//! the header, a tuning error, a sender's clock error, noise, and the start
//! cut away (tuned in late). Deterministic. Also Etere's own test picture.

use super::modes::{self, Mode, Part};

/// What to send and how.
#[derive(Clone, Debug)]
pub struct TxOptions {
    pub rate: f64,
    /// All tones shifted by this, Hz.
    pub offset_hz: f64,
    /// The sender's clock is fast by this (shorter lines, higher tones), ppm.
    pub clock_ppm: f64,
    /// Noise: signal to noise ratio in 3 kHz, dB (None: no noise).
    pub snr_db: Option<f64>,
    /// The first seconds of the transmission (header included) not sent.
    pub skip_s: f64,
    /// Silence before and after, s.
    pub lead_s: f64,
    pub tail_s: f64,
    pub header: bool,
    pub seed: u64,
}

impl Default for TxOptions {
    fn default() -> Self {
        TxOptions { rate: 48_000.0, offset_hz: 0.0, clock_ppm: 0.0, snr_db: None, skip_s: 0.0, lead_s: 1.0, tail_s: 1.5, header: true, seed: 7 }
    }
}

/// Tone amplitude of the transmission.
pub const AMPLITUDE: f64 = 0.5;

/// Deterministic generator (xorshift64*) with Gaussian samples.
pub struct Noise(u64);

impl Noise {
    pub fn new(seed: u64) -> Noise {
        Noise(seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1)
    }

    fn next(&mut self) -> f64 {
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        ((self.0.wrapping_mul(0x2545_F491_4F6C_DD1D) >> 11) as f64 + 0.5) / (1u64 << 53) as f64
    }

    pub fn gauss(&mut self) -> f64 {
        let (u, v) = (self.next(), self.next());
        (-2.0 * u.ln()).sqrt() * (2.0 * std::f64::consts::PI * v).cos()
    }
}

/// One stretch of the transmission: a fixed tone, or pixel values spread
/// evenly over it.
enum Tone {
    Hz(f64),
    Px(Vec<f64>),
}

fn header_parts(vis: u8) -> Vec<(f64, Tone)> {
    use modes::*;
    let mut v = vec![(LEADER_MS, Tone::Hz(LEADER_HZ)), (BREAK_MS, Tone::Hz(SYNC_HZ)), (LEADER_MS, Tone::Hz(LEADER_HZ)), (VIS_BIT_MS, Tone::Hz(SYNC_HZ))];
    let mut ones = 0;
    for i in 0..7 {
        let one = (vis >> i) & 1 == 1;
        ones += usize::from(one);
        v.push((VIS_BIT_MS, Tone::Hz(if one { VIS_ONE_HZ } else { VIS_ZERO_HZ })));
    }
    v.push((VIS_BIT_MS, Tone::Hz(if ones % 2 == 1 { VIS_ONE_HZ } else { VIS_ZERO_HZ })));
    v.push((VIS_BIT_MS, Tone::Hz(SYNC_HZ)));
    v
}

/// The stretches of unit `k` of `rgb` (width * height * 3).
fn unit_parts(m: &Mode, rgb: &[u8], k: usize) -> Vec<(f64, Tone)> {
    let w = m.width;
    let px = |row: usize, x: usize, c: usize| rgb[(row * w + x) * 3 + c] as f64;
    let ycc = |row: usize, x: usize| modes::to_ycc(px(row, x, 0), px(row, x, 1), px(row, x, 2));
    let lpu = m.lines_per_unit();
    let row0 = k * lpu;
    m.unit
        .iter()
        .map(|&(p, ms)| {
            let line = |f: &dyn Fn(usize) -> f64| Tone::Px((0..w).map(f).collect());
            let tone = match p {
                Part::Sync => Tone::Hz(modes::SYNC_HZ),
                Part::Gap(hz) => Tone::Hz(hz as f64),
                Part::Sep => Tone::Hz(if row0.is_multiple_of(2) { modes::R36_SEP_EVEN_HZ } else { modes::R36_SEP_ODD_HZ }),
                Part::R => line(&|x| px(row0, x, 0)),
                Part::G => line(&|x| px(row0, x, 1)),
                Part::B => line(&|x| px(row0, x, 2)),
                Part::Y => line(&|x| ycc(row0, x).0),
                Part::Y2 => line(&|x| ycc(row0 + 1, x).0),
                Part::Ry if lpu == 2 => line(&|x| (ycc(row0, x).1 + ycc(row0 + 1, x).1) / 2.0),
                Part::By if lpu == 2 => line(&|x| (ycc(row0, x).2 + ycc(row0 + 1, x).2) / 2.0),
                Part::Ry => line(&|x| ycc(row0, x).1),
                Part::By => line(&|x| ycc(row0, x).2),
                Part::Chroma => line(&|x| if row0.is_multiple_of(2) { ycc(row0, x).1 } else { ycc(row0, x).2 }),
            };
            (ms, tone)
        })
        .collect()
}

/// The transmission of `rgb` in mode `m` as audio at `o.rate`.
pub fn transmit(m: &Mode, rgb: &[u8], o: &TxOptions) -> Vec<f32> {
    let fs = o.rate;
    let k = 1.0 + o.clock_ppm * 1e-6;
    // The sender's clock: its ms are shorter by k, its tones higher by k.
    let tx_ms = |ms: f64| ms / k;
    let mut parts: Vec<(f64, Tone)> = Vec::new();
    if o.header {
        parts.extend(header_parts(m.vis));
    }
    parts.extend(m.pre.iter().map(|&(_, ms)| (ms, Tone::Hz(modes::SYNC_HZ))));
    let mut out: Vec<f32> = Vec::with_capacity(((o.lead_s + o.tail_s) * fs + m.picture_ms() * fs / 1000.0 + 2.0 * fs) as usize);
    out.resize((o.lead_s * fs) as usize, 0.0);
    let mut phase = 0.0f64;
    let mut t_ms = 0.0f64; // transmission time (receiver's clock), ms
    let mut done = 0usize; // samples of the transmission so far (skipped included)
    let skip = (o.skip_s * fs) as usize;
    let mut emit = |parts: &[(f64, Tone)], out: &mut Vec<f32>| {
        for (ms, tone) in parts {
            let len = tx_ms(*ms);
            let end = ((t_ms + len) * fs / 1000.0).round() as usize;
            for i in done..end {
                let hz = match tone {
                    Tone::Hz(h) => *h,
                    Tone::Px(v) => {
                        let u = ((i as f64 + 0.5) * 1000.0 / fs - t_ms) / len;
                        let j = ((u * v.len() as f64) as usize).min(v.len() - 1);
                        modes::tone_of(v[j].clamp(0.0, 255.0))
                    }
                };
                phase += 2.0 * std::f64::consts::PI * (hz * k + o.offset_hz) / fs;
                if i >= skip {
                    out.push((AMPLITUDE * phase.cos()) as f32);
                }
            }
            phase %= 2.0 * std::f64::consts::PI;
            t_ms += len;
            done = end.max(done);
        }
    };
    emit(&parts, &mut out);
    for u in 0..m.units() {
        emit(&unit_parts(m, rgb, u), &mut out);
    }
    out.resize(out.len() + (o.tail_s * fs) as usize, 0.0);
    if let Some(snr) = o.snr_db {
        let sigma = (AMPLITUDE * AMPLITUDE / 2.0 * (fs / 2.0) / 3000.0 / 10f64.powf(snr / 10.0)).sqrt();
        let mut n = Noise::new(o.seed);
        for v in &mut out {
            *v += (sigma * n.gauss()) as f32;
        }
    }
    out
}

/// Etere's test picture (RGB): a grey ramp, colour bars, a chequerboard,
/// a dark and a light half with a vertical edge in the middle (rows 44-62 %),
/// a colour wheel and a sine line.
pub fn test_picture(w: usize, h: usize) -> Vec<u8> {
    let mut img = vec![0u8; w * h * 3];
    let bars: [[f64; 3]; 8] = [[220.0, 30.0, 30.0], [30.0, 200.0, 30.0], [30.0, 30.0, 220.0], [30.0, 210.0, 210.0], [210.0, 30.0, 210.0], [230.0, 220.0, 30.0], [240.0, 240.0, 240.0], [15.0, 15.0, 15.0]];
    for y in 0..h {
        let v = (y as f64 + 0.5) / h as f64;
        for x in 0..w {
            let u = (x as f64 + 0.5) / w as f64;
            let c: [f64; 3] = if v < 0.10 {
                let g = 20.0 + 215.0 * u;
                [g, g, g]
            } else if v < 0.25 {
                bars[((u * 8.0) as usize).min(7)]
            } else if v < 0.44 {
                let sq = (w / 16).max(4);
                if ((x / sq) + (y / sq)).is_multiple_of(2) {
                    [235.0, 140.0, 40.0]
                } else {
                    [30.0, 110.0, 120.0]
                }
            } else if v < 0.62 {
                if u < 0.5 {
                    [40.0, 45.0, 60.0]
                } else {
                    [215.0, 220.0, 200.0]
                }
            } else {
                // Colour wheel on a soft background, and a sine line.
                let (dx, dy) = ((u - 0.3) * w as f64 / h as f64, v - 0.81);
                let r = (dx * dx + dy * dy).sqrt();
                let s = (0.81 + 0.12 * (u * 4.0 * std::f64::consts::PI).sin() - v).abs();
                if r < 0.15 {
                    let a = dy.atan2(dx);
                    let f = |o: f64| 128.0 + 110.0 * (a + o).cos();
                    [f(0.0), f(2.1), f(4.2)]
                } else if s < 0.012 && u > 0.5 {
                    [250.0, 250.0, 120.0]
                } else {
                    [60.0 + 80.0 * v, 70.0 + 60.0 * u, 90.0 + 40.0 * (1.0 - u)]
                }
            };
            let i = (y * w + x) * 3;
            for (j, cc) in c.iter().enumerate() {
                img[i + j] = cc.round().clamp(0.0, 255.0) as u8;
            }
        }
    }
    img
}
