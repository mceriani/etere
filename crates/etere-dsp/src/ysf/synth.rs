//! Synthetic YSF for the tests and `--ysf-test --make-iq`: transmissions as
//! frames (header, communication frames, terminator) built with the
//! encoders of [`super`], and a C4FM modulator (root-raised-cosine shaped
//! frequency, roll-off 0.2, as [`crate::nx::synth`] does for NXDN). Only
//! invented call signs: the "QX" prefix is not allocated to any country.

use super::*;
use crate::fsk4;
use crate::nx::synth::Rng;
use num_complex::Complex32;
use std::f64::consts::PI;

/// The 960 bits of a frame: sync, FICH, payload (720 bits).
pub fn frame_bits(fich: &Fich, payload: &[u8]) -> Vec<u8> {
    let mut b = Vec::with_capacity(FRAME_BITS);
    conv::push_bits(SYNC, SYNC_BITS, &mut b);
    b.extend(fich_encode(fich));
    b.extend_from_slice(&payload[..PAYLOAD_BITS]);
    b
}

/// Places air bits into the payload ranges `parts`.
fn place(payload: &mut [u8], parts: &[(usize, usize)], bits: &[u8]) {
    let mut it = bits.iter();
    for &(st, len) in parts {
        for p in &mut payload[st..st + len] {
            *p = *it.next().unwrap_or(&0);
        }
    }
}

/// Mode of a synthetic transmission (FICH DT).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Mode {
    Vd2,
    Vd1,
    VoiceFr,
    DataFr,
}

impl Mode {
    pub fn dt(self) -> u8 {
        match self {
            Mode::Vd2 => DT_VD2,
            Mode::Vd1 => DT_VD1,
            Mode::VoiceFr => DT_VOICE_FR,
            Mode::DataFr => DT_DATA_FR,
        }
    }

    /// Frame total of the communication cycle: V/D 2 with DT1, V/D 1 with
    /// DT1, Data FR with DT1-DT3; Voice FR: the first two frames.
    pub fn ft(self) -> u8 {
        match self {
            Mode::Vd2 => 6,
            Mode::Vd1 => 3,
            Mode::VoiceFr => 1,
            Mode::DataFr => 2,
        }
    }
}

/// One transmission.
#[derive(Clone, Debug)]
pub struct TxSpec {
    pub mode: Mode,
    pub dest: [u8; 10],
    pub src: [u8; 10],
    pub down: [u8; 10],
    pub up: [u8; 10],
    pub rem: [[u8; 5]; 4],
    /// FICH fields MR, VoIP, Dev, SQL, SC, CM (the rest is set per frame).
    pub base: Fich,
    /// Communication frames sent (Data FR: at most FT + 1).
    pub frames: usize,
    /// Late entry: no header, the communication frames from this one.
    pub late_from: Option<usize>,
}

/// Bits and the V/D type 2 voice frames sent (49 bits each, with their
/// time in seconds from the start of the transmission).
pub struct TxOut {
    pub bits: Vec<u8>,
    pub voice: Vec<(f64, u64)>,
}

/// The bits of a transmission. `voice` gives each V/D type 2 voice frame;
/// other voice and data units are random (`rng`).
pub fn tx_bits(spec: &TxSpec, voice: &mut dyn FnMut() -> u64, rng: &mut Rng) -> TxOut {
    let ft = spec.mode.ft();
    let mut csd1 = Vec::with_capacity(20);
    csd1.extend_from_slice(&spec.dest);
    csd1.extend_from_slice(&spec.src);
    let mut csd2 = Vec::with_capacity(20);
    csd2.extend_from_slice(&spec.down);
    csd2.extend_from_slice(&spec.up);
    let mut csd3 = Vec::with_capacity(20);
    for r in &spec.rem {
        csd3.extend_from_slice(r);
    }
    let rand_bytes = |n: usize, rng: &mut Rng| -> Vec<u8> { (0..n).map(|_| rng.next_u64() as u8).collect() };
    let mut frames: Vec<(Fich, Vec<u8>)> = Vec::new();
    // Header and terminator.
    let ht = |fi: u8| -> (Fich, Vec<u8>) {
        let f = Fich { fi, cs: 2, fn_: 0, ft, dt: spec.mode.dt(), ..spec.base };
        let mut p = vec![0u8; PAYLOAD_BITS];
        let parts = Layout::TwoDch.dch_parts();
        place(&mut p, &parts[0], &dch_encode(&csd1));
        place(&mut p, &parts[1], &dch_encode(&csd2));
        (f, p)
    };
    if spec.late_from.is_none() {
        frames.push(ht(FI_HEADER));
    }
    let mut out_voice = Vec::new();
    let n = match spec.mode {
        Mode::DataFr => spec.frames.min(ft as usize + 1),
        _ => spec.frames,
    };
    for k in spec.late_from.unwrap_or(0)..n {
        let (fn_, ft_k) = match spec.mode {
            Mode::VoiceFr => match k {
                0 => (0, 1),
                1 => (1, 1),
                _ => (0, 0),
            },
            _ => ((k % (ft as usize + 1)) as u8, ft),
        };
        let f = Fich { fi: FI_COMM, cs: 2, fn_, ft: ft_k, dt: spec.mode.dt(), ..spec.base };
        let layout = f.layout().expect("communication frame");
        let mut p = vec![0u8; PAYLOAD_BITS];
        for (u, parts) in layout.dch_parts().iter().enumerate() {
            let bytes = match unit_of(&f, u) {
                Some(Unit::Csd1) => csd1.clone(),
                Some(Unit::Csd2) => csd2.clone(),
                Some(Unit::Csd3) => csd3.clone(),
                Some(Unit::Dest) => spec.dest.to_vec(),
                Some(Unit::Src) => spec.src.to_vec(),
                Some(Unit::Down) => spec.down.to_vec(),
                Some(Unit::Up) => spec.up.to_vec(),
                Some(Unit::Rem12) => [spec.rem[0], spec.rem[1]].concat(),
                Some(Unit::Rem34) => [spec.rem[2], spec.rem[3]].concat(),
                Some(Unit::Data(_)) | None => rand_bytes(if layout == Layout::Vd2 { 10 } else { 20 }, rng),
            };
            place(&mut p, parts, &dch_encode(&bytes));
        }
        for (st, len) in layout.voice_parts() {
            let bits: Vec<u8> = if layout == Layout::Vd2 {
                let v = voice();
                let t = (frames.len() * FRAME_BITS + PAYLOAD_START + st) as f64 / BIT_RATE;
                out_voice.push((t, v));
                vd2_encode(v)
            } else {
                (0..len).map(|_| (rng.next_u64() >> 40 & 1) as u8).collect()
            };
            p[st..st + len].copy_from_slice(&bits);
        }
        frames.push((f, p));
    }
    frames.push(ht(FI_TERM));
    let mut bits = Vec::with_capacity(frames.len() * FRAME_BITS);
    for (f, p) in &frames {
        bits.extend(frame_bits(f, p));
    }
    TxOut { bits, voice: out_voice }
}

/// Symbol levels of air bits (two per symbol).
pub fn levels(bits: &[u8]) -> Vec<i8> {
    bits.chunks(2).map(|d| fsk4::dibit_level(d[0] << 1 | d.get(1).copied().unwrap_or(0))).collect()
}

/// Rate the frequency is shaped at before interpolation to the output rate.
const SHAPE_HZ: f64 = 48_000.0;
/// Amplitude ramp at the start and end of a burst, s.
const RAMP_S: f64 = 0.001;

/// C4FM transmitter: symbol levels to complex baseband at `fs`.
pub struct C4fm {
    fs: f64,
    offset_hz: f64,
    amplitude: f64,
    /// Hz per level unit (outer deviation / 3).
    hz_per_level: f64,
    pulse: Vec<f64>,
    phase: f64,
    /// Shaping samples per symbol.
    shape_sps: usize,
}

impl C4fm {
    pub fn new(fs: f64, outer_hz: f64, offset_hz: f64, amplitude: f64) -> C4fm {
        C4fm::with_symbol_rate(fs, SYMBOL_RATE, outer_hz, offset_hz, amplitude)
    }

    /// The same modulator at another symbol rate (a divisor of 48000: dPMR's
    /// 2400 symbols/s).
    pub fn with_symbol_rate(fs: f64, symbol_rate: f64, outer_hz: f64, offset_hz: f64, amplitude: f64) -> C4fm {
        let sps = SHAPE_HZ / symbol_rate;
        let half = (4.0 * sps).ceil() as i64;
        let p: Vec<f64> = (-half..=half).map(|k| fsk4::rrc(k as f64 / sps, fsk4::ROLLOFF)).collect();
        let norm = sps / p.iter().sum::<f64>();
        C4fm { fs, offset_hz, amplitude, hz_per_level: outer_hz / 3.0, pulse: p.into_iter().map(|v| v * norm).collect(), phase: 0.0, shape_sps: sps.round() as usize }
    }

    /// Appends `seconds` of no signal.
    pub fn silence(&mut self, seconds: f64, out: &mut Vec<Complex32>) {
        let n = (seconds * self.fs).round() as usize;
        out.extend(std::iter::repeat_n(Complex32::new(0.0, 0.0), n));
    }

    /// Appends one burst of symbols.
    pub fn burst(&mut self, levels: &[i8], out: &mut Vec<Complex32>) {
        let sps = self.shape_sps;
        let half = self.pulse.len() / 2;
        let n48 = levels.len() * sps + 2 * half;
        let mut f48 = vec![0f64; n48 + 1];
        for (k, &l) in levels.iter().enumerate() {
            for (j, &p) in self.pulse.iter().enumerate() {
                f48[k * sps + j] += l as f64 * p;
            }
        }
        let n = (n48 as f64 * self.fs / SHAPE_HZ) as usize;
        let ramp = (RAMP_S * self.fs).max(1.0);
        out.reserve(n);
        for i in 0..n {
            let t = i as f64 * SHAPE_HZ / self.fs;
            let j = t.floor() as usize;
            let u = t - j as f64;
            let f = f48[j] + u * (f48[(j + 1).min(n48)] - f48[j]);
            let freq = f * self.hz_per_level + self.offset_hz;
            self.phase += 2.0 * PI * freq / self.fs;
            if self.phase > PI {
                self.phase -= 2.0 * PI;
            } else if self.phase < -PI {
                self.phase += 2.0 * PI;
            }
            let g = (i as f64 / ramp).min((n - i) as f64 / ramp).min(1.0);
            let a = self.amplitude * g;
            out.push(Complex32::new((a * self.phase.cos()) as f32, (a * self.phase.sin()) as f32));
        }
    }
}

/// Carrier amplitude for `ebn0_db` (per bit, 9600 bit/s) with noise
/// `sigma` per component at `fs`.
pub fn amplitude_for(fs: f64, sigma: f64, ebn0_db: f64) -> f64 {
    let ebn0 = 10f64.powf(ebn0_db / 10.0);
    (ebn0 * 2.0 * sigma * sigma * BIT_RATE / fs).sqrt()
}

/// Invented station number `k` (call signs with the unallocated prefix
/// QX): via a repeater for odd `k`, direct for even ones.
pub fn invented(k: u32, mode: Mode) -> TxSpec {
    let l = |v: u32| (b'A' + (v % 26) as u8) as char;
    let src = format!("QX{}{}{}{}", k % 10, l(k / 10), l(k / 260), l(k / 6760 + 7));
    let dest = if k.is_multiple_of(3) { "ALL".to_string() } else { format!("QX{}{}{}{}", (k + 5) % 10, l(k + 3), l(k + 11), l(k + 17)) };
    let rep = k % 2 == 1;
    let (down, up) = if rep { ("QX0RPT", "QX0RPT") } else { ("", "") };
    let rem = |s: &str| -> [u8; 5] {
        let mut a = [b' '; 5];
        for (i, c) in s.bytes().take(5).enumerate() {
            a[i] = c;
        }
        a
    };
    let id = format!("{:05}", k % 100_000);
    TxSpec {
        mode,
        dest: field(&dest),
        src: field(&src),
        down: field(down),
        up: field(up),
        rem: [rem(&id), rem("ETERE"), rem(""), rem("")],
        base: Fich { mr: rep as u8, sql: true, ..Fich::default() },
        frames: 0,
        late_from: None,
    }
}
