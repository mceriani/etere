//! The HE-AAC decoder of a station (crate `rusty_aac`) behind a guard: it is
//! given only access units whose CRC is right, and every result is checked
//! (rate, channels, length, finite samples within +-4); anything else drops
//! the frame (silence in its place) and builds a new decoder.

use super::superframe::AudioParams;
use crate::resample::Resampler;

/// The program's audio rate.
pub const OUT_RATE: u32 = 48_000;
/// Fade at the edges of a missing unit (samples at 48 kHz, 2 ms).
const FADE: usize = 96;

/// The AudioSpecificConfig of a DAB+ stream (960-sample frames).
pub fn audio_specific_config(p: AudioParams) -> Vec<u8> {
    let idx = |r: u32| match r {
        48_000 => 3u32,
        32_000 => 5,
        24_000 => 6,
        16_000 => 8,
        _ => 3,
    };
    let mut bits: Vec<(u32, u32)> = vec![(2, 5), (idx(p.core_rate()), 4), (if p.stereo { 2 } else { 1 }, 4), (0b100, 3)];
    if p.sbr {
        bits.extend([(0x2B7, 11), (5, 5), (1, 1), (idx(p.rate()), 4)]);
        if p.ps {
            bits.extend([(0x548, 11), (1, 1)]);
        }
    }
    let mut out = Vec::new();
    let (mut acc, mut n) = (0u64, 0u32);
    for (v, w) in bits {
        acc = (acc << w) | (v as u64 & ((1u64 << w) - 1));
        n += w;
        while n >= 8 {
            out.push((acc >> (n - 8)) as u8);
            n -= 8;
        }
    }
    if n > 0 {
        out.push((acc << (8 - n)) as u8);
    }
    out
}

/// Why a frame was dropped.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Reject {
    Error,
    Shape,
    Samples,
}

/// Checks one decoded frame against what the header says.
pub fn check(p: AudioParams, rate: u32, channels: usize, samples: &[f32]) -> Result<(), Reject> {
    // The decoder gives two channels for every SBR stream, PS or not.
    let ch_ok = channels == p.out_channels() || (p.sbr && channels == 2);
    let len = if p.sbr { 1920 } else { 960 };
    if rate != p.rate() || !ch_ok || samples.len() != channels * len {
        return Err(Reject::Shape);
    }
    if samples.iter().any(|v| !v.is_finite() || v.abs() > 4.0) {
        return Err(Reject::Samples);
    }
    Ok(())
}

/// Decoder of one station: units in, mono 48 kHz out.
pub struct Station {
    params: AudioParams,
    asc: Vec<u8>,
    dec: Option<rusty_aac::AacDecoder>,
    resampler: Option<Resampler>,
    /// Decoder restarts (a frame refused by the guard or an error).
    pub restarts: u64,
    /// The previous output frame is still held (faded out if the next unit
    /// is missing).
    held: Vec<f32>,
    /// The frame before was missing: the next one fades in.
    after_gap: bool,
    mono: Vec<f32>,
    tmp: Vec<f32>,
}

impl Station {
    pub fn new(params: AudioParams) -> Station {
        let asc = audio_specific_config(params);
        let dec = rusty_aac::AacDecoder::with_config_bytes(&asc).ok();
        let resampler = (params.rate() != OUT_RATE).then(|| Resampler::new(params.rate() as f64, OUT_RATE as f64, 15_000.0));
        Station { params, asc, dec, resampler, restarts: 0, held: Vec::new(), after_gap: false, mono: Vec::new(), tmp: Vec::new() }
    }

    pub fn params(&self) -> AudioParams {
        self.params
    }

    fn restart(&mut self) {
        self.restarts += 1;
        self.dec = rusty_aac::AacDecoder::with_config_bytes(&self.asc).ok();
    }

    /// Decodes a unit with a valid CRC into the mono frame at the output
    /// rate (None: refused, the decoder was rebuilt).
    fn decode(&mut self, unit: &[u8]) -> Option<Vec<f32>> {
        let p = self.params;
        let r = self.dec.as_mut()?.decode(unit, None);
        let ok = match &r {
            Ok(a) => check(p, a.sample_rate, a.channels as usize, &a.samples).is_ok(),
            Err(_) => false,
        };
        if !ok {
            self.restart();
            return None;
        }
        let a = r.ok()?;
        self.mono.clear();
        if a.channels == 2 {
            self.mono.extend(a.samples.as_chunks::<2>().0.iter().map(|c| (c[0] + c[1]) * 0.5));
        } else {
            self.mono.extend_from_slice(&a.samples);
        }
        Some(self.at_out_rate())
    }

    fn at_out_rate(&mut self) -> Vec<f32> {
        match self.resampler.as_mut() {
            Some(rs) => {
                self.tmp.clear();
                rs.process(&self.mono, &mut self.tmp);
                self.tmp.clone()
            }
            None => self.mono.clone(),
        }
    }

    /// Samples at 48 kHz of one unit's duration.
    fn unit_len(&self) -> usize {
        (self.params.au_seconds() * OUT_RATE as f64).round() as usize
    }

    /// One access unit (`ok`: its CRC was right); appends the audio it
    /// releases to `out` (one unit late: the frame before a missing unit
    /// fades out). Returns whether the unit gave sound.
    pub fn unit(&mut self, data: &[u8], ok: bool, out: &mut Vec<f32>) -> bool {
        let frame = if ok { self.decode(data) } else { None };
        match frame {
            Some(mut f) => {
                if self.after_gap {
                    let n = FADE.min(f.len());
                    for (i, v) in f[..n].iter_mut().enumerate() {
                        *v *= i as f32 / n as f32;
                    }
                }
                self.after_gap = false;
                out.append(&mut self.held);
                self.held = f;
                true
            }
            None => {
                let n = FADE.min(self.held.len());
                let len = self.held.len();
                for (i, v) in self.held[len - n..].iter_mut().enumerate() {
                    *v *= 1.0 - (i + 1) as f32 / n as f32;
                }
                out.append(&mut self.held);
                self.held = vec![0.0; self.unit_len()];
                self.after_gap = true;
                false
            }
        }
    }

    /// Releases the frame still held.
    pub fn flush(&mut self, out: &mut Vec<f32>) {
        out.append(&mut self.held);
    }
}
