//! Scan dump: every chunk the application feeds to the [`crate::Scanner`]
//! (centre, spectrum, gains), pass boundaries, dwell identifications and
//! internal-line checks, so a real scan can be replayed offline. Pure
//! encoding and decoding; the application does the file I/O.
//!
//! Format (little endian): magic `ETSCDMP1`, a header record, then records
//! `tag u8` + payload until the end of the bytes.

use crate::autogain::Gains;
use crate::classify::SignalKind;
use crate::scan::{InternalCheck, ScanConfig, Scanner};
use crate::spectrum::Window;

pub const MAGIC: &[u8; 8] = b"ETSCDMP1";

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DumpHeader {
    pub start_hz: f64,
    pub stop_hz: f64,
    pub rate: f64,
    pub fft: u32,
    pub frames: u32,
    pub threshold_db: f32,
    pub bin_hz: f64,
    pub max_emission_hz: Option<f64>,
    pub channel_raster_hz: Option<f64>,
}

impl DumpHeader {
    /// The scanner configuration the application used.
    pub fn config(&self) -> ScanConfig {
        let mut c = ScanConfig::new(self.start_hz, self.stop_hz, self.rate);
        c.threshold_db = self.threshold_db;
        c.frames_averaged = self.frames;
        c.window = Window::BlackmanHarris;
        c.bin_hz = self.bin_hz;
        c.max_emission_hz = self.max_emission_hz;
        c.channel_raster_hz = self.channel_raster_hz;
        c
    }

    pub fn from_config(c: &ScanConfig, fft: u32) -> Self {
        DumpHeader {
            start_hz: c.start_hz,
            stop_hz: c.stop_hz,
            rate: c.sample_rate,
            fft,
            frames: c.frames_averaged,
            threshold_db: c.threshold_db,
            bin_hz: c.bin_hz,
            max_emission_hz: c.max_emission_hz,
            channel_raster_hz: c.channel_raster_hz,
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub enum Record {
    Chunk { centre_hz: f64, gains: Option<Gains>, amp: bool, spectrum: Vec<f32> },
    EndPass,
    /// A dwell's verdict on the entry at `freq_hz`.
    Identification { freq_hz: f64, kind: SignalKind, confidence: f32 },
    /// A re-observation's verdict on the line at `freq_hz`.
    InternalCheck { freq_hz: f64, real: bool },
}

const T_HEADER: u8 = 0;
const T_CHUNK: u8 = 1;
const T_END_PASS: u8 = 2;
const T_IDENT: u8 = 3;
const T_CHECK: u8 = 4;

fn opt(v: Option<f64>) -> f64 {
    v.unwrap_or(f64::NAN)
}

fn unopt(v: f64) -> Option<f64> {
    (!v.is_nan()).then_some(v)
}

pub fn encode_header(h: &DumpHeader, out: &mut Vec<u8>) {
    out.extend_from_slice(MAGIC);
    out.push(T_HEADER);
    for v in [h.start_hz, h.stop_hz, h.rate, h.bin_hz, opt(h.max_emission_hz), opt(h.channel_raster_hz)] {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out.extend_from_slice(&h.fft.to_le_bytes());
    out.extend_from_slice(&h.frames.to_le_bytes());
    out.extend_from_slice(&h.threshold_db.to_le_bytes());
}

fn kind_name(k: SignalKind) -> String {
    format!("{k:?}")
}

fn kind_from(name: &str) -> SignalKind {
    match name {
        "Wfm" => SignalKind::Wfm,
        "Nfm" => SignalKind::Nfm,
        "Am" => SignalKind::Am,
        "Usb" => SignalKind::Usb,
        "Lsb" => SignalKind::Lsb,
        "Tetra" => SignalKind::Tetra,
        "Digital" => SignalKind::Digital,
        "Carrier" => SignalKind::Carrier,
        "NoSignal" => SignalKind::NoSignal,
        _ => SignalKind::Unknown,
    }
}

pub fn encode_record(r: &Record, out: &mut Vec<u8>) {
    match r {
        Record::Chunk { centre_hz, gains, amp, spectrum } => {
            out.push(T_CHUNK);
            out.extend_from_slice(&centre_hz.to_le_bytes());
            let g = gains.map(|g| [g.lna, g.vga]).unwrap_or([255, 255]);
            out.extend_from_slice(&g);
            out.push(*amp as u8);
            out.extend_from_slice(&(spectrum.len() as u32).to_le_bytes());
            for v in spectrum {
                out.extend_from_slice(&v.to_le_bytes());
            }
        }
        Record::EndPass => out.push(T_END_PASS),
        Record::Identification { freq_hz, kind, confidence } => {
            out.push(T_IDENT);
            out.extend_from_slice(&freq_hz.to_le_bytes());
            out.extend_from_slice(&confidence.to_le_bytes());
            let n = kind_name(*kind);
            out.push(n.len() as u8);
            out.extend_from_slice(n.as_bytes());
        }
        Record::InternalCheck { freq_hz, real } => {
            out.push(T_CHECK);
            out.extend_from_slice(&freq_hz.to_le_bytes());
            out.push(*real as u8);
        }
    }
}

struct Rd<'a> {
    b: &'a [u8],
    p: usize,
}

impl Rd<'_> {
    fn take(&mut self, n: usize) -> Result<&[u8], String> {
        if self.p + n > self.b.len() {
            return Err(format!("truncated at byte {}", self.p));
        }
        let s = &self.b[self.p..self.p + n];
        self.p += n;
        Ok(s)
    }
    fn u8(&mut self) -> Result<u8, String> {
        Ok(self.take(1)?[0])
    }
    fn u32(&mut self) -> Result<u32, String> {
        Ok(u32::from_le_bytes(self.take(4)?.try_into().unwrap()))
    }
    fn f32(&mut self) -> Result<f32, String> {
        Ok(f32::from_le_bytes(self.take(4)?.try_into().unwrap()))
    }
    fn f64(&mut self) -> Result<f64, String> {
        Ok(f64::from_le_bytes(self.take(8)?.try_into().unwrap()))
    }
}

/// Decodes a whole dump. A record cut short at the end (scan interrupted
/// while writing) is dropped silently.
pub fn decode(bytes: &[u8]) -> Result<(DumpHeader, Vec<Record>), String> {
    if bytes.len() < 9 || &bytes[..8] != MAGIC {
        return Err("not a scan dump".into());
    }
    let mut r = Rd { b: bytes, p: 8 };
    if r.u8()? != T_HEADER {
        return Err("missing header".into());
    }
    let (start_hz, stop_hz, rate, bin_hz, me, cr) = (r.f64()?, r.f64()?, r.f64()?, r.f64()?, r.f64()?, r.f64()?);
    let (fft, frames, threshold_db) = (r.u32()?, r.u32()?, r.f32()?);
    let h = DumpHeader { start_hz, stop_hz, rate, fft, frames, threshold_db, bin_hz, max_emission_hz: unopt(me), channel_raster_hz: unopt(cr) };
    let mut recs = Vec::new();
    while r.p < bytes.len() {
        let rec = (|| -> Result<Record, String> {
            Ok(match r.u8()? {
                T_CHUNK => {
                    let centre_hz = r.f64()?;
                    let (lna, vga, amp) = (r.u8()?, r.u8()?, r.u8()? != 0);
                    let n = r.u32()? as usize;
                    let raw = r.take(4 * n)?;
                    let spectrum = raw.as_chunks::<4>().0.iter().map(|c| f32::from_le_bytes(*c)).collect();
                    let gains = (lna != 255).then_some(Gains { lna, vga });
                    Record::Chunk { centre_hz, gains, amp, spectrum }
                }
                T_END_PASS => Record::EndPass,
                T_IDENT => {
                    let (freq_hz, confidence) = (r.f64()?, r.f32()?);
                    let n = r.u8()? as usize;
                    let name = String::from_utf8_lossy(r.take(n)?).to_string();
                    Record::Identification { freq_hz, kind: kind_from(&name), confidence }
                }
                T_CHECK => Record::InternalCheck { freq_hz: r.f64()?, real: r.u8()? != 0 },
                t => return Err(format!("unknown record {t}")),
            })
        })();
        match rec {
            Ok(x) => recs.push(x),
            Err(e) if e.starts_with("truncated") => break,
            Err(e) => return Err(e),
        }
    }
    Ok((h, recs))
}

/// Replays a dump through a fresh scanner configured as `cfg`: chunks,
/// pass ends, and the recorded identifications and line checks applied to
/// whatever entry holds their frequency at that moment (as the application
/// would). Returns the scanner after the last record.
pub fn replay(cfg: ScanConfig, records: &[Record]) -> Scanner {
    let mut sc = Scanner::new(cfg);
    for r in records {
        match r {
            Record::Chunk { centre_hz, gains, spectrum, .. } => {
                sc.add_chunk_at(*centre_hz, spectrum, *gains);
            }
            Record::EndPass => sc.end_pass(),
            Record::Identification { freq_hz, kind, confidence } => {
                if let Some(id) = sc.log().entry_at(*freq_hz).map(|e| e.id) {
                    sc.log_mut().set_identification(id, crate::scan::Identification { kind: *kind, confidence: *confidence, measured: true });
                }
            }
            Record::InternalCheck { freq_hz, real } => {
                if let Some(id) = sc.log().entry_at(*freq_hz).map(|e| e.id) {
                    sc.log_mut().set_internal_check(id, if *real { InternalCheck::VerifiedReal } else { InternalCheck::Internal });
                }
            }
        }
    }
    sc
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn round_trip() {
        let h = DumpHeader {
            start_hz: 1e8,
            stop_hz: 1.1e8,
            rate: 2e7,
            fft: 32768,
            frames: 16,
            threshold_db: 10.0,
            bin_hz: 610.0,
            max_emission_hz: Some(25e3),
            channel_raster_hz: None,
        };
        let mut b = Vec::new();
        encode_header(&h, &mut b);
        let recs = vec![
            Record::Chunk { centre_hz: 1.05e8, gains: Some(Gains { lna: 40, vga: 12 }), amp: false, spectrum: vec![-90.0, -80.5] },
            Record::EndPass,
            Record::Identification { freq_hz: 1.051e8, kind: SignalKind::Tetra, confidence: 0.9 },
            Record::InternalCheck { freq_hz: 1.052e8, real: false },
        ];
        for r in &recs {
            encode_record(r, &mut b);
        }
        b.extend_from_slice(&[T_CHUNK, 1, 2]); // cut-off record
        let (h2, r2) = decode(&b).unwrap();
        assert_eq!(h, h2);
        assert_eq!(recs, r2);
    }
}
