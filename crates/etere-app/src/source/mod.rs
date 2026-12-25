//! IQ sources: the HackRF, a real-time simulator and recordings.

pub mod file;
mod hw;
pub mod sim;

use std::ops::Deref;
use std::time::Duration;

use etere_hackrf::IqBlock;

pub use file::FileSource;
pub use hw::HwSource;
pub use sim::SimSource;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SourceKind {
    HackRf,
    Simulator,
    /// Recordings given with `--iq-file` (see `file::catalog`).
    File,
}

impl SourceKind {
    /// Short Italian name for reports.
    pub fn label(self) -> &'static str {
        match self {
            SourceKind::HackRf => "HackRF",
            SourceKind::Simulator => "simulata",
            SourceKind::File => "registrazione",
        }
    }
}

/// Initial hardware settings.
#[derive(Clone, Copy, Debug)]
pub struct SourceParams {
    pub center_hz: u64,
    pub rate: u32,
    pub lna_db: u8,
    pub vga_db: u8,
    pub amp: bool,
    /// Baseband filter, Hz; 0 = automatic.
    pub bb_filter_hz: u32,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum OpenError {
    NotFound,
    /// Found but could not be opened (in use, wrong driver).
    Busy(String),
    Other(String),
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum SourceError {
    Timeout,
    /// The stream ended (unplugged, USB error).
    Lost(String),
    /// The board stopped sending samples (recoverable by a reset).
    Stalled,
}

/// Bytes per block for a sample rate: about 60 blocks/s at low rates (so the
/// spectrum can refresh smoothly), at most 256 KiB (the libhackrf size).
/// Diagnostics: `ETERE_DETERMINISTIC` makes two test runs of the same
/// recording give the same samples: the replay starts exactly at the start
/// of the recording (or `--iq-start`) instead of where the wall clock says,
/// and the audio resampler stays at exactly 48 kHz instead of following the
/// sink's clock. Compare the `ETERE_RECORD_WAV` files of the runs.
pub fn deterministic() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("ETERE_DETERMINISTIC").is_some())
}

pub fn block_bytes(rate: u32) -> usize {
    const UNIT: usize = 16_384;
    let want = rate as usize * 2 / 60;
    ((want / UNIT) * UNIT).clamp(UNIT, 262_144)
}

/// Transfer size while scanning: 64 KiB (verified loss-free at 20 MS/s).
pub const SCAN_BLOCK: usize = 65_536;

pub enum Block<'a> {
    Hw(IqBlock),
    Sim(&'a [i8]),
}

impl Deref for Block<'_> {
    type Target = [i8];

    fn deref(&self) -> &[i8] {
        match self {
            Block::Hw(b) => b,
            Block::Sim(s) => s,
        }
    }
}

pub enum Source {
    Hw(HwSource),
    Sim(SimSource),
    File(FileSource),
}

impl Source {
    /// Opens the source; returns it with a short description for the UI.
    pub fn open(kind: SourceKind, p: &SourceParams) -> Result<(Source, String), OpenError> {
        match kind {
            SourceKind::HackRf => HwSource::open(p).map(|(s, d)| (Source::Hw(s), d)),
            SourceKind::Simulator => Ok((
                Source::Sim({
                    let mut s = SimSource::with_gains(p.rate, p.center_hz, p.lna_db, p.vga_db, p.amp);
                    s.set_baseband_filter(p.bb_filter_hz);
                    s
                }),
                "Simulation".to_string(),
            )),
            SourceKind::File => FileSource::open(p).map(|(s, d)| (Source::File(s), d)).map_err(OpenError::Other),
        }
    }

    pub fn recv(&mut self, timeout: Duration) -> Result<Block<'_>, SourceError> {
        match self {
            Source::Hw(s) => s.recv(timeout).map(Block::Hw),
            Source::Sim(s) => s.recv(timeout).map(Block::Sim),
            Source::File(s) => s.recv(timeout).map(Block::Sim),
        }
    }

    /// Bytes per transfer (= per block) of the running stream.
    /// File playback: position in the recording of the latest block, s.
    pub fn file_position_s(&self) -> Option<f64> {
        match self {
            Source::File(s) => Some(s.position_s()),
            _ => None,
        }
    }

    /// File playback: UTC time of the latest block's first sample (unix s),
    /// from the recording's metadata (FT8 slots); None live.
    pub fn file_position_unix(&self) -> Option<f64> {
        match self {
            Source::File(s) => s.position_unix(),
            _ => None,
        }
    }

    pub fn block_bytes(&self) -> usize {
        match self {
            Source::Hw(s) => s.block_bytes(),
            Source::Sim(s) => s.block_bytes(),
            Source::File(s) => s.block_bytes(),
        }
    }

    pub fn dropped(&self) -> u64 {
        match self {
            Source::Hw(s) => s.dropped(),
            Source::Sim(s) => s.dropped(),
            Source::File(_) => 0,
        }
    }

    /// Recovery after a stall (hardware: firmware reset and reopen with the
    /// same settings; simulator: nothing to do).
    pub fn recover(&mut self) -> Result<(), String> {
        match self {
            Source::Hw(s) => s.recover(),
            Source::Sim(_) | Source::File(_) => Ok(()),
        }
    }

    /// True when only recorded tunings exist (file playback): the scan
    /// then skips the re-observations and dwells at other rates and centres.
    pub fn fixed_tunings(&self) -> bool {
        matches!(self, Source::File(_))
    }

    /// Test hook: make the source report a stall after the given delay.
    pub fn force_stall(&mut self, after: Duration) {
        match self {
            Source::Hw(s) => s.force_stall(after),
            Source::Sim(s) => s.force_stall(after),
            Source::File(s) => s.force_stall(after),
        }
    }

    /// Firmware overrun counter (hardware only, recent firmware).
    pub fn device_overruns(&mut self) -> Option<u64> {
        match self {
            Source::Hw(s) => s.device_overruns(),
            Source::Sim(_) | Source::File(_) => None,
        }
    }

    pub fn set_frequency(&mut self, hz: u64) -> Result<(), String> {
        match self {
            Source::Hw(s) => s.set_frequency(hz),
            Source::Sim(s) => {
                s.set_frequency(hz);
                Ok(())
            }
            Source::File(s) => {
                s.set_frequency(hz);
                Ok(())
            }
        }
    }

    pub fn set_sample_rate(&mut self, rate: u32) -> Result<(), String> {
        match self {
            Source::Hw(s) => s.set_sample_rate(rate),
            Source::Sim(s) => {
                s.set_sample_rate(rate);
                Ok(())
            }
            Source::File(s) => s.set_sample_rate(rate),
        }
    }

    /// Discards the blocks already queued (they predate a retune).
    pub fn drain(&mut self) -> usize {
        match self {
            Source::Hw(s) => s.drain(),
            Source::Sim(_) | Source::File(_) => 0,
        }
    }

    /// Small transfers while scanning (fine-grained discard after retunes).
    pub fn set_small_blocks(&mut self, on: bool) -> Result<(), String> {
        match self {
            Source::Hw(s) => s.set_small_blocks(on),
            Source::Sim(s) => {
                s.set_small_blocks(on);
                Ok(())
            }
            Source::File(s) => {
                s.set_small_blocks(on);
                Ok(())
            }
        }
    }

    pub fn set_baseband_filter(&mut self, hz: u32) -> Result<(), String> {
        match self {
            Source::Hw(s) => s.set_baseband_filter(hz),
            Source::Sim(s) => {
                s.set_baseband_filter(hz);
                Ok(())
            }
            Source::File(s) => {
                s.set_baseband_filter(hz);
                Ok(())
            }
        }
    }

    pub fn set_lna(&mut self, db: u8) -> Result<(), String> {
        match self {
            Source::Hw(s) => s.set_lna(db),
            Source::Sim(s) => {
                s.set_lna(db);
                Ok(())
            }
            Source::File(s) => {
                s.set_lna(db);
                Ok(())
            }
        }
    }

    pub fn set_vga(&mut self, db: u8) -> Result<(), String> {
        match self {
            Source::Hw(s) => s.set_vga(db),
            Source::Sim(s) => {
                s.set_vga(db);
                Ok(())
            }
            Source::File(s) => {
                s.set_vga(db);
                Ok(())
            }
        }
    }

    pub fn set_amp(&mut self, on: bool) -> Result<(), String> {
        match self {
            Source::Hw(s) => s.set_amp(on),
            Source::Sim(s) => {
                s.set_amp(on);
                Ok(())
            }
            Source::File(s) => {
                s.set_amp(on);
                Ok(())
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn block_sizes() {
        assert_eq!(block_bytes(20_000_000), 262_144);
        assert_eq!(block_bytes(2_000_000), 65_536);
        for r in crate::config::SAMPLE_RATES {
            let b = block_bytes(r);
            assert_eq!(b % 512, 0);
            // At least ~25 blocks per second at every rate.
            assert!((r as usize * 2) / b >= 25, "{r}");
        }
    }
}
