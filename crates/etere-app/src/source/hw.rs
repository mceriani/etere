//! HackRF One source.

use std::time::{Duration, Instant};

use etere_hackrf::{Error, HackRf, IqBlock, RxConfig, RxError, RxStream};

use super::{block_bytes, OpenError, SourceError, SourceParams};

/// Time allowed for the board to come back after a firmware reset.
const REOPEN_TIMEOUT: Duration = Duration::from_secs(6);

pub struct HwSource {
    /// `None` only after a failed recovery (every call then fails).
    dev: Option<HackRf>,
    stream: Option<RxStream>,
    /// Drops counted by streams that have already been closed.
    dropped_base: u64,
    /// Firmware overruns counted by boards before a reset.
    overruns_base: u64,
    last_overruns: u64,
    rate: u32,
    /// Manual baseband filter, Hz; 0 = automatic (set by `set_sample_rate`).
    filter: u32,
    small_blocks: bool,
    /// Last values sent, restored after a reset (the board then has
    /// firmware defaults) and used to skip requests that change nothing
    /// (each one costs device overruns while streaming at 20 MS/s).
    freq: u64,
    lna: u8,
    vga: u8,
    amp: bool,
    /// Test hook: report a stall once this instant is reached.
    forced_stall: Option<Instant>,
}

fn open_error(e: Error) -> OpenError {
    match e {
        Error::NotFound => OpenError::NotFound,
        Error::Open(io) => OpenError::Busy(io.to_string()),
        other => OpenError::Other(other.to_string()),
    }
}

fn ctl_error(e: Error) -> String {
    if e.is_disconnected() {
        "HackRF scollegata".into()
    } else {
        format!("HackRF control error: {e}")
    }
}

impl HwSource {
    pub fn open(p: &SourceParams) -> Result<(HwSource, String), OpenError> {
        let dev = HackRf::open_first().map_err(open_error)?;
        let info = dev.info().clone();
        let mut s = HwSource {
            dev: Some(dev),
            stream: None,
            dropped_base: 0,
            overruns_base: 0,
            last_overruns: 0,
            rate: p.rate,
            filter: p.bb_filter_hz,
            small_blocks: false,
            freq: p.center_hz,
            lna: p.lna_db,
            vga: p.vga_db,
            amp: p.amp,
            forced_stall: None,
        };
        s.configure().map_err(OpenError::Other)?;
        s.start().map_err(OpenError::Other)?;
        let desc = format!("{} · firmware {}", info.board_name, info.firmware_version);
        Ok((s, desc))
    }

    fn d(&self) -> Result<&HackRf, String> {
        self.dev.as_ref().ok_or_else(|| "HackRF not available after a failed restart".to_string())
    }

    /// Sends every setting (after opening or a reset).
    fn configure(&mut self) -> Result<(), String> {
        let d = self.d()?;
        let r = (|| -> Result<(), Error> {
            d.set_sample_rate(self.rate)?;
            if self.filter != 0 {
                d.set_baseband_filter(self.filter)?;
            }
            d.set_frequency(crate::freqcorr::hw_hz(self.freq))?;
            d.set_lna_gain(self.lna)?;
            d.set_vga_gain(self.vga)?;
            d.set_amp(self.amp)?;
            d.set_antenna_power(false)?;
            Ok(())
        })();
        r.map_err(ctl_error)
    }

    /// Recovery after a stall: drops the stream, resets the board's
    /// firmware, reopens it, restores every setting and restarts the stream
    /// with the same transfer size. The amplifier is restored as it was a
    /// moment before (on only if the user, or the approved option, had it on).
    pub fn recover(&mut self) -> Result<(), String> {
        self.stop();
        self.overruns_base += self.last_overruns;
        self.last_overruns = 0;
        // A previous attempt may have lost the handle (the board did not come
        // back in time): then look for it again.
        let dev = match self.dev.take() {
            Some(d) => d.reset_and_reopen(REOPEN_TIMEOUT),
            None => HackRf::open_first(),
        };
        self.dev = Some(dev.map_err(|e| format!("HackRF restart failed: {e}"))?);
        self.configure()?;
        self.start()
    }

    /// Test hook: the next `recv` after `after` reports a stall (once).
    pub fn force_stall(&mut self, after: Duration) {
        self.forced_stall = Some(Instant::now() + after);
    }

    /// Restarts the stream with 64 KiB transfers (scan) or the normal size.
    pub fn set_small_blocks(&mut self, on: bool) -> Result<(), String> {
        if on == self.small_blocks {
            return Ok(());
        }
        self.small_blocks = on;
        self.stop();
        self.start()
    }

    fn start(&mut self) -> Result<(), String> {
        let size = if self.small_blocks { super::SCAN_BLOCK } else { block_bytes(self.rate) };
        // While scanning, a deeper queue absorbs the scanner's analysis
        // spikes; stale blocks are discarded with `drain` after each retune.
        let depth = if self.small_blocks { 64 } else { RxConfig::default().queue_depth };
        let cfg = RxConfig { transfer_size: size, queue_depth: depth, ..RxConfig::default() };
        let stream = self.d()?.start_rx_with(cfg).map_err(ctl_error)?;
        self.stream = Some(stream);
        Ok(())
    }

    fn stop(&mut self) {
        if let Some(s) = self.stream.take() {
            self.dropped_base += s.stats().blocks_dropped;
        }
    }

    pub fn recv(&mut self, timeout: Duration) -> Result<IqBlock, SourceError> {
        if self.forced_stall.is_some_and(|t| Instant::now() >= t) {
            self.forced_stall = None;
            return Err(SourceError::Stalled);
        }
        let Some(s) = &self.stream else { return Err(SourceError::Lost("stream not active".into())) };
        match s.recv_timeout(timeout) {
            Ok(b) => Ok(b),
            Err(RxError::Timeout) => Err(SourceError::Timeout),
            Err(RxError::Disconnected) => Err(SourceError::Lost("HackRF scollegata".into())),
            Err(RxError::Stalled) => Err(SourceError::Stalled),
            Err(e) => Err(SourceError::Lost(format!("USB error: {e}"))),
        }
    }

    /// Discards the blocks already queued (taken before a retune).
    pub fn drain(&mut self) -> usize {
        let mut n = 0;
        if let Some(s) = &self.stream {
            while let Ok(Some(_)) = s.try_recv() {
                n += 1;
            }
        }
        n
    }

    pub fn block_bytes(&self) -> usize {
        if self.small_blocks {
            super::SCAN_BLOCK
        } else {
            block_bytes(self.rate)
        }
    }

    pub fn dropped(&self) -> u64 {
        self.dropped_base + self.stream.as_ref().map_or(0, |s| s.stats().blocks_dropped)
    }

    /// Device-side buffer overruns ("shortfalls") reported by the firmware,
    /// summed over resets; `None` if the firmware is too old.
    pub fn device_overruns(&mut self) -> Option<u64> {
        let n = self.dev.as_ref()?.m0_state().ok()?.num_shortfalls as u64;
        self.last_overruns = n;
        Some(self.overruns_base + n)
    }

    /// `hz` is the true frequency; the board is asked for it corrected by
    /// the oscillator error (`crate::freqcorr`).
    pub fn set_frequency(&mut self, hz: u64) -> Result<(), String> {
        self.d()?.set_frequency(crate::freqcorr::hw_hz(hz)).map_err(ctl_error)?;
        self.freq = hz;
        Ok(())
    }

    /// Changing the rate restarts the stream (the transfer size depends on it).
    pub fn set_sample_rate(&mut self, rate: u32) -> Result<(), String> {
        self.stop();
        self.rate = rate;
        self.d()?.set_sample_rate(rate).map_err(ctl_error)?;
        // A manual filter survives the change if still allowed at the new rate.
        self.filter = crate::config::sanitize_filter(self.filter, rate);
        if self.filter != 0 {
            self.d()?.set_baseband_filter(self.filter).map_err(ctl_error)?;
        }
        self.start()
    }

    /// Baseband filter: `0` = automatic (the widest allowed <= 0.75 x rate).
    pub fn set_baseband_filter(&mut self, hz: u32) -> Result<(), String> {
        self.filter = crate::config::sanitize_filter(hz, self.rate);
        let value = if self.filter == 0 {
            etere_hackrf::protocol::baseband_filter_for_sample_rate(self.rate)
        } else {
            self.filter
        };
        self.d()?.set_baseband_filter(value).map_err(ctl_error)
    }

    pub fn set_lna(&mut self, db: u8) -> Result<(), String> {
        if db == self.lna {
            return Ok(());
        }
        self.d()?.set_lna_gain(db).map_err(ctl_error)?;
        self.lna = db;
        Ok(())
    }

    pub fn set_vga(&mut self, db: u8) -> Result<(), String> {
        if db == self.vga {
            return Ok(());
        }
        self.d()?.set_vga_gain(db).map_err(ctl_error)?;
        self.vga = db;
        Ok(())
    }

    pub fn set_amp(&mut self, on: bool) -> Result<(), String> {
        if on == self.amp {
            return Ok(());
        }
        self.d()?.set_amp(on).map_err(ctl_error)?;
        self.amp = on;
        Ok(())
    }
}

impl Drop for HwSource {
    fn drop(&mut self) {
        // Stop the stream first (joins the USB thread), then leave the board
        // in a safe state; `HackRf::drop` switches the transceiver off.
        self.stream = None;
        if let Some(d) = &self.dev {
            let _ = d.set_amp(false);
        }
    }
}
