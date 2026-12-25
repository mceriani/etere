//! HackRF USB vendor protocol: request numbers, payload encoding and the
//! pure (hardware-free) parameter logic. Mirrors upstream libhackrf
//! (`host/libhackrf/src/hackrf.c`).
//!
//! Only receive-side requests are listed on purpose: TX mode, SPI flash,
//! CPLD and firmware-update requests are intentionally absent.

use crate::Error;

pub const HACKRF_VID: u16 = 0x1D50;
pub const HACKRF_ONE_PID: u16 = 0x6089;

/// Bulk IN endpoint carrying interleaved i8 I/Q samples.
pub const RX_ENDPOINT: u8 = 0x81;

/// Vendor request numbers (subset used by this crate).
pub mod request {
    pub const SET_TRANSCEIVER_MODE: u8 = 1;
    pub const SAMPLE_RATE_SET: u8 = 6;
    pub const BASEBAND_FILTER_BANDWIDTH_SET: u8 = 7;
    pub const BOARD_ID_READ: u8 = 14;
    pub const VERSION_STRING_READ: u8 = 15;
    pub const SET_FREQ: u8 = 16;
    pub const AMP_ENABLE: u8 = 17;
    pub const BOARD_PARTID_SERIALNO_READ: u8 = 18;
    pub const SET_LNA_GAIN: u8 = 19;
    pub const SET_VGA_GAIN: u8 = 20;
    pub const ANTENNA_ENABLE: u8 = 23;
    /// Firmware reboot (no data); needs USB API >= 0x0102.
    pub const RESET: u8 = 30;
    /// Read-only M0 streaming state; needs USB API >= 0x0106.
    pub const GET_M0_STATE: u8 = 41;
}

/// Minimum USB API version for `RESET`.
pub const API_RESET: u16 = 0x0102;

/// Minimum USB API version for `GET_M0_STATE`.
pub const API_M0_STATE: u16 = 0x0106;

/// Firmware streaming state (`hackrf_m0_state` in libhackrf). In RX a
/// "shortfall" is a device-side buffer overrun: the host did not read fast
/// enough and samples were lost before reaching USB.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct M0State {
    pub requested_mode: u16,
    pub request_flag: u16,
    pub active_mode: u32,
    /// Bytes moved by the M0 (sample side).
    pub m0_count: u32,
    /// Bytes moved by the M4 (USB side).
    pub m4_count: u32,
    pub num_shortfalls: u32,
    pub longest_shortfall: u32,
    pub shortfall_limit: u32,
    pub threshold: u32,
    pub next_mode: u32,
    pub error: u32,
}

/// M0 mode numbers as reported in `M0State::active_mode` / `requested_mode`.
pub const M0_MODE_IDLE: u16 = 0;
pub const M0_MODE_RX: u16 = 2;

/// Reply length of `GET_M0_STATE` (not a multiple of 64, see `HackRf::m0_state`).
pub const M0_STATE_LEN: usize = 40;

impl M0State {
    /// The firmware has completed a switch to OFF: the M0 acknowledged IDLE,
    /// which is the last step of the firmware's transceiver shutdown.
    pub(crate) fn off_settled(&self) -> bool {
        self.requested_mode == M0_MODE_IDLE && self.request_flag == 0 && self.active_mode == u32::from(M0_MODE_IDLE)
    }

    /// The firmware has completed its RX startup: the M0 counts samples only
    /// after every radio and clock register has been programmed.
    pub(crate) fn rx_settled(&self) -> bool {
        self.requested_mode == M0_MODE_RX
            && self.request_flag == 0
            && self.active_mode == u32::from(M0_MODE_RX)
            && self.m0_count > 0
    }

    /// Watchdog verdict given the M0 counter seen at the previous check
    /// during the same silence: not in RX, or a counter that did not move,
    /// means the device is not producing samples.
    pub(crate) fn rx_dead(&self, previous_count: Option<u32>) -> bool {
        self.active_mode != u32::from(M0_MODE_RX) || previous_count == Some(self.m0_count)
    }
}

pub fn decode_m0_state(r: &[u8]) -> Option<M0State> {
    if r.len() < M0_STATE_LEN {
        return None;
    }
    let u16_at = |i: usize| u16::from_le_bytes([r[i], r[i + 1]]);
    let u32_at = |i: usize| u32::from_le_bytes([r[i], r[i + 1], r[i + 2], r[i + 3]]);
    Some(M0State {
        requested_mode: u16_at(0),
        request_flag: u16_at(2),
        active_mode: u32_at(4),
        m0_count: u32_at(8),
        m4_count: u32_at(12),
        num_shortfalls: u32_at(16),
        longest_shortfall: u32_at(20),
        shortfall_limit: u32_at(24),
        threshold: u32_at(28),
        next_mode: u32_at(32),
        error: u32_at(36),
    })
}

/// Transceiver modes. TX (2) is deliberately not representable.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u16)]
pub enum TransceiverMode {
    Off = 0,
    Receive = 1,
}

pub const FREQ_MIN_HZ: u64 = 0;
pub const FREQ_MAX_HZ: u64 = 7_250_000_000;
pub const SAMPLE_RATE_MIN_HZ: u32 = 2_000_000;
pub const SAMPLE_RATE_MAX_HZ: u32 = 20_000_000;
pub const LNA_GAIN_MAX_DB: u8 = 40;
pub const VGA_GAIN_MAX_DB: u8 = 62;

/// MAX2837 baseband filter bandwidths supported by the firmware, ascending.
pub const BASEBAND_FILTER_BANDWIDTHS: [u32; 16] = [
    1_750_000, 2_500_000, 3_500_000, 5_000_000, 5_500_000, 6_000_000, 7_000_000, 8_000_000,
    9_000_000, 10_000_000, 12_000_000, 14_000_000, 15_000_000, 20_000_000, 24_000_000,
    28_000_000,
];

/// Human-readable board name for a `BOARD_ID_READ` value (libhackrf naming).
pub fn board_name(board_id: u8) -> &'static str {
    match board_id {
        0 => "Jellybean",
        1 => "Jawbreaker",
        2 | 4 => "HackRF One",
        3 => "rad1o",
        5 => "HackRF Pro",
        0xFE => "unrecognized",
        0xFF => "undetected",
        _ => "unknown",
    }
}

/// SET_FREQ payload: MHz part u32 LE, then remaining Hz u32 LE.
pub fn encode_set_freq(hz: u64) -> Result<[u8; 8], Error> {
    if !(FREQ_MIN_HZ..=FREQ_MAX_HZ).contains(&hz) {
        return Err(Error::InvalidParam("frequency out of range 0 - 7.25 GHz"));
    }
    let mhz = (hz / 1_000_000) as u32;
    let rem = (hz % 1_000_000) as u32;
    let mut out = [0u8; 8];
    out[..4].copy_from_slice(&mhz.to_le_bytes());
    out[4..].copy_from_slice(&rem.to_le_bytes());
    Ok(out)
}

/// SAMPLE_RATE_SET payload: freq_hz u32 LE, divider u32 LE.
/// Integer rates always use divider 1 (what libhackrf's fraction search
/// yields for integer inputs).
pub fn encode_sample_rate(hz: u32) -> Result<[u8; 8], Error> {
    validate_sample_rate(hz)?;
    let mut out = [0u8; 8];
    out[..4].copy_from_slice(&hz.to_le_bytes());
    out[4..].copy_from_slice(&1u32.to_le_bytes());
    Ok(out)
}

pub fn validate_sample_rate(hz: u32) -> Result<(), Error> {
    if !(SAMPLE_RATE_MIN_HZ..=SAMPLE_RATE_MAX_HZ).contains(&hz) {
        return Err(Error::InvalidParam("sample rate out of range 2 - 20 MS/s"));
    }
    Ok(())
}

/// Largest supported filter bandwidth `<= hz`; falls back to the smallest
/// (1.75 MHz) when `hz` is below it. Same as libhackrf
/// `hackrf_compute_baseband_filter_bw`, except that values above 28 MHz
/// clamp to 28 MHz (upstream returns 0 there).
pub fn baseband_filter_for(hz: u32) -> u32 {
    let mut chosen = BASEBAND_FILTER_BANDWIDTHS[0];
    for &bw in &BASEBAND_FILTER_BANDWIDTHS {
        if bw <= hz {
            chosen = bw;
        } else {
            break;
        }
    }
    chosen
}

/// Filter chosen automatically by `set_sample_rate`: largest supported value
/// `<= 0.75 * sample_rate` (libhackrf computes `(uint32_t)(0.75 * rate)`).
pub fn baseband_filter_for_sample_rate(sample_rate_hz: u32) -> u32 {
    baseband_filter_for((sample_rate_hz as u64 * 3 / 4) as u32)
}

/// BASEBAND_FILTER_BANDWIDTH_SET encoding: (wValue, wIndex).
pub fn encode_baseband_filter(bw_hz: u32) -> (u16, u16) {
    ((bw_hz & 0xFFFF) as u16, (bw_hz >> 16) as u16)
}

/// LNA gain: 0..=40 dB, rounded down to an 8 dB step (libhackrf `value &= ~7`).
pub fn lna_gain_index(db: u8) -> Result<u16, Error> {
    if db > LNA_GAIN_MAX_DB {
        return Err(Error::InvalidParam("LNA gain must be 0 - 40 dB"));
    }
    Ok((db & !0x07) as u16)
}

/// VGA gain: 0..=62 dB, rounded down to a 2 dB step (libhackrf `value &= ~1`).
pub fn vga_gain_index(db: u8) -> Result<u16, Error> {
    if db > VGA_GAIN_MAX_DB {
        return Err(Error::InvalidParam("VGA gain must be 0 - 62 dB"));
    }
    Ok((db & !0x01) as u16)
}

/// Decodes the 24-byte BOARD_PARTID_SERIALNO_READ reply and formats the
/// serial like `hackrf_info` (four u32 as `%08x`).
pub fn decode_serial(reply: &[u8]) -> Option<String> {
    if reply.len() < 24 {
        return None;
    }
    let word = |i: usize| u32::from_le_bytes([reply[i], reply[i + 1], reply[i + 2], reply[i + 3]]);
    Some(format!(
        "{:08x}{:08x}{:08x}{:08x}",
        word(8),
        word(12),
        word(16),
        word(20)
    ))
}

/// Decodes the version string reply (ASCII, possibly NUL-terminated).
pub fn decode_version(reply: &[u8]) -> String {
    let end = reply.iter().position(|&b| b == 0).unwrap_or(reply.len());
    String::from_utf8_lossy(&reply[..end]).trim().to_string()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn set_freq_payload() {
        let p = encode_set_freq(100_000_000).unwrap();
        assert_eq!(p, [100, 0, 0, 0, 0, 0, 0, 0]);
        let p = encode_set_freq(433_920_123).unwrap();
        assert_eq!(&p[..4], &433u32.to_le_bytes());
        assert_eq!(&p[4..], &920_123u32.to_le_bytes());
        let p = encode_set_freq(5_999_999_999).unwrap();
        assert_eq!(&p[..4], &5_999u32.to_le_bytes());
        assert_eq!(&p[4..], &999_999u32.to_le_bytes());
        assert_eq!(encode_set_freq(0).unwrap(), [0; 8]);
        let p = encode_set_freq(FREQ_MAX_HZ).unwrap();
        assert_eq!(&p[..4], &7_250u32.to_le_bytes());
        assert!(encode_set_freq(FREQ_MAX_HZ + 1).is_err());
    }

    #[test]
    fn sample_rate_payload() {
        let p = encode_sample_rate(10_000_000).unwrap();
        assert_eq!(&p[..4], &10_000_000u32.to_le_bytes());
        assert_eq!(&p[4..], &1u32.to_le_bytes());
        assert_eq!(p, [0x80, 0x96, 0x98, 0x00, 1, 0, 0, 0]);
        assert!(encode_sample_rate(2_000_000).is_ok());
        assert!(encode_sample_rate(20_000_000).is_ok());
        assert!(encode_sample_rate(1_999_999).is_err());
        assert!(encode_sample_rate(20_000_001).is_err());
    }

    #[test]
    fn filter_selection() {
        assert_eq!(baseband_filter_for(0), 1_750_000);
        assert_eq!(baseband_filter_for(1_000_000), 1_750_000);
        assert_eq!(baseband_filter_for(1_750_000), 1_750_000);
        assert_eq!(baseband_filter_for(2_499_999), 1_750_000);
        assert_eq!(baseband_filter_for(2_500_000), 2_500_000);
        assert_eq!(baseband_filter_for(13_000_000), 12_000_000);
        assert_eq!(baseband_filter_for(28_000_000), 28_000_000);
        assert_eq!(baseband_filter_for(50_000_000), 28_000_000);
        for &bw in &BASEBAND_FILTER_BANDWIDTHS {
            assert_eq!(baseband_filter_for(bw), bw);
            assert_eq!(baseband_filter_for(bw + 1), bw);
        }
    }

    #[test]
    fn filter_for_sample_rate() {
        // 0.75 * rate, then round down to a supported value.
        assert_eq!(baseband_filter_for_sample_rate(2_000_000), 1_750_000); // 1.5 MHz -> min
        assert_eq!(baseband_filter_for_sample_rate(8_000_000), 6_000_000);
        assert_eq!(baseband_filter_for_sample_rate(10_000_000), 7_000_000); // 7.5 MHz
        assert_eq!(baseband_filter_for_sample_rate(16_000_000), 12_000_000);
        assert_eq!(baseband_filter_for_sample_rate(20_000_000), 15_000_000);
    }

    #[test]
    fn filter_encoding() {
        assert_eq!(encode_baseband_filter(15_000_000), (0xE1C0, 0x00E4)); // 0x00E4_E1C0
        let (v, i) = encode_baseband_filter(1_750_000);
        assert_eq!(((i as u32) << 16) | v as u32, 1_750_000);
    }

    #[test]
    fn lna_gain() {
        assert_eq!(lna_gain_index(0).unwrap(), 0);
        assert_eq!(lna_gain_index(7).unwrap(), 0);
        assert_eq!(lna_gain_index(8).unwrap(), 8);
        assert_eq!(lna_gain_index(16).unwrap(), 16);
        assert_eq!(lna_gain_index(39).unwrap(), 32);
        assert_eq!(lna_gain_index(40).unwrap(), 40);
        assert!(lna_gain_index(41).is_err());
        assert!(lna_gain_index(255).is_err());
    }

    #[test]
    fn vga_gain() {
        assert_eq!(vga_gain_index(0).unwrap(), 0);
        assert_eq!(vga_gain_index(1).unwrap(), 0);
        assert_eq!(vga_gain_index(20).unwrap(), 20);
        assert_eq!(vga_gain_index(21).unwrap(), 20);
        assert_eq!(vga_gain_index(62).unwrap(), 62);
        assert!(vga_gain_index(63).is_err());
    }

    #[test]
    fn serial_and_version_decoding() {
        let mut reply = [0u8; 24];
        reply[8..12].copy_from_slice(&0u32.to_le_bytes());
        reply[12..16].copy_from_slice(&0u32.to_le_bytes());
        reply[16..20].copy_from_slice(&0x1234_5678u32.to_le_bytes());
        reply[20..24].copy_from_slice(&0x9abc_def0u32.to_le_bytes());
        assert_eq!(
            decode_serial(&reply).unwrap(),
            "0000000000000000123456789abcdef0"
        );
        assert!(decode_serial(&reply[..23]).is_none());
        assert_eq!(decode_version(b"git-44df9d1\0junk"), "git-44df9d1");
        assert_eq!(decode_version(b"2024.02.1"), "2024.02.1");
    }

    #[test]
    fn m0_state_decoding() {
        let mut r = [0u8; M0_STATE_LEN];
        r[0..2].copy_from_slice(&1u16.to_le_bytes());
        r[4..8].copy_from_slice(&1u32.to_le_bytes());
        r[8..12].copy_from_slice(&0xdead_beefu32.to_le_bytes());
        r[16..20].copy_from_slice(&7u32.to_le_bytes());
        r[36..40].copy_from_slice(&2u32.to_le_bytes());
        let s = decode_m0_state(&r).unwrap();
        assert_eq!(s.requested_mode, 1);
        assert_eq!(s.active_mode, 1);
        assert_eq!(s.m0_count, 0xdead_beef);
        assert_eq!(s.num_shortfalls, 7);
        assert_eq!(s.error, 2);
        assert!(decode_m0_state(&r[..39]).is_none());
        assert_ne!(M0_STATE_LEN % 64, 0);
    }

    #[test]
    fn m0_transition_predicates() {
        let idle_after_rx = M0State { m0_count: 12345, ..Default::default() };
        assert!(idle_after_rx.off_settled());
        // OFF requested but the firmware has not reached m0_set_mode(IDLE) yet.
        let rx_running = M0State { requested_mode: 2, active_mode: 2, next_mode: 2, m0_count: 999, ..Default::default() };
        assert!(!rx_running.off_settled());
        assert!(rx_running.rx_settled());
        // IDLE requested, not yet acknowledged by the M0.
        let pending = M0State { requested_mode: 0, request_flag: 1, active_mode: 2, ..Default::default() };
        assert!(!pending.off_settled());
        // RX entered (counters reset) but streaming not enabled yet.
        let starting = M0State { requested_mode: 2, active_mode: 2, m0_count: 0, ..Default::default() };
        assert!(!starting.rx_settled());
        // The wedged state seen on the board: RX, counter stuck at 0.
        assert!(starting.rx_dead(Some(0)));
        assert!(!starting.rx_dead(None));
        assert!(!rx_running.rx_dead(Some(998)));
        assert!(rx_running.rx_dead(Some(999)));
        // M0 dropped to IDLE by itself (e.g. missed deadline).
        let m0_idle = M0State { requested_mode: 2, active_mode: 0, error: 3, ..Default::default() };
        assert!(m0_idle.rx_dead(None));
    }

    #[test]
    fn board_names() {
        assert_eq!(board_name(2), "HackRF One");
        assert_eq!(board_name(4), "HackRF One");
        assert_eq!(board_name(0xFF), "undetected");
    }
}
