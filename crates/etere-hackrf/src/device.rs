use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::{Duration, Instant};

use nusb::transfer::{ControlIn, ControlOut, ControlType, Recipient};
use nusb::MaybeFuture;

use crate::protocol::{self, request, TransceiverMode};
use crate::stream::{RxConfig, RxStream};
use crate::Error;

/// Static information read once at open.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DeviceInfo {
    pub board_id: u8,
    pub board_name: String,
    pub firmware_version: String,
    /// `bcdDevice` of the USB device descriptor (e.g. 0x0100), as libhackrf.
    pub usb_api_version: u16,
    /// MCU serial (32 hex digits) from BOARD_PARTID_SERIALNO_READ, falling back
    /// to the USB serial-number string descriptor.
    pub serial: Option<String>,
}

const CONTROL_TIMEOUT: Duration = Duration::from_millis(500);

/// Product IDs accepted by `open_first` (HackRF One, Jawbreaker, rad1o).
const PIDS: [u16; 3] = [protocol::HACKRF_ONE_PID, 0x604B, 0xCC15];

fn is_hackrf(d: &nusb::DeviceInfo) -> bool {
    d.vendor_id() == protocol::HACKRF_VID && PIDS.contains(&d.product_id())
}

/// Serialized access to the control endpoint; shared with the USB thread so
/// it can switch the transceiver off when the stream ends.
pub(crate) struct Ctrl {
    iface: nusb::Interface,
    // Serializes control requests, and keeps radio-reprogramming requests
    // out of the firmware's transceiver mode transitions (see `settle_*`).
    lock: Mutex<()>,
    /// Firmware supports GET_M0_STATE (USB API >= 0x0106).
    m0_ok: bool,
}

/// Longest wait for the firmware to finish a transceiver mode transition.
const SETTLE_TIMEOUT: Duration = Duration::from_millis(500);
/// Fixed wait used instead when the firmware cannot report its M0 state.
const SETTLE_BLIND: Duration = Duration::from_millis(50);
const SETTLE_POLL: Duration = Duration::from_millis(1);

/*
Why transitions must be waited for (firmware 2026.01.3, reproduced on the
board): SET_TRANSCEIVER_MODE only queues the new mode; the firmware's main
loop then performs the transition (transceiver_startup/_shutdown), which
reprograms the Si5351C clock generator over I2C and the MAX2837/RFFC5071 over
SPI. Other vendor requests (SAMPLE_RATE_SET, SET_FREQ, filter, gains, amp)
run inside the USB interrupt and touch the same buses. A request arriving
while the main loop is mid-transition interleaves the two bus transactions.
Observed result: Si5351C clock outputs powered down (CLK0 control register
= 0xC0), the M0 sits in RX with m0_count = 0 forever, and since the firmware
only rewrites those clock-control registers on a clock-source change, the
board stays without samples across processes until it is reset.
Hence: every mode change is sent with the control lock held, and the lock
is released only once the firmware reports the transition complete.
*/

impl Ctrl {
    fn new(iface: nusb::Interface, usb_api_version: u16) -> Ctrl {
        Ctrl {
            iface,
            lock: Mutex::new(()),
            m0_ok: usb_api_version >= protocol::API_M0_STATE,
        }
    }

    pub(crate) fn interface(&self) -> &nusb::Interface {
        &self.iface
    }

    pub(crate) fn guard(&self) -> std::sync::MutexGuard<'_, ()> {
        // The guarded data is `()`, so a poisoned lock carries no broken state.
        self.lock.lock().unwrap_or_else(|p| p.into_inner())
    }

    pub(crate) fn out(&self, request: u8, value: u16, index: u16, data: &[u8]) -> Result<(), Error> {
        let _g = self.guard();
        self.out_locked(request, value, index, data)
    }

    /// OUT request. nusb 0.2 reports success only when the whole data stage
    /// was sent, so there is no short-write case to check.
    pub(crate) fn out_locked(&self, request: u8, value: u16, index: u16, data: &[u8]) -> Result<(), Error> {
        self.iface
            .control_out(
                ControlOut {
                    control_type: ControlType::Vendor,
                    recipient: Recipient::Device,
                    request,
                    value,
                    index,
                    data,
                },
                CONTROL_TIMEOUT,
            )
            .wait()
            .map_err(|e| Error::Usb {
                request,
                error: e.into(),
            })
    }

    /// IN request of `buf.len()` bytes; returns the number of bytes received
    /// into `buf`. Callers must keep `buf.len()` off multiples of 64: on this
    /// firmware over WinUSB a completely filled 64*n-byte read only returns at
    /// the host timeout.
    pub(crate) fn input(&self, request: u8, value: u16, index: u16, buf: &mut [u8]) -> Result<usize, Error> {
        let _g = self.guard();
        self.input_locked(request, value, index, buf)
    }

    fn input_locked(&self, request: u8, value: u16, index: u16, buf: &mut [u8]) -> Result<usize, Error> {
        let data = self
            .iface
            .control_in(
                ControlIn {
                    control_type: ControlType::Vendor,
                    recipient: Recipient::Device,
                    request,
                    value,
                    index,
                    length: buf.len() as u16,
                },
                CONTROL_TIMEOUT,
            )
            .wait()
            .map_err(|e| Error::Usb {
                request,
                error: e.into(),
            })?;
        let n = data.len().min(buf.len());
        buf[..n].copy_from_slice(&data[..n]);
        Ok(n)
    }

    pub(crate) fn m0_supported(&self) -> bool {
        self.m0_ok
    }

    /// GET_M0_STATE without version check or lock (caller holds the lock).
    pub(crate) fn m0_state_locked(&self) -> Result<protocol::M0State, Error> {
        // 40-byte request: not a multiple of 64, so a full reply does not
        // trigger the WinUSB wait-for-timeout quirk.
        let mut r = [0u8; protocol::M0_STATE_LEN];
        let n = self.input_locked(request::GET_M0_STATE, 0, 0, &mut r)?;
        protocol::decode_m0_state(&r[..n]).ok_or(Error::ShortReply {
            request: request::GET_M0_STATE,
            got: n,
            expected: protocol::M0_STATE_LEN,
        })
    }

    pub(crate) fn m0_state(&self) -> Result<protocol::M0State, Error> {
        let _g = self.guard();
        self.m0_state_locked()
    }

    /// Polls the M0 state (lock held) until `done` or the timeout. Returns
    /// whether the condition was met. Without GET_M0_STATE support, waits a
    /// fixed time and returns true.
    fn settle_locked(&self, done: impl Fn(&protocol::M0State) -> bool) -> bool {
        if !self.m0_ok {
            thread::sleep(SETTLE_BLIND);
            return true;
        }
        let deadline = Instant::now() + SETTLE_TIMEOUT;
        loop {
            match self.m0_state_locked() {
                Ok(s) if done(&s) => return true,
                Ok(_) => {}
                // Device gone or not answering: nothing left to protect.
                Err(_) => return false,
            }
            if Instant::now() >= deadline {
                return false;
            }
            thread::sleep(SETTLE_POLL);
        }
    }

    /// Sends transceiver OFF and returns once the firmware has finished
    /// shutting the transceiver down (M0 acknowledged IDLE).
    pub(crate) fn set_off_settled(&self) -> Result<(), Error> {
        let _g = self.guard();
        self.out_locked(request::SET_TRANSCEIVER_MODE, TransceiverMode::Off as u16, 0, &[])?;
        self.settle_off_locked();
        Ok(())
    }

    /// Waits (lock held) for the end of transceiver_shutdown: its last step
    /// is the M0 acknowledging IDLE, which clears the whole request word.
    pub(crate) fn settle_off_locked(&self) -> bool {
        self.settle_locked(protocol::M0State::off_settled)
    }

    /// Waits (lock held) for the end of transceiver_startup in RX: the M0
    /// counts samples only once the firmware enables streaming, after every
    /// radio and clock register has been programmed.
    pub(crate) fn settle_rx_locked(&self) -> bool {
        self.settle_locked(protocol::M0State::rx_settled)
    }
}

/// An open HackRF. `Send + Sync`: setters may be called from any thread,
/// also while an [`RxStream`] is running.
pub struct HackRf {
    ctrl: Arc<Ctrl>,
    info: DeviceInfo,
    streaming: Arc<AtomicBool>,
    _device: nusb::Device,
}

impl HackRf {
    /// Opens the first HackRF found, reads [`DeviceInfo`] and puts the board in
    /// a safe idle state: transceiver off, RF amp off, antenna power off.
    pub fn open_first() -> Result<Self, Error> {
        let dev_info = nusb::list_devices()
            .wait()
            .map_err(|e| Error::Open(e.into()))?
            .find(is_hackrf)
            .ok_or(Error::NotFound)?;
        Self::open_info(&dev_info)
    }

    fn open_info(dev_info: &nusb::DeviceInfo) -> Result<Self, Error> {
        let device = dev_info.open().wait().map_err(|e| Error::Open(e.into()))?;
        let iface = device
            .claim_interface(0)
            .wait()
            .map_err(|e| Error::Open(e.into()))?;
        let ctrl = Arc::new(Ctrl::new(iface, dev_info.device_version()));

        let mut b = [0u8; 1];
        let n = ctrl.input(request::BOARD_ID_READ, 0, 0, &mut b)?;
        if n < 1 {
            return Err(Error::ShortReply {
                request: request::BOARD_ID_READ,
                got: n,
                expected: 1,
            });
        }
        let board_id = b[0];

        let mut v = [0u8; 255];
        let n = ctrl.input(request::VERSION_STRING_READ, 0, 0, &mut v)?;
        let firmware_version = protocol::decode_version(&v[..n]);

        let mut s = [0u8; 24];
        let serial = match ctrl.input(request::BOARD_PARTID_SERIALNO_READ, 0, 0, &mut s) {
            Ok(n) => protocol::decode_serial(&s[..n]),
            Err(_) => None,
        }
        .or_else(|| dev_info.serial_number().map(str::to_string));

        let info = DeviceInfo {
            board_id,
            board_name: protocol::board_name(board_id).to_string(),
            firmware_version,
            usb_api_version: dev_info.device_version(),
            serial,
        };

        let hackrf = HackRf {
            ctrl,
            info,
            streaming: Arc::new(AtomicBool::new(false)),
            _device: device,
        };
        // The board may still be streaming for a previous owner: wait for the
        // shutdown to finish before touching the radio.
        hackrf.ctrl.set_off_settled()?;
        hackrf.set_amp(false)?;
        hackrf.set_antenna_power(false)?;
        Ok(hackrf)
    }

    /// Reboots the board's firmware (vendor request RESET, USB API >= 0x0102),
    /// like libhackrf `hackrf_reset`. The board drops off the bus and
    /// re-enumerates a few seconds later; this handle is dead afterwards.
    /// Use [`Self::reset_and_reopen`] to get a working handle back.
    ///
    /// The firmware reboots inside the request, usually before it can be
    /// acknowledged, so a USB error on this request counts as "sent".
    pub fn reset(&self) -> Result<(), Error> {
        self.require_api(protocol::API_RESET)?;
        let _ = self.ctrl.out(request::RESET, 0, 0, &[]);
        Ok(())
    }

    /// Recovery after a stall: resets the board, waits up to `timeout` for it
    /// to re-enumerate, and reopens the same board (matched by serial). The
    /// new handle is in the [`Self::open_first`] state (transceiver, amp and
    /// antenna power off) with firmware defaults for everything else: the
    /// caller must set sample rate, frequency and gains again.
    ///
    /// Drop any [`RxStream`] of this device before calling; a stream still
    /// alive returns `AlreadyStreaming` without resetting anything.
    /// Returns `NotFound` if the board did not come back within `timeout`.
    pub fn reset_and_reopen(self, timeout: Duration) -> Result<HackRf, Error> {
        if self.is_streaming() {
            return Err(Error::AlreadyStreaming);
        }
        let serial = self.info.serial.clone();
        self.reset()?;
        // Release every handle on the old device instance (its Drop's
        // "transceiver off" fails harmlessly: the board is rebooting).
        drop(self);
        Self::wait_reopen(serial.as_deref(), Instant::now() + timeout)
    }

    fn wait_reopen(serial: Option<&str>, deadline: Instant) -> Result<HackRf, Error> {
        // The old instance needs a moment to vanish; opening it would fail anyway.
        thread::sleep(Duration::from_millis(250));
        loop {
            if let Ok(list) = nusb::list_devices().wait() {
                for d in list.filter(is_hackrf) {
                    if let Ok(dev) = Self::open_info(&d) {
                        if serial.is_none() || dev.info.serial.as_deref() == serial {
                            return Ok(dev);
                        }
                    }
                }
            }
            if Instant::now() >= deadline {
                return Err(Error::NotFound);
            }
            thread::sleep(Duration::from_millis(100));
        }
    }

    pub fn info(&self) -> &DeviceInfo {
        &self.info
    }

    /// True while an [`RxStream`] from this device is alive.
    pub fn is_streaming(&self) -> bool {
        self.streaming.load(Ordering::Acquire)
    }

    /// Tunes the center frequency. Accepts 0 - 7.25 GHz (the board is
    /// specified for 1 MHz - 6 GHz).
    pub fn set_frequency(&self, hz: u64) -> Result<(), Error> {
        let payload = protocol::encode_set_freq(hz)?;
        self.ctrl.out(request::SET_FREQ, 0, 0, &payload)
    }

    /// Sets the sample rate (2 - 20 MS/s) and then, like libhackrf, the
    /// baseband filter to the widest supported value <= 0.75 x rate.
    /// Override the filter afterwards with [`Self::set_baseband_filter`].
    ///
    /// Safe at any time. While no stream runs, the firmware only stores the
    /// value and programs it at the next start. While streaming it is
    /// reprogrammed in place: the stream keeps running, but the firmware
    /// loses samples while it reprograms the clock (device overruns, visible
    /// in [`Self::m0_state`]) and the blocks around the change mix both
    /// rates; stopping and restarting the stream is cleaner. Like every
    /// setter, it never overlaps a stream start or stop (see [`Self::start_rx_with`]).
    pub fn set_sample_rate(&self, hz: u32) -> Result<(), Error> {
        let payload = protocol::encode_sample_rate(hz)?;
        let (value, index) =
            protocol::encode_baseband_filter(protocol::baseband_filter_for_sample_rate(hz));
        let _g = self.ctrl.guard();
        self.ctrl.out_locked(request::SAMPLE_RATE_SET, 0, 0, &payload)?;
        self.ctrl
            .out_locked(request::BASEBAND_FILTER_BANDWIDTH_SET, value, index, &[])
    }

    /// Sets the baseband (anti-alias) filter to the widest supported value
    /// `<= hz` (minimum 1.75 MHz). See [`protocol::baseband_filter_for`].
    pub fn set_baseband_filter(&self, hz: u32) -> Result<(), Error> {
        let (value, index) = protocol::encode_baseband_filter(protocol::baseband_filter_for(hz));
        self.ctrl
            .out(request::BASEBAND_FILTER_BANDWIDTH_SET, value, index, &[])
    }

    /// LNA (IF) gain, 0 - 40 dB; rounded down to an 8 dB step.
    pub fn set_lna_gain(&self, db: u8) -> Result<(), Error> {
        self.set_gain(request::SET_LNA_GAIN, protocol::lna_gain_index(db)?)
    }

    /// VGA (baseband) gain, 0 - 62 dB; rounded down to a 2 dB step.
    pub fn set_vga_gain(&self, db: u8) -> Result<(), Error> {
        self.set_gain(request::SET_VGA_GAIN, protocol::vga_gain_index(db)?)
    }

    fn set_gain(&self, request: u8, index: u16) -> Result<(), Error> {
        let mut r = [0u8; 1];
        let n = self.ctrl.input(request, 0, index, &mut r)?;
        if n != 1 || r[0] == 0 {
            return Err(Error::Rejected { request });
        }
        Ok(())
    }

    /// Firmware streaming state (read-only), e.g. `num_shortfalls` = RX
    /// overruns on the device. Needs USB API >= 0x0106.
    pub fn m0_state(&self) -> Result<protocol::M0State, Error> {
        self.require_api(protocol::API_M0_STATE)?;
        self.ctrl.m0_state()
    }

    fn require_api(&self, required_api: u16) -> Result<(), Error> {
        if self.info.usb_api_version < required_api {
            return Err(Error::Unsupported {
                required_api,
                device_api: self.info.usb_api_version,
            });
        }
        Ok(())
    }

    /// RF front-end amplifier (+~11 dB). Off at open.
    pub fn set_amp(&self, on: bool) -> Result<(), Error> {
        self.ctrl.out(request::AMP_ENABLE, on as u16, 0, &[])
    }

    /// DC power on the antenna port (bias tee). Off at open.
    pub fn set_antenna_power(&self, on: bool) -> Result<(), Error> {
        self.ctrl.out(request::ANTENNA_ENABLE, on as u16, 0, &[])
    }

    /// Starts receiving with [`RxConfig::default`].
    pub fn start_rx(&self) -> Result<RxStream, Error> {
        self.start_rx_with(RxConfig::default())
    }

    /// Starts receiving with explicit buffer sizing. Only one stream per
    /// device may exist at a time.
    ///
    /// Returns once the firmware has finished its RX startup (typically
    /// 2-7 ms; bounded at 0.5 s, after which a firmware that reports its M0
    /// state but has not started counting samples ends the stream at once with
    /// [`crate::RxError::Stalled`]), and dropping the [`RxStream`] returns once
    /// the firmware has finished switching off. Control calls from other
    /// threads wait meanwhile: a request reaching the firmware during a mode
    /// transition can leave the board without a sample clock until it is
    /// reset (see `Ctrl` in device.rs). On firmware without GET_M0_STATE
    /// (USB API < 0x0106) a fixed 50 ms wait is used instead.
    pub fn start_rx_with(&self, config: RxConfig) -> Result<RxStream, Error> {
        if self
            .streaming
            .compare_exchange(false, true, Ordering::AcqRel, Ordering::Acquire)
            .is_err()
        {
            return Err(Error::AlreadyStreaming);
        }
        RxStream::start(self.ctrl.clone(), self.streaming.clone(), config).inspect_err(|_| {
            self.streaming.store(false, Ordering::Release);
        })
    }
}

impl Drop for HackRf {
    fn drop(&mut self) {
        // A running stream switches the transceiver off itself when it ends;
        // otherwise make sure the board is left idle.
        if !self.is_streaming() {
            let _ = self.ctrl.set_off_settled();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn assert_send_sync<T: Send + Sync>() {}

    #[test]
    fn hackrf_is_send_sync() {
        assert_send_sync::<HackRf>();
        assert_send_sync::<DeviceInfo>();
    }
}
