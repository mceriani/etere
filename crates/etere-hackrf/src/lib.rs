//! etere-hackrf: pure-Rust (nusb) receive-only driver for the HackRF One.
//!
//! Receive only: TX mode, SPI flash, CPLD and firmware-update requests are
//! deliberately not implemented.

mod device;
mod error;
pub mod protocol;
mod stream;

pub use device::{DeviceInfo, HackRf};
pub use error::{Error, RxError, TransferError};
pub use stream::{IqBlock, RxConfig, RxStats, RxStream};
