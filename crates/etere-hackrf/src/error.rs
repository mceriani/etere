use std::fmt;

/// USB transfer failure. Crate-owned so the public API does not depend on the
/// nusb version (same variants and messages as nusb 0.1's type).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TransferError {
    /// Transfer was cancelled (or timed out).
    Cancelled,
    /// Endpoint in a STALL condition.
    Stall,
    /// Device disconnected.
    Disconnected,
    /// Hardware issue or protocol violation.
    Fault,
    /// Unknown or OS-specific error (includes nusb 0.2 `InvalidArgument`).
    Unknown,
}

impl fmt::Display for TransferError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            TransferError::Cancelled => write!(f, "transfer was cancelled"),
            TransferError::Stall => write!(f, "endpoint STALL condition"),
            TransferError::Disconnected => write!(f, "device disconnected"),
            TransferError::Fault => write!(f, "hardware fault or protocol violation"),
            TransferError::Unknown => write!(f, "unknown error"),
        }
    }
}

impl std::error::Error for TransferError {}

impl From<nusb::transfer::TransferError> for TransferError {
    fn from(e: nusb::transfer::TransferError) -> Self {
        use nusb::transfer::TransferError as N;
        match e {
            N::Cancelled => TransferError::Cancelled,
            N::Stall => TransferError::Stall,
            N::Disconnected => TransferError::Disconnected,
            N::Fault => TransferError::Fault,
            N::InvalidArgument | N::Unknown(_) => TransferError::Unknown,
        }
    }
}

/// Errors from opening and controlling the device.
#[derive(Debug)]
pub enum Error {
    /// No HackRF (VID 0x1D50) found on the bus.
    NotFound,
    /// The device was found but could not be opened or its interface claimed
    /// (typically: another process is using it, or the driver is not WinUSB).
    Open(std::io::Error),
    /// A control transfer failed. `TransferError::Disconnected` means the
    /// board was unplugged.
    Usb {
        request: u8,
        error: TransferError,
    },
    /// The device answered with fewer bytes than the request requires.
    ShortReply { request: u8, got: usize, expected: usize },
    /// The firmware rejected a value (gain requests reply 0).
    Rejected { request: u8 },
    /// A parameter is outside the accepted range.
    InvalidParam(&'static str),
    /// An RX stream is already running on this device.
    AlreadyStreaming,
    /// The installed firmware's USB API is older than the request needs.
    Unsupported { required_api: u16, device_api: u16 },
    /// The USB thread could not be started.
    Thread(std::io::Error),
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Error::NotFound => write!(f, "no HackRF found"),
            Error::Open(e) => write!(f, "cannot open HackRF (in use by another program?): {e}"),
            Error::Usb { request, error } => {
                write!(f, "USB control request {request} failed: {error}")
            }
            Error::ShortReply {
                request,
                got,
                expected,
            } => write!(
                f,
                "USB control request {request}: short reply ({got} of {expected} bytes)"
            ),
            Error::Rejected { request } => {
                write!(f, "USB control request {request}: value rejected by firmware")
            }
            Error::InvalidParam(msg) => write!(f, "invalid parameter: {msg}"),
            Error::AlreadyStreaming => write!(f, "an RX stream is already running"),
            Error::Unsupported {
                required_api,
                device_api,
            } => write!(
                f,
                "firmware too old: needs USB API 0x{required_api:04x}, device has 0x{device_api:04x}"
            ),
            Error::Thread(e) => write!(f, "cannot start USB thread: {e}"),
        }
    }
}

impl std::error::Error for Error {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Error::Open(e) | Error::Thread(e) => Some(e),
            Error::Usb { error, .. } => Some(error),
            _ => None,
        }
    }
}

impl Error {
    /// True if the error indicates the board is gone (unplugged).
    pub fn is_disconnected(&self) -> bool {
        matches!(
            self,
            Error::Usb {
                error: TransferError::Disconnected,
                ..
            }
        )
    }
}

/// Errors returned by [`crate::RxStream::recv_timeout`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RxError {
    /// No block arrived within the timeout; the stream is still running.
    Timeout,
    /// The board was unplugged. The stream has ended.
    Disconnected,
    /// No data arrived from the device for several seconds. The stream has ended.
    Stalled,
    /// A bulk transfer failed with another USB error. The stream has ended.
    Usb(TransferError),
    /// The stream was stopped. The stream has ended.
    Stopped,
}

impl RxError {
    /// True for every error after which no more blocks will arrive.
    pub fn is_terminal(&self) -> bool {
        !matches!(self, RxError::Timeout)
    }
}

impl fmt::Display for RxError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            RxError::Timeout => write!(f, "timed out waiting for samples"),
            RxError::Disconnected => write!(f, "HackRF disconnected"),
            RxError::Stalled => write!(f, "HackRF stopped sending samples"),
            RxError::Usb(e) => write!(f, "USB bulk transfer failed: {e}"),
            RxError::Stopped => write!(f, "stream stopped"),
        }
    }
}

impl std::error::Error for RxError {}
