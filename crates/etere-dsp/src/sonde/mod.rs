//! Radiosondes (phase 1: Vaisala RS41 only), as a library: a streaming
//! receiver on a narrow slice around the signal, the frame format with its
//! Reed-Solomon code, the calibration and the measurements, a synthetic
//! frame generator for the tests and a cheap search over a wide band.
//!
//! Format facts (from public
//! descriptions): 4800 Bd GFSK, one frame per second, 320 bytes (518 when
//! extended); bits sent least significant first; 64-byte XOR whitening
//! mask; header 86 35 F4 40 93 DF 1A 60 after de-whitening; 48 parity bytes
//! at offset 8 (two interleaved shortened RS(255,231) codewords: even and
//! odd bytes from offset 0x38); frame type at 0x38; then blocks
//! `id, length, data, CRC-16` from 0x39.
//!
//! No code was taken from other projects: everything is written for Etere
//! from the facts.

pub mod calib;
pub mod demod;
pub mod frame;
pub mod rs;
pub mod search;
pub mod synth;

pub use calib::{CalStatus, Calibration, Ptu};
pub use demod::{Rs41Receiver, SondeFrame, SondeStats, SYMBOL_RATE};
pub use frame::{Check, Decoded, Position, RsOutcome, Status};
