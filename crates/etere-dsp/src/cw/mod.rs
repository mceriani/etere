//! Morse telegraphy (CW) as a library: finds keyed tones in a narrow
//! complex slice, follows one tone, learns its speed and timing (hand
//! keying included) and shows text only while the keying is Morse.
//!
//! - [`spot`]: keyed-tone finder on short FFT frames (steady lines never
//!   qualify: they are never near the floor).
//! - [`channel`]: one tone from samples to text, with the gate that keeps
//!   carriers, noise, voice, FSK and FT8 silent.
//! - [`decoder`]: one signal in a search window, or every keyed signal of a
//!   band (survey).
//! - [`synth`]: generator for the tests.
//!
//! The alphabet is ITU-R M.1677 plus the usual amateur procedure signs.
//! Everything here was written for Etere; no code was taken from other
//! projects.

pub mod channel;
pub mod decoder;
pub mod filters;
pub mod morse;
pub mod spot;
pub mod synth;

pub use channel::{ChannelStats, CwChannel, Gate};
pub use decoder::{CwDecoder, CwSurvey, SurveyRow, DEFAULT_WINDOW_HZ};
pub use spot::{Spot, Spotter};
