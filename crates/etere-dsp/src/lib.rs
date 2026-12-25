//! etere-dsp: pure signal processing for the Etere HackRF receiver.
//! No I/O, no threads.
//!
//! Input everywhere is the HackRF native format: interleaved signed 8-bit IQ,
//! I first. Full scale (128 counts) is magnitude 1.0 = 0 dBFS.

pub mod acars;
pub mod ais;
pub mod adsb;
pub mod ax25;
pub mod data;
pub mod ddc;
pub mod demod;
pub mod denoise;
pub mod digital;
pub mod digitext;
pub mod dmr;
pub mod dpmr;
pub mod dsc;
pub mod dstar;
pub mod fax;
pub mod neural;
pub mod noisesq;
pub mod nx;
pub mod p25;
pub mod packet9600;
pub mod pocsag;
pub mod picture;
pub mod psk31;
pub mod plus;
pub mod rds;
pub mod autogain;
pub mod classify;
pub mod cw;
pub mod dab;
pub mod fir;
pub mod flex;
pub mod follow;
pub mod fsk4;
pub mod gsm;
pub mod hfdl;
pub mod lora;
pub mod ft4;
pub mod ft8;
pub mod ident;
pub mod ism;
pub mod level;
pub mod meteor;
pub mod receiver;
pub mod resample;
pub mod rtty;
pub mod scan;
pub mod scandump;
pub mod snapshot;
pub mod sonde;
pub mod speech;
pub mod sstv;
pub mod tones;
pub mod sqauto;
pub mod spectrum;
pub mod synth;
pub mod tetra;
pub mod tetra_mac;
pub mod tetra_pdu;
pub mod tlm300;
#[cfg(feature = "tetra-voice")]
pub mod tetra_voice;
pub mod vdl2;
pub mod vor;
pub mod watch;
pub mod wspr;
pub mod width;
pub mod ysf;

pub use ddc::{Ddc, DdcInfo, Decim};
pub use demod::{Demodulator, Mode, SquelchKind};
pub use denoise::{Denoiser, Method as DenoiseMethod, NoiseReducer};
pub use num_complex::Complex32;
pub use receiver::{Receiver, AUDIO_RATE};
pub use resample::Resampler;
pub use spectrum::{reduce_max, Spectrum, Window};
pub use autogain::{AutoGain, Gains, Measurement, Outcome, Reason, Step};
pub use classify::{Classification, Classifier, ClassifierState, Features, SignalKind};
pub use level::{AdcMeter, AdcReading};
pub use scan::{Composite, Detection, Device, DeviceFrame, LogEntry, ScanConfig, Scanner, SignalLog};
pub use width::{WidthEstimate, WidthKind, WidthTracker};
