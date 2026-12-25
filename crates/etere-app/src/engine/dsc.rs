//! DSC, the digital selective calls of ships on short wave: the engine's
//! side ([`etere_dsp::dsc`] does the decoding).
//!
//! Where it runs ([`active`]): with Decoding on Automatic in USB where a
//! published channel lies between 0.3 kHz below and 3 kHz above the dial,
//! alone, on all the published channels there; the setting "DSC (ships)"
//! forces it anywhere: off the published channels it reads one, 1.7 kHz
//! above the dial (below it in LSB). Nothing of it runs elsewhere.
//!
//! The calls go the way of the other data messages: event lines, rows of
//! the panel, positions on its map.

use etere_dsp::data::DataEvent;
use etere_dsp::dsc::DscReceiver;
use etere_dsp::{Complex32, Mode};

pub use etere_dsp::dsc::dial;

use super::digital::DigitalSetting;

/// DSC runs (see the module documentation).
pub fn active(setting: DigitalSetting, mode: Mode, tuned_hz: f64) -> bool {
    match setting {
        DigitalSetting::Dsc => mode != Mode::Wfm,
        DigitalSetting::Auto => mode == Mode::Usb && dial(tuned_hz),
        _ => false,
    }
}

/// DSC on the worker's side: every block, the channel gate aside (it
/// measures the channel's middle, not a tone beside the dial).
pub struct DscPart {
    gen: u64,
    rate: f64,
    lsb: bool,
    rx: DscReceiver,
    /// Channel time of its first sample, s.
    t0: f64,
}

impl DscPart {
    pub fn new(gen: u64, rate: f64, mode: Mode, tuned_hz: f64, t0: f64) -> DscPart {
        let lsb = mode == Mode::Lsb;
        DscPart { gen, rate, lsb, rx: DscReceiver::new(rate, tuned_hz, lsb), t0 }
    }

    /// It cannot go on with this channel. A small retune it follows.
    pub fn stale(&self, gen: u64, rate: f64, mode: Mode) -> bool {
        (self.gen, self.rate, self.lsb) != (gen, rate, mode == Mode::Lsb)
    }

    /// One block, centred on the dial; the events in channel time. Returns
    /// the counts (valid, failed).
    pub fn block(&mut self, x: &[Complex32], tuned_hz: f64, out: &mut Vec<DataEvent>) -> (u64, u64) {
        use etere_dsp::data::DataDecoder;
        self.rx.retune(tuned_hz);
        let from = out.len();
        self.rx.receive(x, out);
        for e in &mut out[from..] {
            e.time += self.t0;
        }
        let s = self.rx.stats();
        (s.valid, s.failed)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn where_it_runs() {
        let auto = DigitalSetting::Auto;
        assert!(active(auto, Mode::Usb, 6.3103e6) && active(auto, Mode::Usb, 6.312e6) && active(auto, Mode::Usb, 2.1858e6));
        assert!(!active(auto, Mode::Usb, 6.306e6) && !active(auto, Mode::Lsb, 6.3103e6) && !active(auto, Mode::Usb, 14.074e6));
        assert!(!active(DigitalSetting::Cw, Mode::Usb, 6.3103e6));
        assert!(active(DigitalSetting::Dsc, Mode::Lsb, 7.0e6) && !active(DigitalSetting::Dsc, Mode::Wfm, 7.0e6));
        // Alone there, and on nobody else's dial.
        for k in 0..60_000 {
            let f = k as f64 * 500.0;
            if dial(f) {
                assert!(!super::super::sstv::active(auto, Mode::Usb, f) && !super::super::hfdigi::active(auto, Mode::Usb, f).any(), "{f}");
                assert!(!super::super::hfdigi::mode_dial(f) && !super::super::fax::dial(f) && !super::super::hfdl::dial(f), "{f}");
            }
        }
    }
}
