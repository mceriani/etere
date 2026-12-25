//! Small devices of the 433 / 868 MHz ISM bands (weather sensors, meters,
//! remote controls...). A cheap burst detector ([`detect`]) runs on the
//! whole input; only the bursts are down-converted and analysed
//! ([`analyse`]: modulation class, timing, bits after the line codes).
//!
//! Images: the HackRF mirror image of a strong burst (same time, opposite
//! offset, >= 20 dB weaker) is reported as such and not analysed.

pub mod analyse;
pub mod bits;
pub mod detect;
pub mod gen;
pub mod nmode;
pub mod proto;
pub mod synth;
pub mod tuned;

use analyse::Analysis;
use detect::{DetectConfig, Detector, RawBurst};
use nmode::NReceiver;
use proto::{Decoders, Message};
use std::collections::VecDeque;

#[derive(Clone, Copy, Debug)]
pub struct IsmConfig {
    /// Input sampling rate (Hz).
    pub rate: f64,
    /// Frequency of the input centre (Hz), for the reports.
    pub centre_hz: f64,
    pub detect: DetectConfig,
    /// Analyse the bursts (off: detection only).
    pub analyse: bool,
    /// Run the device decoders on the analysed bursts.
    pub decode: bool,
    /// Analyse only the bursts whose detected centre is within this of the
    /// input centre (Hz); None: all.
    pub analyse_within_hz: Option<f64>,
}

impl IsmConfig {
    pub fn new(rate: f64, centre_hz: f64) -> Self {
        Self { rate, centre_hz, detect: DetectConfig::new(rate), analyse: true, decode: true, analyse_within_hz: None }
    }
}

/// One burst, analysed.
#[derive(Clone, Debug)]
pub struct BurstReport {
    /// Start of the burst record (s from the start of the stream).
    pub time: f64,
    /// Start of the signal (s from the start of the stream).
    pub signal_time: f64,
    /// Detector duration (first to last hot frame, s).
    pub detect_s: f64,
    /// Centre frequency (Hz).
    pub freq_hz: f64,
    /// Occupied band seen by the detector (Hz).
    pub band_hz: f64,
    /// Detector peak over the bin floor (dB).
    pub peak_db: f32,
    /// Mirror image of a stronger burst at this frequency (Hz).
    pub image_of: Option<f64>,
    pub truncated: bool,
    pub analysis: Option<Analysis>,
    /// Messages decoded from this burst.
    pub messages: Vec<Message>,
    /// Its bits carry an identifier that is never shown in full (remote
    /// controls, tyre sensors, meters): they are masked.
    pub remote: bool,
    /// Recognised, without a message (e.g. a reply burst).
    pub label: Option<&'static str>,
}

/// Mirror-image test: offsets within this of each other's negative (Hz).
const IMAGE_TOL_HZ: f64 = 12e3;
/// The stronger burst must exceed the image by this (dB).
const IMAGE_MARGIN_DB: f32 = 20.0;

struct Recent {
    start: u64,
    end: u64,
    offset: f64,
    peak_db: f32,
}

pub struct IsmReceiver {
    cfg: IsmConfig,
    det: Detector,
    raw: Vec<RawBurst>,
    recent: VecDeque<Recent>,
    dec: Decoders,
    /// Wireless M-Bus mode N, when the input holds its band (169 MHz).
    nmode: Option<Box<NReceiver>>,
    nmsgs: Vec<Message>,
    watch: Vec<(u64, f32)>,
    pub images: u64,
}

/// Label of a burst the mode N receiver read as a frame.
pub const LABEL_MODE_N: &str = "Wireless M-Bus mode N frame";

impl IsmReceiver {
    pub fn new(cfg: IsmConfig) -> Self {
        let mut det = Detector::new(cfg.detect);
        // Mode N runs only while its band is busy (the detector's band watch, 16 frames).
        let nmode = (cfg.analyse && cfg.decode && nmode::covers(cfg.centre_hz, cfg.rate)).then(|| {
            let (lo, hi) = NReceiver::band_offsets(cfg.centre_hz);
            det.set_watch(lo, hi, 16);
            Box::new(NReceiver::gated(cfg.rate, cfg.centre_hz, det.watch_samples()))
        });
        Self { det, cfg, raw: Vec::new(), recent: VecDeque::new(), dec: Decoders::new(), nmode, nmsgs: Vec::new(), watch: Vec::new(), images: 0 }
    }

    pub fn config(&self) -> &IsmConfig {
        &self.cfg
    }

    /// The input moved by a small step (a slice that follows the VFO):
    /// frequencies are given from the new centre.
    pub fn set_centre(&mut self, centre_hz: f64) {
        self.cfg.centre_hz = centre_hz;
    }

    pub fn detector(&self) -> &Detector {
        &self.det
    }

    /// Whether the mode N receiver runs on this input.
    pub fn mode_n(&self) -> bool {
        self.nmode.is_some()
    }

    /// Share of the time the mode N receiver ran (its band busy), and its openings.
    pub fn mode_n_busy(&self) -> Option<(f64, u64)> {
        self.nmode.as_ref().map(|n| n.busy_share())
    }

    pub fn process_iq(&mut self, iq: &[i8], out: &mut Vec<BurstReport>) {
        let mut raw = std::mem::take(&mut self.raw);
        self.det.process(iq, &mut raw);
        // Mode N before the bursts' reports: a burst it read is labelled.
        if let Some(n) = self.nmode.as_mut() {
            self.det.take_watch(&mut self.watch);
            n.process_gated(iq, &self.watch, &mut self.nmsgs);
            self.watch.clear();
            self.n_reports(out);
        }
        for b in raw.drain(..) {
            out.push(self.report(b));
        }
        self.raw = raw;
    }

    /// End of stream: closes the bursts in progress.
    pub fn flush(&mut self, out: &mut Vec<BurstReport>) {
        if let Some(n) = self.nmode.as_mut() {
            n.flush(&mut self.nmsgs);
            self.n_reports(out);
        }
        let mut raw = std::mem::take(&mut self.raw);
        self.det.flush(&mut raw);
        for b in raw.drain(..) {
            out.push(self.report(b));
        }
        self.raw = raw;
    }

    /// The messages of mode N, one report each (no burst analysis).
    fn n_reports(&mut self, out: &mut Vec<BurstReport>) {
        for m in self.nmsgs.drain(..) {
            out.push(BurstReport {
                time: m.time,
                signal_time: m.time,
                detect_s: 0.0,
                freq_hz: m.freq_hz,
                band_hz: 12.5e3,
                peak_db: m.level_db,
                image_of: None,
                truncated: false,
                analysis: None,
                messages: vec![m],
                remote: true,
                label: None,
            });
        }
    }

    fn report(&mut self, b: RawBurst) -> BurstReport {
        let rate = self.cfg.rate;
        let end = b.start + b.samples() as u64;
        // Stronger burst at the mirror offset, overlapping in time (closed or still active)?
        let mut image_of = None;
        for r in &self.recent {
            if r.start < end && b.start < r.end && (r.offset + b.offset_hz).abs() < IMAGE_TOL_HZ && r.peak_db >= b.peak_db + IMAGE_MARGIN_DB {
                image_of = Some(r.offset);
            }
        }
        if image_of.is_none() {
            for (lo, hi, pk) in self.det.active_bands() {
                let c = 0.5 * (lo + hi);
                if (c + b.offset_hz).abs() < IMAGE_TOL_HZ + 0.5 * (hi - lo) && pk >= b.peak_db + IMAGE_MARGIN_DB {
                    image_of = Some(c);
                }
            }
        }
        self.recent.push_back(Recent { start: b.start, end, offset: b.offset_hz, peak_db: b.peak_db });
        let keep = end.saturating_sub((2.0 * rate) as u64);
        while self.recent.front().is_some_and(|r| r.end < keep) {
            self.recent.pop_front();
        }
        if image_of.is_some() {
            self.images += 1;
        }
        let near = self.cfg.analyse_within_hz.is_none_or(|w| b.offset_hz.abs() <= w);
        let analysis = (self.cfg.analyse && near && image_of.is_none()).then(|| analyse::analyse(&b, rate));
        let time = b.start as f64 / rate;
        let mut r = BurstReport {
            time,
            signal_time: time + analysis.as_ref().map(|a| a.start_s).unwrap_or(b.lead as f64 / rate),
            detect_s: b.hot_frames as f64 * self.det.bins() as f64 / rate,
            freq_hz: self.cfg.centre_hz + analysis.as_ref().map(|a| a.offset_hz).unwrap_or(b.offset_hz),
            band_hz: b.hi_hz - b.lo_hz,
            peak_db: b.peak_db,
            image_of: image_of.map(|o| self.cfg.centre_hz + o),
            truncated: b.truncated,
            analysis,
            messages: Vec::new(),
            remote: false,
            label: None,
        };
        if self.cfg.decode {
            if let Some(a) = &r.analysis {
                let o = self.dec.decode(&proto::Input { time: r.signal_time, freq_hz: r.freq_hz, truncated: r.truncated, a });
                (r.messages, r.remote, r.label) = (o.messages, o.remote, o.label);
            }
        }
        // The band of mode N: its bursts carry meter identifiers (masked);
        // one the narrow receiver read is labelled.
        if (nmode::BAND_LO_HZ - 10e3..=nmode::BAND_HI_HZ + 10e3).contains(&r.freq_hz) {
            r.remote = true;
            let end = time + b.samples() as f64 / rate;
            if r.label.is_none() && r.messages.is_empty() && self.nmode.as_ref().is_some_and(|n| n.recent().any(|s| s.start < end && time < s.end && (s.freq_hz - r.freq_hz).abs() < 10e3)) {
                r.label = Some(LABEL_MODE_N);
            }
        }
        r
    }
}
