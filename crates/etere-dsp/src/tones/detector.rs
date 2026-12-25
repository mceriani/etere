//! All tone detectors of one channel behind one streaming interface.

use super::ctcss::{CtcssDetector, CtcssEvent};
use super::dcsdet::{DcsClass, DcsDetector, DcsEvent};
use super::voice::{VoiceDetector, VoiceEvent};
use super::{ToneFrontEnd, ToneSamples};
use num_complex::Complex32;

/// One detected tone event of a channel.
#[derive(Clone, Debug, PartialEq)]
pub enum ToneEvent {
    Ctcss(CtcssEvent),
    Dcs(DcsEvent),
    Voice(VoiceEvent),
}

impl ToneEvent {
    pub fn start_s(&self) -> f64 {
        match self {
            ToneEvent::Ctcss(e) => e.start_s,
            ToneEvent::Dcs(e) => e.start_s,
            ToneEvent::Voice(VoiceEvent::Selcall(e)) => e.start_s,
            ToneEvent::Voice(VoiceEvent::Dtmf(e)) => e.start_s,
            ToneEvent::Voice(VoiceEvent::Burst(e)) => e.start_s,
        }
    }

    /// Detectors proven only on synthetic signals.
    pub fn synthetic_only(&self) -> bool {
        matches!(self, ToneEvent::Dcs(_) | ToneEvent::Voice(VoiceEvent::Dtmf(_)) | ToneEvent::Voice(VoiceEvent::Burst(_)))
    }
}

/// Channel samples in, tone events out (front end + all detectors).
pub struct ToneDetector {
    fe: ToneFrontEnd,
    pub detectors: ToneDetectors,
    samples: ToneSamples,
}

impl ToneDetector {
    pub fn new(channel_rate: f64) -> Self {
        let fe = ToneFrontEnd::new(channel_rate);
        let detectors = ToneDetectors::new(fe.sub_rate(), fe.voice_rate());
        ToneDetector { fe, detectors, samples: ToneSamples::default() }
    }

    pub fn front_end(&self) -> &ToneFrontEnd {
        &self.fe
    }

    /// Branch samples of the last [`ToneDetector::process`] call.
    pub fn last_samples(&self) -> &ToneSamples {
        &self.samples
    }

    pub fn process(&mut self, x: &[Complex32], out: &mut Vec<ToneEvent>) {
        self.samples.clear();
        self.fe.process(x, &mut self.samples);
        self.detectors.process(&self.samples, out);
    }

    pub fn finish(&mut self, out: &mut Vec<ToneEvent>) {
        self.detectors.finish(out);
    }
}

/// The detectors fed with the branches of a [`ToneFrontEnd`].
pub struct ToneDetectors {
    ctcss: CtcssDetector,
    dcs: DcsDetector,
    voice: VoiceDetector,
    sub_rate: f64,
    sub_n: u64,
    /// Intervals (s) with a strong sub-audible line: a DCS event that
    /// overlaps one is the slicing of a CTCSS tone and is dropped.
    lines: Vec<(f64, f64)>,
    line_open: Option<f64>,
    tmp_c: Vec<CtcssEvent>,
    tmp_d: Vec<DcsEvent>,
    tmp_v: Vec<VoiceEvent>,
}

impl ToneDetectors {
    pub fn new(sub_rate: f64, voice_rate: f64) -> Self {
        ToneDetectors {
            ctcss: CtcssDetector::new(sub_rate),
            dcs: DcsDetector::new(sub_rate),
            voice: VoiceDetector::new(voice_rate),
            sub_rate,
            sub_n: 0,
            lines: Vec::new(),
            line_open: None,
            tmp_c: Vec::new(),
            tmp_d: Vec::new(),
            tmp_v: Vec::new(),
        }
    }

    pub fn dcs(&self) -> &DcsDetector {
        &self.dcs
    }

    /// The CTCSS tone (index in `tables::CTCSS`) of the event open now.
    pub fn open_ctcss(&self) -> Option<usize> {
        self.ctcss.open_tone()
    }

    /// The DCS code of the event open now; none while a CTCSS line is
    /// present (such a DCS event is the slicing of the tone and is dropped).
    pub fn open_dcs(&self) -> Option<&DcsClass> {
        if self.line_open.is_some() || self.ctcss.line_present() {
            None
        } else {
            self.dcs.open_class()
        }
    }

    pub fn process(&mut self, s: &ToneSamples, out: &mut Vec<ToneEvent>) {
        // The sub branch is fed in CTCSS blocks so the line state follows it.
        let blk = self.ctcss_block();
        let mut i = 0;
        while i < s.sub.len() {
            let to_edge = blk - (self.sub_n as usize % blk);
            let j = (i + to_edge).min(s.sub.len());
            let part = &s.sub[i..j];
            self.ctcss.process(part, &mut self.tmp_c);
            self.sub_n += part.len() as u64;
            let now = self.sub_n as f64 / self.sub_rate;
            let line = self.ctcss.line_present();
            match (line, self.line_open) {
                // The line began LINE_RUN windows back, each window 300 ms.
                (true, None) => self.line_open = Some(now - 0.35 - (super::ctcss::LINE_RUN - 1) as f64 * self.ctcss.block_s()),
                (false, Some(t0)) => {
                    self.lines.push((t0, now));
                    self.line_open = None;
                }
                _ => {}
            }
            self.dcs.set_suppressed(line);
            self.dcs.process(part, &mut self.tmp_d);
            i = j;
        }
        self.voice.process(&s.voice, &mut self.tmp_v);
        self.drain(out);
        let now = self.sub_n as f64 / self.sub_rate;
        self.lines.retain(|l| now - l.1 < 30.0);
    }

    fn ctcss_block(&self) -> usize {
        ((self.ctcss.block_s() * self.sub_rate).round() as usize).max(1)
    }

    pub fn finish(&mut self, out: &mut Vec<ToneEvent>) {
        self.ctcss.finish(&mut self.tmp_c);
        if let Some(t0) = self.line_open.take() {
            self.lines.push((t0, f64::MAX));
        }
        self.dcs.finish(&mut self.tmp_d);
        self.voice.finish(&mut self.tmp_v);
        self.drain(out);
    }

    fn drain(&mut self, out: &mut Vec<ToneEvent>) {
        out.extend(self.tmp_c.drain(..).map(ToneEvent::Ctcss));
        for e in self.tmp_d.drain(..) {
            let hit = self.lines.iter().any(|&(a, b)| e.start_s < b && e.end_s > a) || self.line_open.is_some_and(|a| e.end_s > a);
            if !hit {
                out.push(ToneEvent::Dcs(e));
            }
        }
        out.extend(self.tmp_v.drain(..).map(ToneEvent::Voice));
    }
}
