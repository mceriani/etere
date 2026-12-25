//! The two ways the channel is used: one signal inside a search window
//! ([`CwDecoder`]) and every keyed signal of a band ([`CwSurvey`]).

use super::channel::{ChannelStats, CwChannel, Gate};
use super::spot::{fsk_partners, Spot, Spotter};
use num_complex::Complex32;

/// Default half-width of the search window (Hz).
pub const DEFAULT_WINDOW_HZ: f64 = 400.0;
/// Seconds of slice kept so that a channel starts from before the moment
/// its tone was found.
const HISTORY_S: f64 = 8.0;
/// Spots are looked at this often (s).
const SPOT_EVERY_S: f64 = 0.5;
/// Two spots nearer than this are one tone (Hz).
pub const SAME_TONE_HZ: f64 = 30.0;

/// One keyed tone inside `centre +- window` of a slice.
pub struct CwDecoder {
    fs: f64,
    centre: f64,
    window: f64,
    spotter: Spotter,
    hist: Vec<Complex32>,
    hist_pos: usize,
    hist_full: bool,
    since_spot: usize,
    channel: Option<CwChannel>,
    /// Ticks of the slice since the channel last had the gate open.
    unlocked_samples: u64,
    spot: Option<Spot>,
    done: Vec<ChannelStats>,
    /// Channels keep their runs (diagnostics).
    pub trace: bool,
}

impl CwDecoder {
    /// Slice at `fs`; tone searched within `centre_hz +- window_hz` (relative
    /// to the slice centre). The slice must hold the window plus 850 Hz.
    pub fn new(fs: f64, centre_hz: f64, window_hz: f64) -> Self {
        let w = window_hz.max(10.0);
        // The spotter looks wider than the window: a tone at the edge keeps
        // its neighbours for the local-maximum test, and the noise floor is
        // the median of at least +-400 Hz even for a narrow window.
        let half = (w + 20.0).max(400.0);
        let spotter = Spotter::new(fs, centre_hz - half, centre_hz + half);
        CwDecoder {
            fs,
            centre: centre_hz,
            window: w,
            spotter,
            hist: vec![Complex32::new(0.0, 0.0); (HISTORY_S * fs) as usize],
            hist_pos: 0,
            hist_full: false,
            since_spot: 0,
            channel: None,
            unlocked_samples: 0,
            spot: None,
            done: Vec::new(),
            trace: false,
        }
    }

    pub fn process(&mut self, x: &[Complex32], out: &mut String) {
        // Cut at the moments the spots are looked at, so that the result
        // does not depend on how the input is split.
        let period = ((SPOT_EVERY_S * self.fs) as usize).max(1);
        let mut x = x;
        while !x.is_empty() {
            let n = (period - self.since_spot).min(x.len());
            self.step(&x[..n], out);
            self.since_spot += n;
            if self.since_spot >= period {
                self.since_spot = 0;
                self.choose(out);
            }
            x = &x[n..];
        }
    }

    fn step(&mut self, x: &[Complex32], out: &mut String) {
        self.spotter.process(x);
        for &s in x {
            self.hist[self.hist_pos] = s;
            self.hist_pos += 1;
            if self.hist_pos == self.hist.len() {
                self.hist_pos = 0;
                self.hist_full = true;
            }
        }
        if let Some(ch) = self.channel.as_mut() {
            ch.process(x, out);
            if ch.locked() {
                self.unlocked_samples = 0;
            } else {
                self.unlocked_samples += x.len() as u64;
            }
        }
    }

    pub fn flush(&mut self, out: &mut String) {
        if let Some(ch) = self.channel.as_mut() {
            ch.flush(out);
        }
    }

    fn best_spot(&self) -> Option<Spot> {
        let spots = self.spotter.spots();
        let fsk = fsk_partners(&spots);
        spots
            .into_iter()
            .zip(fsk)
            .filter(|(s, f)| !f && !self.spotter.fsk_partner(s.offset_hz) && (s.offset_hz - self.centre).abs() <= self.window)
            .map(|(s, _)| s)
            .max_by(|a, b| a.peak_db.total_cmp(&b.peak_db))
    }

    fn choose(&mut self, out: &mut String) {
        // A channel whose tone turns out to be one of an FSK pair stops.
        if let Some(f) = self.channel.as_ref().map(|c| c.freq_hz()) {
            let spots = self.spotter.spots();
            let fsk = fsk_partners(&spots);
            if self.spotter.fsk_partner(f) || spots.iter().zip(fsk).any(|(s, p)| p && (s.offset_hz - f).abs() < SAME_TONE_HZ) {
                if let Some(mut old) = self.channel.take() {
                    old.flush(out);
                    self.done.push(old.stats());
                }
                self.spot = None;
            }
        }
        let Some(best) = self.best_spot() else { return };
        let respawn = match &self.channel {
            None => true,
            // A channel that has not shown text for 20 s gives way to a
            // different keyed tone.
            Some(ch) => {
                self.unlocked_samples as f64 > 20.0 * self.fs && (ch.freq_hz() - best.offset_hz).abs() > SAME_TONE_HZ
            }
        };
        if !respawn {
            return;
        }
        if let Some(mut old) = self.channel.take() {
            old.flush(out);
            self.done.push(old.stats());
        }
        let mut ch = CwChannel::new(self.fs, best.offset_hz);
        if self.trace {
            ch.trace = Some(Vec::new());
        }
        // Start from the history so the first characters are not lost.
        let (a, b) = if self.hist_full { (&self.hist[self.hist_pos..], &self.hist[..self.hist_pos]) } else { (&self.hist[..0], &self.hist[..self.hist_pos]) };
        ch.process(a, out);
        ch.process(b, out);
        self.channel = Some(ch);
        self.unlocked_samples = 0;
        self.spot = Some(best);
    }

    /// Bytes held on the heap.
    pub fn heap_bytes(&self) -> usize {
        self.spotter.heap_bytes() + self.hist.capacity() * std::mem::size_of::<Complex32>() + self.channel.as_ref().map_or(0, |c| c.heap_bytes())
    }

    pub fn spot(&self) -> Option<Spot> {
        self.spot
    }

    /// Statistics of the current channel and of those it replaced.
    pub fn stats(&self) -> Vec<ChannelStats> {
        let mut v = self.done.clone();
        if let Some(ch) = &self.channel {
            v.push(ch.stats());
        }
        v
    }

    pub fn current(&self) -> Option<ChannelStats> {
        self.channel.as_ref().map(|c| c.stats())
    }

    pub fn channel(&self) -> Option<&CwChannel> {
        self.channel.as_ref()
    }

    pub fn gate(&self) -> Option<Gate> {
        self.channel.as_ref().map(|c| c.gate())
    }
}

/// One row of the band survey.
pub struct SurveyRow {
    pub spot: Spot,
    pub channel: CwChannel,
    pub text: String,
    /// Slice time when the tone was found (s).
    pub found_s: f64,
}

/// Every keyed tone between two frequencies of a (wider) slice.
pub struct CwSurvey {
    fs: f64,
    spotter: Spotter,
    since_spot: usize,
    samples: u64,
    pub rows: Vec<SurveyRow>,
}

impl CwSurvey {
    pub fn new(fs: f64, lo_hz: f64, hi_hz: f64) -> Self {
        CwSurvey { fs, spotter: Spotter::new(fs, lo_hz, hi_hz), since_spot: 0, samples: 0, rows: Vec::new() }
    }

    pub fn process(&mut self, x: &[Complex32]) {
        let period = ((SPOT_EVERY_S * self.fs) as usize).max(1);
        let mut x = x;
        while !x.is_empty() {
            let n = (period - self.since_spot).min(x.len());
            self.step(&x[..n]);
            self.since_spot += n;
            if self.since_spot >= period {
                self.since_spot = 0;
                self.look();
            }
            x = &x[n..];
        }
    }

    fn step(&mut self, x: &[Complex32]) {
        self.spotter.process(x);
        for r in &mut self.rows {
            r.channel.process(x, &mut r.text);
        }
        self.samples += x.len() as u64;
    }

    fn look(&mut self) {
        let spots = self.spotter.spots();
        let fsk = fsk_partners(&spots);
        for (s, f) in spots.into_iter().zip(fsk) {
            if f || self.spotter.fsk_partner(s.offset_hz) {
                continue;
            }
            if self.rows.iter().any(|r| (r.channel.freq_hz() - s.offset_hz).abs() < SAME_TONE_HZ) {
                continue;
            }
            self.rows.push(SurveyRow {
                spot: s,
                channel: CwChannel::new(self.fs, s.offset_hz),
                text: String::new(),
                found_s: self.samples as f64 / self.fs,
            });
        }
    }

    pub fn flush(&mut self) {
        for r in &mut self.rows {
            r.channel.flush(&mut r.text);
        }
    }
}
