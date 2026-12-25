//! Loudness of decoded digital voice (DMR, AMBE+2 at 8 kHz): a slow
//! automatic gain on the vocoder's 20 ms frames that brings the active
//! speech level to that of analogue NFM speech, and a limiter so that it
//! never clips. Runs in the digital worker (gain measured on the 8 kHz
//! frame, applied and limited on its 48 kHz version): nothing is added to
//! the DSP thread's audio path.
//!
//! The vocoder's output level is not constant: the active speech level of
//! the five calls of the two reference recordings (five talkers) spans
//! -27.3 .. -35.4 dBFS (8 dB), so a fixed gain cannot match them all.

/// Active speech level aimed at, dBFS: analogue NFM speech measured the same
/// way (RMS of the 20 ms frames within 25 dB of the loudest frame) on
/// `voce_nfm_snr10.iq` reads -11.7 dBFS. Aimed a little under it: the
/// limiter takes ~1 dB more off talkers with sharp peaks (at -13 the five
/// reference calls came out at -12.6 .. -14.6 dBFS).
pub const TARGET_DB: f32 = -12.0;
/// Speech level assumed at the start of an over (the middle of the measured
/// talkers): the first syllables come out near the target at once.
pub const START_LEVEL_DB: f32 = -31.0;
/// Gain range, dB: never attenuates, never more than this.
pub const MAX_GAIN_DB: f32 = 30.0;
/// Frames under this level are silence between words: they do not move the
/// gain (no boost of silence beyond the gain reached on speech).
pub const SILENCE_DB: f32 = -60.0;
/// A frame counts as speech within this far under the present estimate.
pub const SPEECH_RANGE_DB: f32 = 20.0;
/// Time constant of the speech level estimate, s (dB domain), over the
/// first `FAST_FRAMES` speech frames of an over and afterwards. One frame
/// moves it by at most `MAX_STEP_DB` times its weight (a short loud burst,
/// e.g. a key-up tone, hardly moves it).
pub const FAST_TAU_S: f32 = 0.15;
pub const SLOW_TAU_S: f32 = 0.6;
pub const FAST_FRAMES: u32 = 25;
pub const MAX_STEP_DB: f32 = 10.0;
/// Limiter ceiling on the 48 kHz samples (-1.2 dBFS: the limiter works on
/// the resampled frame, whose peaks can exceed those at 8 kHz by ~2 dB),
/// and how fast its gain recovers.
pub const CEILING: f32 = 0.871;
pub const RELEASE_DB_PER_FRAME: f32 = 1.0;
/// A gap this long between voice frames starts a new over (another talker).
pub const NEW_OVER_GAP_S: f64 = 0.5;

const FRAME_S: f32 = 0.02;

/// The gain stage.
#[derive(Clone, Debug)]
pub struct VoiceLevel {
    /// Speech level estimate, dBFS.
    level_db: f32,
    speech_frames: u32,
    /// Linear gain applied at the end of the last frame.
    last_gain: f32,
    last_time: Option<f64>,
}

impl Default for VoiceLevel {
    fn default() -> Self {
        Self::new()
    }
}

impl VoiceLevel {
    pub fn new() -> Self {
        let mut v = VoiceLevel { level_db: START_LEVEL_DB, speech_frames: 0, last_gain: 1.0, last_time: None };
        v.new_over();
        v
    }

    /// Forgets the talker: the next frame starts from the assumed level.
    pub fn new_over(&mut self) {
        self.level_db = START_LEVEL_DB;
        self.speech_frames = 0;
        self.last_gain = db_to_lin(self.agc_gain_db());
    }

    fn agc_gain_db(&self) -> f32 {
        (TARGET_DB - self.level_db).clamp(0.0, MAX_GAIN_DB)
    }

    /// Gain of the AGC now, dB (diagnostics).
    #[cfg(test)]
    pub fn gain_db(&self) -> f32 {
        self.agc_gain_db()
    }

    /// One frame of vocoder output: `pcm` (8 kHz) moves the speech level
    /// estimate, `out` (the same frame resampled) gets the gain, limited
    /// to the ceiling. `time`: channel time of the frame, s, to see a new
    /// over. No allocation.
    #[cfg_attr(not(feature = "vocoder"), allow(dead_code))]
    pub fn process(&mut self, pcm: &[f32], out: &mut [f32], time: f64) {
        self.run(pcm, out, time, FRAME_S);
    }

    /// Moves the speech level estimate with one frame (`pcm`, 8 kHz).
    fn estimate(&mut self, pcm: &[f32], time: f64, frame_s: f32) {
        if self.last_time.is_some_and(|t| time - t > NEW_OVER_GAP_S || time < t) {
            self.new_over();
        }
        self.last_time = Some(time);
        let p = pcm.iter().map(|x| x * x).sum::<f32>() / pcm.len() as f32;
        let lf = 10.0 * p.max(1e-12).log10();
        if lf > SILENCE_DB && lf > self.level_db - SPEECH_RANGE_DB {
            let tau = if self.speech_frames < FAST_FRAMES { FAST_TAU_S } else { SLOW_TAU_S };
            let a = 1.0 - (-frame_s / tau).exp();
            self.level_db += a * (lf - self.level_db).clamp(-MAX_STEP_DB, MAX_STEP_DB);
            self.speech_frames += 1;
        }
    }

    /// The speech level estimate moved by one frame of `frame_s` seconds,
    /// and the gain of the AGC for it (linear); the limiter is the
    /// caller's (TETRA: with one frame of lookahead, see `tetra_voice`).
    #[cfg(feature = "tetra-voice")]
    pub fn speech_gain(&mut self, pcm: &[f32], time: f64, frame_s: f32) -> f32 {
        if !pcm.is_empty() {
            self.estimate(pcm, time, frame_s);
        }
        db_to_lin(self.agc_gain_db())
    }

    fn run(&mut self, pcm: &[f32], out: &mut [f32], time: f64, frame_s: f32) {
        if pcm.is_empty() {
            return;
        }
        self.estimate(pcm, time, frame_s);
        let peak = out.iter().fold(0.0f32, |m, x| m.max(x.abs()));
        let mut g = db_to_lin(self.agc_gain_db());
        if peak * g > CEILING {
            g = CEILING / peak;
        }
        // Down at once (the whole frame stays under the ceiling); up by a
        // ramp across the frame, at most RELEASE_DB_PER_FRAME.
        let from = self.last_gain;
        let to = if g < from { g } else { g.min(from * db_to_lin(RELEASE_DB_PER_FRAME)) };
        if to <= from {
            for x in out.iter_mut() {
                *x *= to;
            }
        } else {
            let n = out.len() as f32;
            for (i, x) in out.iter_mut().enumerate() {
                *x *= from + (to - from) * (i + 1) as f32 / n;
            }
        }
        self.last_gain = to;
    }
}

fn db_to_lin(db: f32) -> f32 {
    10f32.powf(db / 20.0)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tone(level_db: f32, n: usize, k: &mut usize) -> Vec<f32> {
        let a = db_to_lin(level_db) * std::f32::consts::SQRT_2;
        (0..n)
            .map(|_| {
                *k += 1;
                a * (2.0 * std::f32::consts::PI * 440.0 * *k as f32 / 8000.0).sin()
            })
            .collect()
    }

    /// The frame as both the 8 kHz input and the output (no resampling).
    fn feed(v: &mut VoiceLevel, x: &mut [f32], t: f64) {
        let m = x.to_vec();
        v.process(&m, x, t);
    }

    fn rms_db(x: &[f32]) -> f32 {
        10.0 * (x.iter().map(|v| v * v).sum::<f32>() / x.len() as f32).max(1e-12).log10()
    }

    #[test]
    fn brings_speech_to_the_target_and_never_clips() {
        for level in [-36.0f32, -31.0, -26.0, -18.0] {
            let mut v = VoiceLevel::new();
            let mut k = 0;
            let mut out = Vec::new();
            for f in 0..150 {
                let mut x = tone(level, 160, &mut k);
                feed(&mut v, &mut x, f as f64 * 0.02);
                assert!(x.iter().all(|s| s.abs() <= CEILING + 1e-6));
                if f >= 50 {
                    out.extend_from_slice(&x);
                }
            }
            // A sine has a 3 dB crest: the limiter may hold it a little under.
            let got = rms_db(&out);
            assert!((got - TARGET_DB).abs() < 3.0, "{level}: {got}");
        }
    }

    #[test]
    fn silence_does_not_raise_the_gain_and_a_burst_hardly_moves_it() {
        let mut v = VoiceLevel::new();
        let mut k = 0;
        for f in 0..100 {
            let mut x = tone(-34.0, 160, &mut k);
            feed(&mut v, &mut x, f as f64 * 0.02);
        }
        let g = v.gain_db();
        for f in 100..120 {
            let mut x = vec![0.0001f32; 160];
            feed(&mut v, &mut x, f as f64 * 0.02);
        }
        assert_eq!(v.gain_db(), g);
        // A 140 ms burst 30 dB over the speech.
        for f in 120..127 {
            let mut x = tone(-4.0, 160, &mut k);
            feed(&mut v, &mut x, f as f64 * 0.02);
            assert!(x.iter().all(|s| s.abs() <= CEILING + 1e-6));
        }
        assert!(g - v.gain_db() < 4.0, "{g} {}", v.gain_db());
        // A pause longer than NEW_OVER_GAP_S: a new over, from the start level.
        let mut x = tone(-31.0, 160, &mut k);
        feed(&mut v, &mut x, 10.0);
        assert!((v.gain_db() - (TARGET_DB - START_LEVEL_DB)).abs() < 1.5);
    }
}
