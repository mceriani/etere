//! Neural speech noise reduction: RNNoise (the pure-Rust `nnnoiseless`
//! port) on 48 kHz mono audio, streaming with any block size.
//!
//! RNNoise works on 480-sample frames; its output lags its input by one
//! frame, and the input is gathered a frame at a time, so the delay is
//! 960 samples (20 ms). Frames of digital silence (closed squelch) are not
//! fed to the network: it keeps the state of the last transmission instead
//! of learning silence, so a new over does not start "pumping" from
//! scratch. Switching on and off cross-fades like the spectral denoiser.
//! No allocation after construction.

use nnnoiseless::DenoiseState;

/// Frame of the network, samples.
pub const FRAME: usize = DenoiseState::FRAME_SIZE;
/// Cross-fade on switching, samples (30 ms).
const XFADE: usize = 1_440;
/// RNNoise works on 16-bit sample values.
const SCALE: f32 = 32_768.0;

pub struct NeuralDenoiser {
    st: Box<DenoiseState<'static>>,
    inb: [f32; FRAME],
    outb: [f32; FRAME],
    /// Output of the previous frame, released while the next is gathered.
    out: [f32; FRAME],
    pos: usize,
    on: bool,
    running: bool,
    /// Samples since starting (the output is valid after 2 frames).
    warm: usize,
    mix: usize,
}

impl Default for NeuralDenoiser {
    fn default() -> Self {
        Self::new()
    }
}

impl NeuralDenoiser {
    pub fn new() -> Self {
        NeuralDenoiser {
            st: DenoiseState::new(),
            inb: [0.0; FRAME],
            outb: [0.0; FRAME],
            out: [0.0; FRAME],
            pos: 0,
            on: false,
            running: false,
            warm: 0,
            mix: 0,
        }
    }

    /// Delay added while active, samples.
    pub fn latency(&self) -> usize {
        2 * FRAME
    }

    pub fn is_on(&self) -> bool {
        self.on
    }

    /// True while the processing runs (on, or fading out).
    pub fn active(&self) -> bool {
        self.running
    }

    /// Click-free on/off.
    pub fn set_on(&mut self, on: bool) {
        if on && !self.running {
            self.out = [0.0; FRAME];
            self.pos = 0;
            self.warm = 0;
            self.mix = 0;
            self.running = true;
        }
        self.on = on;
    }

    /// Processes `audio` in place.
    pub fn process(&mut self, audio: &mut [f32]) {
        if !self.running {
            return;
        }
        let lat = self.latency();
        let mut i = 0;
        while i < audio.len() {
            let n = (FRAME - self.pos).min(audio.len() - i);
            for j in 0..n {
                let x = audio[i + j];
                self.inb[self.pos + j] = x * SCALE;
                let y = self.out[self.pos + j];
                let valid = self.warm + j >= lat;
                let w = if valid { self.mix } else { 0 };
                audio[i + j] = if w == 0 {
                    x
                } else if w == XFADE {
                    y
                } else {
                    x + (w as f32 / XFADE as f32) * (y - x)
                };
                if valid {
                    self.mix = if self.on { (self.mix + 1).min(XFADE) } else { self.mix.saturating_sub(1) };
                }
            }
            self.warm = self.warm.saturating_add(n);
            self.pos += n;
            i += n;
            if self.pos == FRAME {
                self.pos = 0;
                if self.inb.iter().all(|&v| v == 0.0) {
                    // Closed squelch: silence out, the network untouched.
                    self.out = [0.0; FRAME];
                } else {
                    self.st.process_frame(&mut self.outb, &self.inb);
                    for (o, &v) in self.out.iter_mut().zip(&self.outb) {
                        *o = v / SCALE;
                    }
                }
            }
            if !self.on && self.mix == 0 && self.warm >= lat {
                self.running = false;
                return;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn noise(n: usize, rms: f32, seed: u64) -> Vec<f32> {
        let mut r = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
        (0..n)
            .map(|_| {
                r ^= r << 13;
                r ^= r >> 7;
                r ^= r << 17;
                ((r >> 40) as f32 / (1u64 << 24) as f32 - 0.5) * rms * 3.46
            })
            .collect()
    }

    fn rms(x: &[f32]) -> f32 {
        (x.iter().map(|v| v * v).sum::<f32>() / x.len() as f32).sqrt()
    }

    #[test]
    fn off_is_bit_exact_and_on_reduces_noise() {
        let x = noise(48_000 * 4, 0.05, 1);
        let mut d = NeuralDenoiser::new();
        let mut y = x.clone();
        for c in y.chunks_mut(333) {
            d.process(c);
        }
        assert_eq!(x, y);
        d.set_on(true);
        let mut y = x.clone();
        for c in y.chunks_mut(333) {
            d.process(c);
        }
        // (White noise is not what RNNoise was trained on: it takes only a
        // little off; on receiver hiss between words it takes 15-35 dB.)
        let att = 20.0 * (rms(&x[2 * 48_000..]) / rms(&y[2 * 48_000..])).log10();
        assert!(att > 1.0, "{att:.1} dB");
        d.set_on(false);
        for c in y.chunks_mut(333) {
            d.process(c);
        }
        assert!(!d.active());
    }

    #[test]
    fn closed_squelch_gives_silence() {
        let mut x = noise(48_000, 0.05, 2);
        x.extend(std::iter::repeat_n(0.0, 48_000));
        let mut d = NeuralDenoiser::new();
        d.set_on(true);
        for c in x.chunks_mut(256) {
            d.process(c);
        }
        assert!(x[48_000 + 2 * FRAME..].iter().all(|&v| v == 0.0));
    }
}
