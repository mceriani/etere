//! Finds keyed tones in a band of a complex slice: short FFT frames (bins
//! of ~15 Hz, ~64 ms long, a new frame every ~16 ms); per bin, the share of
//! frames well above the band floor ("high", > 9 dB) and the share near the
//! floor ("low", < 3 dB), as exponential averages over ~10 s. A keyed tone
//! has both; a steady line (carrier, receiver spur, comb tooth) is never low;
//! noise is almost never high.

use num_complex::Complex32;
use rustfft::{Fft, FftPlanner};
use std::sync::Arc;

/// Target bin width (Hz).
const BIN_HZ: f64 = 15.6;
/// "High" frame: this many dB over the floor (the floor is the median, over
/// the band, of the long-term mean power per bin).
const HIGH_DB: f32 = 9.0;
/// "Low" frame: below this many dB over the floor.
const LOW_DB: f32 = 3.0;
/// Averaging time of the shares and of the floor (s).
const TAU_S: f64 = 10.0;
/// Keyed when the high share is at least this...
pub const MIN_HIGH: f32 = 0.05;
/// ...and the low share at least this.
pub const MIN_LOW: f32 = 0.2;
/// Statistics needed before a bin can be called keyed (s).
const MIN_TIME_S: f64 = 2.5;

/// A keyed tone found in the band.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Spot {
    /// Frequency relative to the slice centre (Hz).
    pub offset_hz: f64,
    /// Share of high frames.
    pub high: f32,
    /// Share of low frames.
    pub low: f32,
    /// Mean power of the high frames over the floor (dB).
    pub peak_db: f32,
}

/// Common FSK shifts (Hz): two keyed tones this far apart are taken as one
/// teleprinter signal, not as telegraphy.
const FSK_SHIFTS: [f64; 3] = [170.0, 437.5, 850.0];
/// Tolerance on the shift (Hz): 425/450 Hz fall in the middle family.
const FSK_SHIFT_TOL: f64 = 15.0;
/// Share of high frames that makes a weak FSK partner tone.
const FSK_PARTNER_HIGH: f32 = 0.02;
/// The two FSK tones are within this level of each other (dB).
const FSK_LEVEL_DB: f32 = 15.0;

/// For each spot, whether another keyed spot sits at an FSK shift from it
/// with a similar level (both tones of a teleprinter are keyed).
pub fn fsk_partners(spots: &[Spot]) -> Vec<bool> {
    spots
        .iter()
        .map(|a| {
            spots.iter().any(|b| {
                let d = (a.offset_hz - b.offset_hz).abs();
                FSK_SHIFTS.iter().any(|&s| (d - s).abs() <= FSK_SHIFT_TOL)
                    && (a.peak_db - b.peak_db).abs() <= FSK_LEVEL_DB
            })
        })
        .collect()
}

pub struct Spotter {
    n: usize,
    hop: usize,
    fs: f64,
    fft: Arc<dyn Fft<f32>>,
    win: Vec<f32>,
    ring: Vec<Complex32>,
    pos: usize,
    filled: usize,
    since: usize,
    work: Vec<Complex32>,
    scratch: Vec<Complex32>,
    /// FFT bin index of each band bin (unshifted spectrum).
    bins: Vec<usize>,
    /// Frequency of each band bin (Hz).
    freqs: Vec<f64>,
    mean: Vec<f32>,
    high: Vec<f32>,
    low: Vec<f32>,
    high_pow: Vec<f32>,
    pow: Vec<f32>,
    sorted: Vec<f32>,
    floor: f32,
    alpha: f32,
    frames: u64,
}

impl Spotter {
    /// Band `lo_hz..hi_hz` relative to the centre of a slice at `fs`.
    pub fn new(fs: f64, lo_hz: f64, hi_hz: f64) -> Self {
        let n = (fs / BIN_HZ).round().max(16.0) as usize;
        let n = n.next_power_of_two().min(1 << 14);
        let hop = (n / 4).max(1);
        let fft = FftPlanner::new().plan_fft_forward(n);
        let win: Vec<f32> = (0..n).map(|i| (0.5 - 0.5 * (2.0 * std::f64::consts::PI * i as f64 / n as f64).cos()) as f32).collect();
        let df = fs / n as f64;
        let lo = (lo_hz.max(-0.45 * fs) / df).ceil() as i64;
        let hi = (hi_hz.min(0.45 * fs) / df).floor() as i64;
        let mut bins = Vec::new();
        let mut freqs = Vec::new();
        for k in lo..=hi {
            bins.push(k.rem_euclid(n as i64) as usize);
            freqs.push(k as f64 * df);
        }
        let m = bins.len();
        let frame_s = hop as f64 / fs;
        let scratch = vec![Complex32::new(0.0, 0.0); fft.get_inplace_scratch_len()];
        Spotter {
            n,
            hop,
            fs,
            fft,
            win,
            ring: vec![Complex32::new(0.0, 0.0); n],
            pos: 0,
            filled: 0,
            since: 0,
            work: vec![Complex32::new(0.0, 0.0); n],
            scratch,
            bins,
            freqs,
            mean: vec![0.0; m],
            high: vec![0.0; m],
            low: vec![0.0; m],
            high_pow: vec![0.0; m],
            pow: vec![0.0; m],
            sorted: Vec::with_capacity(m),
            floor: 0.0,
            alpha: (frame_s / TAU_S) as f32,
            frames: 0,
        }
    }

    /// Bytes held on the heap (FFT plan counted as its twiddles and scratch).
    pub fn heap_bytes(&self) -> usize {
        let c = std::mem::size_of::<Complex32>();
        (self.ring.capacity() + self.work.capacity() + self.scratch.capacity() + 2 * self.n) * c
            + self.win.capacity() * 4
            + (self.bins.capacity() + self.freqs.capacity()) * 8
            + (self.mean.capacity() + self.high.capacity() + self.low.capacity() + self.high_pow.capacity() + self.pow.capacity() + self.sorted.capacity()) * 4
    }

    pub fn bin_hz(&self) -> f64 {
        self.fs / self.n as f64
    }

    pub fn frames(&self) -> u64 {
        self.frames
    }

    /// Seconds of statistics collected.
    pub fn seconds(&self) -> f64 {
        self.frames as f64 * self.hop as f64 / self.fs
    }

    pub fn process(&mut self, x: &[Complex32]) {
        for &s in x {
            self.ring[self.pos] = s;
            self.pos = (self.pos + 1) % self.n;
            if self.filled < self.n {
                self.filled += 1;
            }
            self.since += 1;
            if self.since >= self.hop && self.filled == self.n {
                self.since = 0;
                self.frame();
            }
        }
    }

    fn frame(&mut self) {
        let n = self.n;
        for i in 0..n {
            self.work[i] = self.ring[(self.pos + i) % n] * self.win[i];
        }
        self.fft.process_with_scratch(&mut self.work, &mut self.scratch);
        let m = self.bins.len();
        for j in 0..m {
            self.pow[j] = self.work[self.bins[j]].norm_sqr();
        }
        self.frames += 1;
        // Fast start: plain average for the first frames, then exponential.
        let a = self.alpha.max(1.0 / self.frames as f32);
        for j in 0..m {
            self.mean[j] += a * (self.pow[j] - self.mean[j]);
        }
        if self.frames <= 64 || self.frames.is_multiple_of(8) {
            self.sorted.clear();
            self.sorted.extend_from_slice(&self.mean);
            let mid = m / 2;
            if m > 0 {
                self.sorted.select_nth_unstable_by(mid, |a, b| a.total_cmp(b));
                self.floor = self.sorted[mid].max(1e-30);
            }
        }
        let hi_t = self.floor * 10f32.powf(HIGH_DB / 10.0);
        let lo_t = self.floor * 10f32.powf(LOW_DB / 10.0);
        for j in 0..m {
            let p = self.pow[j];
            let h = (p > hi_t) as u8 as f32;
            let l = (p < lo_t) as u8 as f32;
            self.high[j] += a * (h - self.high[j]);
            self.low[j] += a * (l - self.low[j]);
            if p > hi_t {
                let b = a.max(0.02);
                self.high_pow[j] += b * (p - self.high_pow[j]);
            }
        }
    }

    fn keyed(&self, j: usize) -> bool {
        self.high[j] >= MIN_HIGH && self.low[j] >= MIN_LOW
    }

    /// Whether some bin within `tol_hz` of `f_hz` is keyed at least weakly
    /// (high frames FSK_PARTNER_HIGH of the time, low frames MIN_LOW): a
    /// steady carrier or an empty bin is not.
    pub fn keyed_near(&self, f_hz: f64, tol_hz: f64) -> bool {
        if self.seconds() < MIN_TIME_S {
            return false;
        }
        self.freqs
            .iter()
            .enumerate()
            .any(|(j, &f)| (f - f_hz).abs() <= tol_hz && self.high[j] >= FSK_PARTNER_HIGH && self.low[j] >= MIN_LOW)
    }

    /// The frequencies of the bins [`Spotter::keyed_near`] accepts (keyed at
    /// least weakly); empty before MIN_TIME_S of statistics. For callers
    /// that ask about many frequencies at once: `keyed_near(f, tol)` is
    /// `weakly_keyed().iter().any(|&g| (g - f).abs() <= tol)`.
    pub fn weakly_keyed(&self) -> Vec<f64> {
        if self.seconds() < MIN_TIME_S {
            return Vec::new();
        }
        self.freqs.iter().enumerate().filter(|&(j, _)| self.high[j] >= FSK_PARTNER_HIGH && self.low[j] >= MIN_LOW).map(|(_, &f)| f).collect()
    }

    /// Whether a tone at an FSK shift from `offset_hz` is keyed too, even
    /// weakly (a teleprinter's two tones often fade apart): any bin within
    /// the shift tolerance with high frames at least FSK_PARTNER_HIGH of the
    /// time and low frames MIN_LOW of the time.
    pub fn fsk_partner(&self, offset_hz: f64) -> bool {
        let bw = self.bin_hz();
        self.freqs.iter().enumerate().any(|(j, &f)| {
            let d = (f - offset_hz).abs();
            FSK_SHIFTS.iter().any(|&s| (d - s).abs() <= FSK_SHIFT_TOL + 0.5 * bw)
                && self.high[j] >= FSK_PARTNER_HIGH
                && self.low[j] >= MIN_LOW
        })
    }

    /// The keyed tones now: one per local maximum of the high-frame power
    /// among keyed bins (neighbours within 2 bins are the same tone).
    pub fn spots(&self) -> Vec<Spot> {
        let mut out = Vec::new();
        if self.seconds() < MIN_TIME_S {
            return out;
        }
        let m = self.bins.len();
        for j in 0..m {
            if !self.keyed(j) {
                continue;
            }
            let p = self.high_pow[j];
            let lo = j.saturating_sub(2);
            let hi = (j + 2).min(m - 1);
            if (lo..=hi).any(|k| k != j && self.keyed(k) && (self.high_pow[k] > p || (self.high_pow[k] == p && k < j))) {
                continue;
            }
            // Parabolic refinement on the log power of the neighbours.
            let mut off = 0.0;
            if j > 0 && j + 1 < m {
                let (a, b, c) = (self.db_of(j - 1), self.db_of(j), self.db_of(j + 1));
                let d = a - 2.0 * b + c;
                if d < 0.0 {
                    off = (0.5 * (a - c) / d).clamp(-0.5, 0.5) as f64;
                }
            }
            out.push(Spot {
                offset_hz: self.freqs[j] + off * self.bin_hz(),
                high: self.high[j],
                low: self.low[j],
                peak_db: 10.0 * (p / self.floor).max(1e-6).log10(),
            });
        }
        out
    }

    fn db_of(&self, j: usize) -> f32 {
        10.0 * self.high_pow[j].max(self.mean[j]).max(1e-30).log10()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn steady_line_is_not_keyed_and_keyed_tone_is() {
        let fs = 4000.0;
        let mut sp = Spotter::new(fs, -400.0, 400.0);
        let mut seed = 1u64;
        let mut rnd = || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            (seed >> 11) as f32 / (1u64 << 53) as f32 - 0.5
        };
        let n = (fs * 12.0) as usize;
        let mut x = Vec::with_capacity(n);
        for i in 0..n {
            let t = i as f64 / fs;
            let carrier = Complex32::from_polar(0.3, (2.0 * std::f64::consts::PI * 200.0 * t) as f32);
            let on = (t * 4.0) as i64 % 2 == 0;
            let keyed = if on { Complex32::from_polar(0.3, (2.0 * std::f64::consts::PI * -150.0 * t) as f32) } else { Complex32::new(0.0, 0.0) };
            x.push(carrier + keyed + Complex32::new(rnd() * 0.05, rnd() * 0.05));
        }
        sp.process(&x);
        let s = sp.spots();
        assert_eq!(s.len(), 1, "{s:?}");
        assert!((s[0].offset_hz + 150.0).abs() < 5.0, "{s:?}");
    }
}
