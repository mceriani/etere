//! WSPR receiver: from the FT8 slice (about 5000 Hz centred 1500 Hz above
//! the dial) to 375 Hz (256 samples per symbol, one tone per 256-point bin),
//! one window per 2-minute slot, decoded when complete:
//!
//! 1. spectrogram of one-symbol windows, zero-padded to a quarter of a tone
//!    (0.37 Hz), at eighth-symbol steps, over +-115 Hz around 1500 Hz;
//! 2. candidates: the average spectrum of the slot, four tones summed,
//!    against the median floor; local maxima, strongest first;
//! 3. per candidate: time (+-2 s), frequency (+-1.5 Hz) and linear drift
//!    (+-4.4 Hz over the transmission) against the sync vector;
//! 4. soft data bits from the two tones each symbol can take (noncoherent
//!    likelihoods with the measured signal and noise), deinterleaved, the
//!    sequential decoder with a bounded number of moves;
//! 5. there is no CRC: a decode is kept only when the call sign is well
//!    formed, the locator valid, the power one of the type-1 values, and the
//!    message re-encoded matches the hard decisions closely enough
//!    ([`Params::max_errors`]).

use super::fano::{self, Metrics};
use super::{order, symbols, unpack, Message, NSYM, SLOT_S, START_S, SYMBOL_S, SYNC, TONE_HZ};
use crate::{Decim, Resampler};
use num_complex::Complex32;
use rustfft::{Fft, FftPlanner};
use std::sync::Arc;
use std::time::Instant;

/// Working rate (Hz): 256 samples per symbol.
pub const RATE: f64 = 375.0;
const NSPS: usize = 256;
const NFFT: usize = 1024;
/// Spectrogram step (samples, an eighth of a symbol).
const STEP: usize = 32;
const ROWS_PER_SYM: usize = NSPS / STEP;
/// Bins per tone.
const BPT: usize = NFFT / NSPS;
/// Half width of the spectrogram (bins of RATE / NFFT Hz): +-115 Hz.
const HALF_COLS: usize = 314;
/// Window: from 2.5 s before the nominal start (slot + 1 s) for 116 s.
const PRE_S: f64 = 2.5;
const WINDOW_S: f64 = 116.0;
/// Time searched either side of the nominal start (s).
const DT_SEARCH_S: f64 = 2.1;
/// 10 log10(2500 / tone spacing).
const SNR_REF_DB: f64 = 32.326;

/// Tunable parameters (defaults are the measured choice).
#[derive(Clone, Debug)]
pub struct Params {
    /// Candidates: four-tone power of the average spectrum over the floor.
    pub min_ratio: f32,
    pub max_candidates: usize,
    /// Minimum normalised sync score (noise ~0, a clean signal ~1).
    pub min_sync: f32,
    /// Drift searched either side, in bins (0.37 Hz) over the transmission.
    pub drift_bins: i32,
    /// Fano threshold step (bits) and the most moves per attempt.
    pub delta: f32,
    pub max_cycles: usize,
    /// Most data symbols (of 162) whose hard decision may differ from the
    /// re-encoded message.
    pub max_errors: usize,
}

impl Default for Params {
    fn default() -> Self {
        Params { min_ratio: 1.06, max_candidates: 40, min_sync: 0.14, drift_bins: 12, delta: 2.0, max_cycles: 60_000, max_errors: 55 }
    }
}

impl Params {
    pub fn set(&mut self, name: &str, v: f64) -> Result<(), String> {
        match name {
            "min_ratio" => self.min_ratio = v as f32,
            "max_candidates" => self.max_candidates = v as usize,
            "min_sync" => self.min_sync = v as f32,
            "drift_bins" => self.drift_bins = v as i32,
            "delta" => self.delta = v as f32,
            "max_cycles" => self.max_cycles = v as usize,
            "max_errors" => self.max_errors = v as usize,
            _ => return Err(format!("unknown parameter: {name}")),
        }
        Ok(())
    }
}

/// One decoded transmission.
#[derive(Clone, Debug)]
pub struct WsprDecode {
    /// UTC start of the 2-minute slot (unix s).
    pub slot_unix: i64,
    /// S/N in 2500 Hz (dB).
    pub snr_db: f64,
    /// Start relative to slot + 1 s (s).
    pub dt_s: f64,
    /// Audio frequency of the centre of the four tones, mid-transmission (Hz).
    pub freq_hz: f64,
    /// Linear drift (Hz per minute).
    pub drift_hz_min: f64,
    pub call: String,
    pub locator: String,
    pub dbm: u8,
    /// Data symbols whose hard decision differs from the message.
    pub errors: usize,
    pub sync: f32,
    pub cycles: usize,
}

/// Counters of the last slot.
#[derive(Clone, Copy, Debug, Default)]
pub struct SlotStats {
    pub candidates: usize,
    pub tried: usize,
    pub decoded: usize,
    /// Decodes not shown: types 2 and 3 (power outside the type-1 list) or
    /// badly formed.
    pub other: usize,
    /// Decodes refused by the re-encoding check.
    pub refused: usize,
    pub ms: f64,
}

struct Hyp {
    sync: f32,
    row: usize,
    col: i32,
    drift: i32,
}

struct SlotDecoder {
    p: Params,
    fft: Arc<dyn Fft<f32>>,
    fbuf: Vec<Complex32>,
    scratch: Vec<Complex32>,
    /// rows x cols cell powers (top 16 bits of the f32).
    spec: Vec<u16>,
    rows: usize,
    cols: usize,
    avg: Vec<f32>,
    order: [u8; NSYM],
}

impl SlotDecoder {
    fn new(p: Params) -> Self {
        let n = (WINDOW_S * RATE) as usize;
        let rows = (n - NSPS) / STEP + 1;
        let cols = 2 * HALF_COLS + 1;
        let mut planner = FftPlanner::<f32>::new();
        let fft = planner.plan_fft_forward(NFFT);
        let scratch = vec![Complex32::new(0.0, 0.0); fft.get_inplace_scratch_len()];
        SlotDecoder { p, fft, fbuf: vec![Complex32::new(0.0, 0.0); NFFT], scratch, spec: vec![0; rows * cols], rows, cols, avg: vec![0.0; cols], order: order() }
    }

    fn memory_bytes(&self) -> usize {
        self.spec.capacity() * 2 + (self.fbuf.capacity() + self.scratch.capacity() + NFFT) * 8 + self.avg.capacity() * 4
    }

    #[inline]
    fn cell(&self, r: usize, c: i32) -> f32 {
        if c < 0 || c as usize >= self.cols {
            return 0.0;
        }
        f32::from_bits((self.spec[r * self.cols + c as usize] as u32) << 16)
    }

    fn col_hz(c: f64) -> f64 {
        (c - HALF_COLS as f64) * RATE / NFFT as f64
    }

    fn spectrogram(&mut self, x: &[Complex32]) {
        for r in 0..self.rows {
            let s0 = r * STEP;
            self.fbuf[..NSPS].copy_from_slice(&x[s0..s0 + NSPS]);
            for v in &mut self.fbuf[NSPS..] {
                *v = Complex32::new(0.0, 0.0);
            }
            self.fft.process_with_scratch(&mut self.fbuf, &mut self.scratch);
            let row = &mut self.spec[r * self.cols..(r + 1) * self.cols];
            for (c, v) in row.iter_mut().enumerate() {
                let k = (c as i64 - HALF_COLS as i64).rem_euclid(NFFT as i64) as usize;
                *v = (self.fbuf[k].norm_sqr().to_bits() >> 16) as u16;
            }
        }
        for c in 0..self.cols {
            let mut s = 0.0f64;
            for r in 0..self.rows {
                s += self.cell(r, c as i32) as f64;
            }
            self.avg[c] = (s / self.rows as f64) as f32;
        }
    }

    /// Column offset of symbol `k` for a total drift of `d` bins.
    #[inline]
    fn drift_off(k: usize, d: i32) -> i32 {
        (d as f32 * (k as f32 - 80.5) / 161.0).round() as i32
    }

    fn sync_score(&self, row: usize, col: i32, d: i32) -> f32 {
        let (mut s, mut tot) = (0f32, 0f32);
        for (k, &sy) in SYNC.iter().enumerate() {
            let r = row + ROWS_PER_SYM * k;
            let c = col + Self::drift_off(k, d);
            let p0 = self.cell(r, c);
            let p1 = self.cell(r, c + BPT as i32);
            let p2 = self.cell(r, c + 2 * BPT as i32);
            let p3 = self.cell(r, c + 3 * BPT as i32);
            let v = (p1 + p3) - (p0 + p2);
            s += if sy == 1 { v } else { -v };
            tot += p0 + p1 + p2 + p3;
        }
        s / tot.max(1e-30)
    }

    fn decode_slot(&mut self, x: &[Complex32], slot_unix: i64, out: &mut Vec<WsprDecode>) -> SlotStats {
        let t0 = Instant::now();
        let mut st = SlotStats::default();
        self.spectrogram(x);
        // Noise floor: the median of the average spectrum.
        let mut sorted = self.avg.clone();
        sorted.sort_by(f32::total_cmp);
        let floor = sorted[sorted.len() / 2].max(1e-30);
        // Candidates: tone-0 column, centre within +-105 Hz of 1500 Hz.
        let span = 3 * BPT as i32;
        let lo = HALF_COLS as i32 - (105.0 * NFFT as f64 / RATE) as i32 - span / 2;
        let hi = HALF_COLS as i32 + (105.0 * NFFT as f64 / RATE) as i32 - span / 2;
        let four = |c: i32| -> f32 { (0..4).map(|t| self.avg[(c + t * BPT as i32) as usize]).sum::<f32>() / (4.0 * floor) };
        let mut cands: Vec<(f32, i32)> = Vec::new();
        for c in lo.max(6)..=hi.min(self.cols as i32 - span - 7) {
            let v = four(c);
            if v < self.p.min_ratio {
                continue;
            }
            if (c - 5..=c + 5).filter(|&o| o != c).any(|o| four(o) > v || (four(o) == v && o < c)) {
                continue;
            }
            cands.push((v, c));
        }
        cands.sort_by(|a, b| b.0.total_cmp(&a.0));
        cands.truncate(self.p.max_candidates);
        st.candidates = cands.len();
        // Rows of the nominal start and the time searched.
        let nominal = (PRE_S * RATE / STEP as f64).round() as i64;
        let dr = (DT_SEARCH_S * RATE / STEP as f64).round() as i64;
        let last_row = self.rows as i64 - 1 - (ROWS_PER_SYM * (NSYM - 1)) as i64;
        let mut seen: Vec<(String, f64)> = Vec::new();
        for &(_, c0) in &cands {
            let mut best = Hyp { sync: f32::MIN, row: 0, col: 0, drift: 0 };
            for row in (nominal - dr).max(0)..=(nominal + dr).min(last_row) {
                for col in c0 - 4..=c0 + 4 {
                    for d in (-self.p.drift_bins..=self.p.drift_bins).step_by(2) {
                        let s = self.sync_score(row as usize, col, d);
                        if s > best.sync {
                            best = Hyp { sync: s, row: row as usize, col, drift: d };
                        }
                    }
                }
            }
            if best.sync < self.p.min_sync {
                continue;
            }
            // Fine: drift in single bins, and the neighbours in time and
            // frequency, best first.
            let mut hyps: Vec<Hyp> = Vec::new();
            for dd in -1..=1 {
                for dc in -1..=1 {
                    for drow in -1i64..=1 {
                        let row = best.row as i64 + drow;
                        if row < 0 || row > last_row {
                            continue;
                        }
                        let (col, d) = (best.col + dc, best.drift + dd);
                        hyps.push(Hyp { sync: self.sync_score(row as usize, col, d), row: row as usize, col, drift: d });
                    }
                }
            }
            hyps.sort_by(|a, b| b.sync.total_cmp(&a.sync));
            hyps.truncate(4);
            st.tried += 1;
            for h in &hyps {
                let Some(dec) = self.try_decode(h, floor, slot_unix, &mut st) else { continue };
                let key = format!("{} {} {}", dec.call, dec.locator, dec.dbm);
                if !seen.iter().any(|s| s.0 == key && (s.1 - dec.freq_hz).abs() < 6.0) {
                    seen.push((key, dec.freq_hz));
                    out.push(dec);
                    st.decoded += 1;
                }
                break;
            }
        }
        st.ms = t0.elapsed().as_secs_f64() * 1e3;
        st
    }

    fn try_decode(&self, h: &Hyp, floor: f32, slot_unix: i64, st: &mut SlotStats) -> Option<WsprDecode> {
        // Tone powers of every symbol.
        let mut p = [[0f32; 4]; NSYM];
        for (k, pk) in p.iter_mut().enumerate() {
            let r = h.row + ROWS_PER_SYM * k;
            let c = h.col + Self::drift_off(k, h.drift);
            for (t, v) in pk.iter_mut().enumerate() {
                *v = self.cell(r, c + (t * BPT) as i32);
            }
        }
        // Signal energy per symbol from the hard decisions; noise per cell =
        // the floor.
        let n0 = floor as f64;
        let es = (p.iter().enumerate().map(|(k, pk)| pk[SYNC[k] as usize].max(pk[SYNC[k] as usize + 2]) as f64).sum::<f64>() / NSYM as f64 - n0).max(0.05 * n0);
        let a = 2.0 * es.sqrt() / n0;
        // Soft data bits in channel order, then deinterleaved to code order.
        let mut llr_ch = [0f32; NSYM];
        for k in 0..NSYM {
            let s = SYNC[k] as usize;
            let r0 = (p[k][s] as f64).sqrt();
            let r1 = (p[k][s + 2] as f64).sqrt();
            llr_ch[k] = (ln_i0(a * r1) - ln_i0(a * r0)) as f32;
        }
        let mut llr = [0f32; NSYM];
        for (q, &j) in self.order.iter().enumerate() {
            llr[q] = llr_ch[j as usize];
        }
        let d = fano::decode(&Metrics::from_llr(&llr), self.p.delta, self.p.max_cycles)?;
        let (call, locator, dbm) = match unpack(d.msg50) {
            Message::Standard { call, locator, dbm } => (call, locator, dbm),
            Message::Other => {
                st.other += 1;
                return None;
            }
        };
        let sy = symbols(d.msg50);
        let errors = (0..NSYM).filter(|&k| ((p[k][SYNC[k] as usize + 2] > p[k][SYNC[k] as usize]) as u8) != sy[k] >> 1).count();
        if errors > self.p.max_errors {
            st.refused += 1;
            return None;
        }
        // S/N: power on the transmitted tones against the floor.
        let ps = (0..NSYM).map(|k| p[k][sy[k] as usize] as f64).sum::<f64>() / NSYM as f64;
        let ratio = ((ps - n0) / n0).max(1e-3);
        let snr_db = (10.0 * ratio.log10() - SNR_REF_DB).max(-40.0);
        let start = (h.row * STEP) as f64 / RATE;
        let f0 = Self::col_hz(h.col as f64);
        let drift_hz = h.drift as f64 * RATE / NFFT as f64;
        Some(WsprDecode {
            slot_unix,
            snr_db,
            dt_s: start - PRE_S,
            freq_hz: f0 + 1.5 * TONE_HZ,
            drift_hz_min: drift_hz * 60.0 / ((NSYM as f64 - 1.0) * SYMBOL_S),
            call,
            locator,
            dbm,
            errors,
            sync: h.sync,
            cycles: d.cycles,
        })
    }
}

/// ln I0(x), the modified Bessel function of order 0.
fn ln_i0(x: f64) -> f64 {
    let x = x.abs();
    if x < 3.75 {
        let t = (x / 3.75) * (x / 3.75);
        (1.0 + t * (3.515_622_9 + t * (3.089_942_4 + t * (1.206_749_2 + t * (0.265_973_2 + t * (0.036_076_8 + t * 0.004_581_3)))))).ln()
    } else {
        let t = 3.75 / x;
        let poly = 0.398_942_28 + t * (0.013_285_92 + t * (0.002_253_19 + t * (-0.001_575_65 + t * (0.009_162_81 + t * (-0.020_577_06 + t * (0.026_355_37 + t * (-0.016_476_33 + t * 0.003_923_77)))))));
        x - 0.5 * x.ln() + poly.ln()
    }
}

/// Streaming receiver: slice samples in (any rate of a few kHz, 0 Hz at
/// `centre_audio_hz` above the dial), decodes out after every slot.
pub struct WsprReceiver {
    centre_audio: f64,
    decim: Decim,
    resamp: Resampler,
    tmp: Vec<Complex32>,
    tmp2: Vec<Complex32>,
    /// UTC of the first working-rate sample.
    first_unix: f64,
    /// Working-rate samples produced so far.
    n_out: i64,
    buf: Vec<Complex32>,
    /// Working-rate index of `buf[0]` once the window is open.
    slot: i64,
    dec: SlotDecoder,
    slots_done: usize,
    last: SlotStats,
    /// Totals of the decodes not shown and refused.
    pub other_total: u64,
    pub refused_total: u64,
}

impl WsprReceiver {
    pub fn new(rate: f64, first_unix: f64, centre_audio_hz: f64) -> Self {
        Self::with_params(rate, first_unix, centre_audio_hz, Params::default())
    }

    pub fn with_params(rate: f64, first_unix: f64, centre_audio_hz: f64, p: Params) -> Self {
        let decim = Decim::new(rate, 4.0 * RATE);
        let resamp = Resampler::new(decim.output_rate(), RATE, 150.0);
        let n = (WINDOW_S * RATE) as usize;
        // The first slot whose window starts after the first sample (up to
        // 1 s of it may be missing: zeros).
        let slot = ((first_unix + PRE_S - START_S - 1.0) / SLOT_S).ceil() as i64 * SLOT_S as i64;
        WsprReceiver {
            centre_audio: centre_audio_hz,
            decim,
            resamp,
            tmp: Vec::with_capacity(4096),
            tmp2: Vec::with_capacity(2048),
            first_unix,
            n_out: 0,
            buf: Vec::with_capacity(n),
            slot,
            dec: SlotDecoder::new(p),
            slots_done: 0,
            last: SlotStats::default(),
            other_total: 0,
            refused_total: 0,
        }
    }

    pub fn slots_done(&self) -> usize {
        self.slots_done
    }

    pub fn last_slot(&self) -> SlotStats {
        self.last
    }

    pub fn memory_bytes(&self) -> usize {
        self.buf.capacity() * 8 + self.dec.memory_bytes() + (self.tmp.capacity() + self.tmp2.capacity()) * 8 + 4 * 257 * self.resamp.taps()
    }

    fn window_start(&self, slot: i64) -> i64 {
        ((slot as f64 + START_S - PRE_S - self.first_unix) * RATE).round() as i64
    }

    pub fn process(&mut self, x: &[Complex32], out: &mut Vec<WsprDecode>) {
        self.tmp.clear();
        self.decim.process(x, &mut self.tmp);
        self.tmp2.clear();
        self.resamp.process_iq(&self.tmp, &mut self.tmp2);
        let n = (WINDOW_S * RATE) as usize;
        let mut i = 0;
        while i < self.tmp2.len() {
            let ws = self.window_start(self.slot);
            let idx = self.n_out;
            if self.buf.is_empty() && idx > ws {
                // The window began before our first sample: zeros (up to the
                // second allowed), or the slot is skipped.
                let missing = (idx - ws) as usize;
                if missing as f64 > RATE * 1.0 {
                    self.slot += SLOT_S as i64;
                    continue;
                }
                self.buf.resize(missing, Complex32::new(0.0, 0.0));
            }
            if idx >= ws {
                self.buf.push(self.tmp2[i]);
                if self.buf.len() == n {
                    self.run_slot(out);
                }
            }
            self.n_out += 1;
            i += 1;
        }
    }

    /// Decodes the pending slot if its transmissions were received (to slot
    /// + 112 s); the rest of its window is zero.
    pub fn flush(&mut self, out: &mut Vec<WsprDecode>) {
        let need = ((PRE_S + 111.0) * RATE) as usize;
        if self.buf.len() >= need {
            self.buf.resize((WINDOW_S * RATE) as usize, Complex32::new(0.0, 0.0));
            self.run_slot(out);
        }
    }

    fn run_slot(&mut self, out: &mut Vec<WsprDecode>) {
        let first = out.len();
        self.last = self.dec.decode_slot(&self.buf, self.slot, out);
        for d in &mut out[first..] {
            d.freq_hz += self.centre_audio;
        }
        self.other_total += self.last.other as u64;
        self.refused_total += self.last.refused as u64;
        self.slots_done += 1;
        self.buf.clear();
        self.slot += SLOT_S as i64;
    }
}

#[cfg(test)]
mod tests {
    use super::super::{message_bits, symbols, TONE_HZ};
    use super::*;
    use std::f64::consts::PI;

    fn noise(n: usize, sigma: f64, seed: u64) -> Vec<Complex32> {
        let mut s = seed;
        let mut u = || {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            ((s >> 11) as f64 + 0.5) / (1u64 << 53) as f64
        };
        (0..n)
            .map(|_| {
                let r = (-2.0 * u().ln()).sqrt() * sigma;
                let a = 2.0 * PI * u();
                Complex32::new((r * a.cos()) as f32, (r * a.sin()) as f32)
            })
            .collect()
    }

    /// Adds a WSPR transmission (centre audio `audio`, slice centred 1500 Hz).
    fn add(buf: &mut [Complex32], rate: f64, t0: f64, audio: f64, amp: f64, drift_hz_min: f64, sy: &[u8; NSYM]) {
        let n = (NSYM as f64 * SYMBOL_S * rate) as usize;
        let i0 = (t0 * rate) as usize;
        let mut ph = 0.0f64;
        for i in 0..n {
            let t = i as f64 / rate;
            let k = ((t / SYMBOL_S) as usize).min(NSYM - 1);
            let f = audio - 1500.0 + (sy[k] as f64 - 1.5) * TONE_HZ + drift_hz_min / 60.0 * (t - n as f64 / rate / 2.0);
            if i0 + i < buf.len() {
                buf[i0 + i] += Complex32::new((amp * ph.cos()) as f32, (amp * ph.sin()) as f32);
            }
            ph += 2.0 * PI * f / rate;
        }
    }

    /// Round trip through the whole receiver at -24 dB, with drift and a
    /// time offset.
    #[test]
    fn round_trip_through_the_receiver() {
        let rate = 5000.0;
        let first_unix = 1_797_768_000.0 - 3.0;
        let n = (rate * 118.0) as usize;
        let mut buf = noise(n, (0.5f64).sqrt(), 3);
        let amp = |snr_db: f64| (10f64.powf(snr_db / 10.0) * 2500.0 / rate).sqrt();
        let msgs = [("K1ABC", "FN42", 37u8, 1450.0, -24.0, 0.0, 0.0), ("PA9XYZ", "IO91", 23, 1530.4, -24.0, 1.5, 0.8)];
        for &(c, l, p, f, s, drift, dt) in &msgs {
            add(&mut buf, rate, 3.0 + 1.0 + dt, f, amp(s), drift, &symbols(message_bits(c, l, p).unwrap()));
        }
        let mut rx = WsprReceiver::new(rate, first_unix, 1500.0);
        let mut out = Vec::new();
        for c in buf.chunks(4321) {
            rx.process(c, &mut out);
        }
        rx.flush(&mut out);
        assert_eq!(out.len(), 2, "{out:?}");
        for &(c, l, p, f, s, drift, dt) in &msgs {
            let d = out.iter().find(|d| d.call == c).unwrap_or_else(|| panic!("{c}: {out:?}"));
            assert_eq!((d.locator.as_str(), d.dbm), (l, p));
            assert!((d.freq_hz - f).abs() < 1.0, "{d:?}");
            assert!((d.dt_s - dt).abs() < 0.3, "{d:?}");
            assert!((d.drift_hz_min - drift).abs() < 0.6, "{d:?}");
            assert!((d.snr_db - s).abs() < 2.5, "{d:?}");
            assert_eq!(d.slot_unix, 1_797_768_000);
        }
    }

    #[test]
    fn noise_alone_decodes_nothing() {
        let rate = 5000.0;
        let buf = noise((rate * 125.0) as usize, 1.0, 11);
        let mut rx = WsprReceiver::new(rate, 1_797_768_000.0 - 2.0, 1500.0);
        let mut out = Vec::new();
        rx.process(&buf, &mut out);
        assert_eq!(rx.slots_done(), 1);
        assert!(out.is_empty(), "{out:?}");
    }

    #[test]
    fn bessel() {
        assert!((ln_i0(0.0)).abs() < 1e-9);
        assert!((ln_i0(1.0) - 1.266_065_9f64.ln()).abs() < 1e-5);
        assert!((ln_i0(5.0) - 27.239_871_8f64.ln()).abs() < 1e-5);
    }
}
