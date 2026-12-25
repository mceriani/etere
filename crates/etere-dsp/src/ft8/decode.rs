//! FT8 slot decoder on a narrow complex slice.
//!
//! The receiver buffers one window per 15 s slot (from `PRE_S` before the
//! slot start to the end of a transmission starting `DT_MAX_S` late) and
//! decodes it in one go when the window is complete:
//!
//! 1. spectrogram of one-symbol rectangular windows, zero-padded to half-tone
//!    bins, at half-symbol steps, over the searched audio range;
//! 2. candidates: sync score of the three Costas blocks (power on the Costas
//!    tone over the mean power of the 8 tones, all three blocks or the best
//!    adjacent pair) at every time step and half-tone, local maxima above a
//!    threshold, strongest first;
//! 3. per candidate: the window's spectrum (one FFT per slot) is cut around
//!    the candidate and brought back to the time domain at ~200 Hz (32
//!    samples per symbol); time (5 ms steps) and frequency (0.25 Hz steps)
//!    refined on the coherent per-symbol power of the 21 sync symbols;
//! 4. the 8 tone amplitudes of every symbol, bit likelihoods of the 58 data
//!    symbols through the Gray map (best tone with the bit at 1 against the
//!    best with it at 0, single symbols and coherent groups of 2 and 3
//!    symbols), belief propagation, CRC-14;
//! 5. accepted only with a valid CRC (and a non-zero message); the
//!    signal-to-noise ratio is measured on the decoded tones against the
//!    tone 4 places away, in 2500 Hz.

use super::ldpc::{self, BpDecoder};
use super::message::{self, HashBook, Unpacked};
use super::{data_symbol_pos, crc14, COSTAS, NN, ND, SLOT_S, START_S, SYMBOL_S, SYNC_POS, TONE_HZ};
use num_complex::Complex32;
use rustfft::{Fft, FftPlanner};
use std::f64::consts::PI;
use std::sync::Arc;
use std::time::Instant;

/// Window start before the slot start (s).
pub const PRE_S: f64 = 2.0;
/// Latest start searched relative to the nominal start (slot + 0.5 s), s.
pub const DT_MAX_S: f64 = 2.5;
/// Earliest start searched relative to the nominal start (s).
pub const DT_MIN_S: f64 = START_S - PRE_S;
/// Window length (s): up to the end of a transmission starting `DT_MAX_S` late.
pub const WINDOW_S: f64 = PRE_S + START_S + DT_MAX_S + NN as f64 * SYMBOL_S;
/// Fine frequency steps either side of the coarse frequency, and the step.
const DF_STEPS: i64 = 10;
const DF_STEP_HZ: f64 = 0.25;
/// Rate of the per-candidate baseband (Hz).
const BB_RATE: f64 = 200.0;
/// 10 log10(2500 Hz / 6.25 Hz): noise in one tone bin -> in 2500 Hz.
const SNR_REF_DB: f64 = 26.0206;

/// Tunable parameters (defaults are the measured choice).
#[derive(Clone, Debug)]
pub struct Params {
    /// Lowest and highest tone-0 audio frequency searched (Hz above the dial).
    pub f_lo_hz: f64,
    pub f_hi_hz: f64,
    /// Minimum sync score of a candidate (pure noise ~1, perfect 8).
    pub min_sync: f32,
    /// Most candidates tried per slot.
    pub max_candidates: usize,
    /// Belief-propagation iterations.
    pub ldpc_iters: usize,
    /// Scale of the normalised bit metrics into log-likelihood ratios.
    pub llr_scale: f32,
    /// Also try metrics over 2 and 3 coherent symbols (0 = no).
    pub multi_symbol: u8,
    /// Sync symbols (of 21) whose strongest tone must be the Costas tone.
    pub min_hard: usize,
    /// ... and for the metrics over 2 and 3 symbols.
    pub min_hard_multi: usize,
}

impl Default for Params {
    fn default() -> Self {
        Params { f_lo_hz: -400.0, f_hi_hz: 3400.0, min_sync: 1.4, max_candidates: 140, ldpc_iters: 30, llr_scale: 2.83, multi_symbol: 1, min_hard: 9, min_hard_multi: 9 }
    }
}

impl Params {
    pub fn set(&mut self, name: &str, v: f64) -> Result<(), String> {
        match name {
            "f_lo" => self.f_lo_hz = v,
            "f_hi" => self.f_hi_hz = v,
            "min_sync" => self.min_sync = v as f32,
            "max_candidates" => self.max_candidates = v as usize,
            "ldpc_iters" => self.ldpc_iters = v as usize,
            "llr_scale" => self.llr_scale = v as f32,
            "multi_symbol" => self.multi_symbol = v as u8,
            "min_hard" => self.min_hard = v as usize,
            "min_hard_multi" => self.min_hard_multi = v as usize,
            _ => return Err(format!("unknown parameter: {name}")),
        }
        Ok(())
    }
}

/// One decoded message.
#[derive(Clone, Debug)]
pub struct Ft8Decode {
    /// UTC start of the slot (unix seconds).
    pub slot_unix: i64,
    /// Signal-to-noise ratio in 2500 Hz (dB).
    pub snr_db: f64,
    /// Start relative to slot + 0.5 s (s).
    pub dt_s: f64,
    /// Tone-0 frequency above the dial (Hz).
    pub freq_hz: f64,
    pub payload: u128,
    pub message: Unpacked,
    /// Coarse sync score of the candidate.
    pub sync: f32,
    /// Belief-propagation iterations used.
    pub iterations: usize,
    /// Which metric decoded it (1, 2 or 3 symbols).
    pub metric: u8,
    /// Sync symbols (of 21) whose strongest tone was the Costas tone.
    pub hard_sync: usize,
}

/// Counters of the last decoded slot.
#[derive(Clone, Copy, Debug, Default)]
pub struct SlotStats {
    pub candidates: usize,
    /// Candidates that passed the sync check and went to the LDPC decoder.
    pub tried: usize,
    pub decoded: usize,
    /// Time (ms): spectrogram, candidate search, window FFT, cut-out and
    /// refinement, bit metrics and LDPC.
    pub ms: [f64; 5],
}

/// The per-slot decoder: buffers sized once, reused every slot.
struct SlotDecoder {
    rate: f64,
    centre_audio: f64,
    p: Params,
    nsym: usize,
    step: usize,
    nfft_s: usize,
    fft_s: Arc<dyn Fft<f32>>,
    spec_buf: Vec<Complex32>,
    spec_scratch: Vec<Complex32>,
    /// Spectrogram, `nsteps` rows of `ncols` half-tone power cells, each
    /// kept as the top 16 bits of its f32 (8-bit mantissa, 0.4 %).
    spec: Vec<u16>,
    /// Per sync block: the 7 sync rows summed per column (one time step).
    colsum: Vec<f32>,
    /// Scores of three consecutive time steps (for the local maxima).
    score: Vec<f32>,
    nsteps: usize,
    ncols: usize,
    /// FFT index of column 0 (signed, before wrap).
    k0: i64,
    /// Window FFT.
    n_win: usize,
    fft_win: Arc<dyn Fft<f32>>,
    win_scratch: Vec<Complex32>,
    /// Per-candidate baseband.
    m_bb: usize,
    rate_bb: f64,
    ifft_bb: Arc<dyn Fft<f32>>,
    bb: Vec<Complex32>,
    bb_scratch: Vec<Complex32>,
    bp: BpDecoder,
    tmpl: Vec<[[Complex32; 32]; 8]>,
}

struct Candidate {
    row: usize,
    col: usize,
    score: f32,
}

impl SlotDecoder {
    fn new(rate: f64, centre_audio: f64, p: Params) -> Self {
        let nsym = ((rate * SYMBOL_S).round() as usize) & !1;
        let step = nsym / 2;
        let nfft_s = 2 * nsym;
        let n_win = (WINDOW_S * rate).round() as usize;
        let nsteps = (n_win - nsym) / step + 1;
        let df_s = rate / nfft_s as f64;
        let k0 = ((p.f_lo_hz - centre_audio) / df_s).round() as i64;
        let ncols = ((p.f_hi_hz - p.f_lo_hz) / df_s).ceil() as usize + 16;
        let m_bb = (n_win as f64 * BB_RATE / rate).round() as usize;
        let rate_bb = m_bb as f64 * rate / n_win as f64;
        let mut planner = FftPlanner::<f32>::new();
        let fft_s = planner.plan_fft_forward(nfft_s);
        let fft_win = planner.plan_fft_forward(n_win);
        let ifft_bb = planner.plan_fft_inverse(m_bb);
        let spec_scratch = vec![Complex32::new(0.0, 0.0); fft_s.get_inplace_scratch_len()];
        let win_scratch = vec![Complex32::new(0.0, 0.0); fft_win.get_inplace_scratch_len()];
        let bb_scratch = vec![Complex32::new(0.0, 0.0); ifft_bb.get_inplace_scratch_len()];
        SlotDecoder {
            rate,
            centre_audio,
            p,
            nsym,
            step,
            nfft_s,
            fft_s,
            spec_buf: vec![Complex32::new(0.0, 0.0); nfft_s],
            spec_scratch,
            spec: vec![0; nsteps * ncols],
            colsum: vec![0.0; 3 * ncols],
            score: vec![0.0; 3 * ncols],
            nsteps,
            ncols,
            k0,
            n_win,
            fft_win,
            win_scratch,
            m_bb,
            rate_bb,
            ifft_bb,
            bb: vec![Complex32::new(0.0, 0.0); m_bb],
            bb_scratch,
            bp: BpDecoder::default(),
            tmpl: Self::make_templates(rate_bb),
        }
    }

    fn memory_bytes(&self) -> usize {
        let c = std::mem::size_of::<Complex32>();
        (self.spec_buf.capacity() + self.spec_scratch.capacity() + self.win_scratch.capacity() + self.bb.capacity() + self.bb_scratch.capacity()) * c
            + self.spec.capacity() * 2
            + (self.colsum.capacity() + self.score.capacity()) * 4
            // FFT plans: roughly one twiddle per point.
            + (self.nfft_s + self.n_win + self.m_bb) * c
            + std::mem::size_of::<BpDecoder>()
            + self.tmpl.capacity() * std::mem::size_of::<[[Complex32; 32]; 8]>()
    }

    fn col_audio(&self, col: f64) -> f64 {
        (self.k0 as f64 + col) * self.rate / self.nfft_s as f64 + self.centre_audio
    }

    fn spectrogram(&mut self, win: &[Complex32]) {
        let ncols = self.ncols;
        for r in 0..self.nsteps {
            let s0 = r * self.step;
            self.spec_buf[..self.nsym].copy_from_slice(&win[s0..s0 + self.nsym]);
            for v in &mut self.spec_buf[self.nsym..] {
                *v = Complex32::new(0.0, 0.0);
            }
            self.fft_s.process_with_scratch(&mut self.spec_buf, &mut self.spec_scratch);
            let row = &mut self.spec[r * ncols..(r + 1) * ncols];
            for (c, v) in row.iter_mut().enumerate() {
                let k = (self.k0 + c as i64).rem_euclid(self.nfft_s as i64) as usize;
                *v = (self.spec_buf[k].norm_sqr().to_bits() >> 16) as u16;
            }
        }
    }

    #[inline]
    fn cell(&self, r: usize, c: usize) -> f32 {
        f32::from_bits((self.spec[r * self.ncols + c] as u32) << 16)
    }

    /// Sync scores of time step `j` into score row `slot` (of 3).
    fn score_row(&mut self, j: usize, slot: usize, eps: f32) {
        let ncols = self.ncols;
        let cols = ncols - 16;
        for (b, &pos) in SYNC_POS.iter().enumerate() {
            let cs = b * ncols;
            for c in 0..ncols {
                let mut acc = 0.0;
                for s in 0..7 {
                    acc += self.cell(j + 2 * (pos + s), c);
                }
                self.colsum[cs + c] = acc;
            }
        }
        for c in 0..cols {
            let mut sig = [0f32; 3];
            let mut all = [0f32; 3];
            for (b, &pos) in SYNC_POS.iter().enumerate() {
                let cs = &self.colsum[b * ncols + c..b * ncols + c + 15];
                all[b] = cs[0] + cs[2] + cs[4] + cs[6] + cs[8] + cs[10] + cs[12] + cs[14];
                for (s, &ct) in COSTAS.iter().enumerate() {
                    sig[b] += self.cell(j + 2 * (pos + s), c + 2 * ct);
                }
            }
            let ratio = |a: f32, t: f32| a / (t / 8.0 + eps);
            let s3 = ratio(sig[0] + sig[1] + sig[2], all[0] + all[1] + all[2]);
            let s01 = ratio(sig[0] + sig[1], all[0] + all[1]);
            let s12 = ratio(sig[1] + sig[2], all[1] + all[2]);
            self.score[slot * ncols + c] = s3.max(s01).max(s12);
        }
    }

    fn candidates(&mut self) -> Vec<Candidate> {
        let ncols = self.ncols;
        let rows = self.nsteps.saturating_sub(2 * (NN - 1));
        let cols = ncols - 16;
        let n = self.spec.len().max(1);
        let mean_power = (0..self.nsteps).flat_map(|r| (0..ncols).map(move |c| (r, c))).map(|(r, c)| self.cell(r, c) as f64).sum::<f64>() / n as f64;
        let eps = (mean_power * 1e-3) as f32;
        let mut out = Vec::new();
        if rows == 0 {
            return out;
        }
        // Rolling rows: score of j-1, j, j+1 in slots (j+2)%3, j%3, (j+1)%3.
        self.score_row(0, 0, eps);
        for j in 0..rows {
            if j + 1 < rows {
                self.score_row(j + 1, (j + 1) % 3, eps);
            }
            let cur = (j % 3) * ncols;
            for c in 0..cols {
                let s = self.score[cur + c];
                if s < self.p.min_sync {
                    continue;
                }
                let mut is_max = true;
                'n: for dj in -1i64..=1 {
                    let jj = j as i64 + dj;
                    if jj < 0 || jj >= rows as i64 {
                        continue;
                    }
                    let base = (jj as usize % 3) * ncols;
                    for dc in -2i64..=2 {
                        if dj == 0 && dc == 0 {
                            continue;
                        }
                        let cc = c as i64 + dc;
                        if cc < 0 || cc >= cols as i64 {
                            continue;
                        }
                        let o = self.score[base + cc as usize];
                        if o > s || (o == s && (dj, dc) < (0, 0)) {
                            is_max = false;
                            break 'n;
                        }
                    }
                }
                if is_max {
                    out.push(Candidate { row: j, col: c, score: s });
                }
            }
        }
        out.sort_by(|a, b| b.score.total_cmp(&a.score));
        out.truncate(self.p.max_candidates);
        out
    }

    /// Cuts the window spectrum around audio frequency `audio` into the
    /// baseband buffer (tone 0 near 0 Hz); returns the exact frequency of
    /// baseband 0 Hz.
    fn extract(&mut self, spectrum: &[Complex32], audio: f64) -> f64 {
        let df = self.rate / self.n_win as f64;
        let i0 = ((audio - self.centre_audio) / df).round() as i64;
        let q1 = (25.0 / df).round() as i64;
        let q2 = (75.0 / df).round() as i64;
        let qt = (6.0 / df).round().max(1.0) as i64;
        for v in self.bb.iter_mut() {
            *v = Complex32::new(0.0, 0.0);
        }
        let scale = 1.0 / self.n_win as f32;
        let m = self.m_bb as i64;
        for q in -q1..=q2 {
            let w = if q < -q1 + qt {
                0.5 * (1.0 - (PI * (q + q1) as f64 / qt as f64).cos())
            } else if q > q2 - qt {
                0.5 * (1.0 - (PI * (q2 - q) as f64 / qt as f64).cos())
            } else {
                1.0
            } as f32;
            let k = (i0 + q).rem_euclid(self.n_win as i64) as usize;
            self.bb[q.rem_euclid(m) as usize] = spectrum[k] * (w * scale);
        }
        self.ifft_bb.process_with_scratch(&mut self.bb, &mut self.bb_scratch);
        i0 as f64 * df + self.centre_audio
    }

    /// Tone templates for every fine frequency step (index 0 = -DF_STEPS).
    fn make_templates(rate_bb: f64) -> Vec<[[Complex32; 32]; 8]> {
        let n = ((rate_bb * SYMBOL_S).round() as usize).min(32);
        (-DF_STEPS..=DF_STEPS)
            .map(|i| {
                let df = i as f64 * DF_STEP_HZ;
                let mut t = [[Complex32::new(0.0, 0.0); 32]; 8];
                for (k, row) in t.iter_mut().enumerate() {
                    for (j, v) in row.iter_mut().enumerate().take(n) {
                        let ph = -2.0 * PI * (k as f64 * TONE_HZ + df) * j as f64 / rate_bb;
                        *v = Complex32::new(ph.cos() as f32, ph.sin() as f32);
                    }
                }
                t
            })
            .collect()
    }

    fn nsps_bb(&self) -> usize {
        ((self.rate_bb * SYMBOL_S).round() as usize).min(32)
    }

    fn sym_start(&self, n0: i64, s: usize) -> i64 {
        n0 + (s as f64 * SYMBOL_S * self.rate_bb).round() as i64
    }

    fn tone_amp(&self, n: i64, tmpl: &[Complex32; 32]) -> Complex32 {
        let ns = self.nsps_bb();
        if n < 0 || n as usize + ns > self.m_bb {
            return Complex32::new(0.0, 0.0);
        }
        let x = &self.bb[n as usize..n as usize + ns];
        let mut acc = Complex32::new(0.0, 0.0);
        for (a, b) in x.iter().zip(tmpl.iter()) {
            acc += a * b;
        }
        acc
    }

    fn sync_power(&self, n0: i64, t: &[[Complex32; 32]; 8]) -> f32 {
        let mut s = 0.0;
        for &pos in &SYNC_POS {
            for (k, &ct) in COSTAS.iter().enumerate() {
                s += self.tone_amp(self.sym_start(n0, pos + k), &t[ct]).norm_sqr();
            }
        }
        s
    }

    /// Fine time and fine-frequency index of a candidate on the baseband.
    fn refine(&self, n_coarse: i64) -> (i64, usize) {
        let mid = DF_STEPS as usize;
        let mut best = (f32::MIN, n_coarse);
        for n in n_coarse - 12..=n_coarse + 12 {
            let s = self.sync_power(n, &self.tmpl[mid]);
            if s > best.0 {
                best = (s, n);
            }
        }
        let n1 = best.1;
        let mut bestf = (f32::MIN, mid);
        for (i, t) in self.tmpl.iter().enumerate() {
            let s = self.sync_power(n1, t);
            if s > bestf.0 {
                bestf = (s, i);
            }
        }
        let t = &self.tmpl[bestf.1];
        let mut bestn = (f32::MIN, n1);
        for n in n1 - 3..=n1 + 3 {
            let s = self.sync_power(n, t);
            if s > bestn.0 {
                bestn = (s, n);
            }
        }
        (bestn.1, bestf.1)
    }

    fn decode_slot(&mut self, win: &mut [Complex32], slot_unix: i64, book: &mut HashBook, out: &mut Vec<Ft8Decode>) -> SlotStats {
        debug_assert_eq!(win.len(), self.n_win);
        let t0 = Instant::now();
        self.spectrogram(win);
        let t1 = Instant::now();
        let cands = self.candidates();
        let t2 = Instant::now();
        self.fft_win.process_with_scratch(win, &mut self.win_scratch);
        let t3 = Instant::now();
        let (mut t_refine, mut t_bp, mut tried) = (0.0, 0.0, 0usize);
        let spectrum: &[Complex32] = win;
        let mut found: Vec<(u128, f64, f64)> = Vec::new();
        let first_out = out.len();
        for cand in &cands {
            let audio = self.col_audio(cand.col as f64);
            let t_coarse = (cand.row * self.step) as f64 / self.rate;
            if found.iter().any(|&(_, f, t)| (f - audio).abs() < 4.0 && (t - t_coarse).abs() < 0.2) {
                continue;
            }
            let tc = Instant::now();
            let f_bb0 = self.extract(spectrum, audio);
            let n_coarse = (t_coarse * self.rate_bb).round() as i64;
            let (n0, fi) = self.refine(n_coarse);
            let dfine = (fi as i64 - DF_STEPS) as f64 * DF_STEP_HZ;
            let t = &self.tmpl[fi];
            // Tone amplitudes of all 79 symbols.
            // Each symbol's templates start at phase 0: the residual
            // frequency `dfine` advances the phase from symbol to symbol,
            // removed here so that consecutive symbols add coherently.
            let mut z = [[Complex32::new(0.0, 0.0); 8]; NN];
            for (s, zs) in z.iter_mut().enumerate() {
                let n = self.sym_start(n0, s);
                let ph = -2.0 * PI * dfine * (n - n0) as f64 / self.rate_bb;
                let rot = Complex32::new(ph.cos() as f32, ph.sin() as f32);
                for (k, v) in zs.iter_mut().enumerate() {
                    *v = self.tone_amp(n, &t[k]) * rot;
                }
            }
            // Sync symbols whose strongest tone is the Costas tone (chance
            // level 21/8): candidates below `min_hard` are not decoded.
            let hard = SYNC_POS
                .iter()
                .flat_map(|&p| COSTAS.iter().enumerate().map(move |(k, &c)| (p + k, c)))
                .filter(|&(s, c)| {
                    let zs = &z[s];
                    let pc = zs[c].norm_sqr();
                    zs.iter().all(|v| v.norm_sqr() <= pc)
                })
                .count();
            t_refine += tc.elapsed().as_secs_f64();
            if hard < self.p.min_hard {
                continue;
            }
            tried += 1;
            let tc = Instant::now();
            let metrics = if self.p.multi_symbol > 0 && hard >= self.p.min_hard_multi { 3 } else { 1 };
            let mut decoded = None;
            for metric in 1..=metrics {
                let llr = bit_metrics(&z, metric, self.p.llr_scale);
                if let Some((cw, it)) = self.bp.decode(&llr, self.p.ldpc_iters) {
                    let a91 = ldpc::systematic(&cw);
                    let payload = a91 >> 14;
                    if payload != 0 && crc14(payload) == (a91 & 0x3FFF) as u16 {
                        decoded = Some((cw, payload, it, metric));
                        break;
                    }
                }
            }
            t_bp += tc.elapsed().as_secs_f64();
            let Some((cw, payload, iterations, metric)) = decoded else { continue };
            let start = n0 as f64 / self.rate_bb;
            let freq = f_bb0 + dfine;
            found.push((payload, audio, t_coarse));
            if out[first_out..].iter().any(|d| d.payload == payload) {
                continue;
            }
            let tones = super::tones_of_codeword(&cw);
            let (mut ps, mut pn) = (0.0f64, 0.0f64);
            for (s, zs) in z.iter().enumerate() {
                let k = tones[s] as usize;
                ps += zs[k].norm_sqr() as f64;
                pn += zs[(k + 4) % 8].norm_sqr() as f64;
            }
            let ratio = (ps / pn.max(1e-30) - 1.0).max(1e-3);
            let snr_db = (10.0 * ratio.log10() - SNR_REF_DB).max(-30.0);
            let msg = message::unpack(payload, book);
            out.push(Ft8Decode {
                slot_unix,
                snr_db,
                dt_s: start - PRE_S - START_S,
                freq_hz: freq,
                payload,
                message: msg,
                sync: cand.score,
                iterations,
                metric,
                hard_sync: hard,
            });
        }
        SlotStats {
            candidates: cands.len(),
            tried,
            decoded: out.len() - first_out,
            ms: [
                (t1 - t0).as_secs_f64() * 1e3,
                (t2 - t1).as_secs_f64() * 1e3,
                (t3 - t2).as_secs_f64() * 1e3,
                t_refine * 1e3,
                t_bp * 1e3,
            ],
        }
    }
}

/// Bit log-likelihood ratios (log P(0)/P(1), normalised) of the 174 code
/// bits from the tone amplitudes, with metrics over `nsym` coherent
/// symbols (1, 2 or 3).
fn bit_metrics(z: &[[Complex32; 8]; NN], nsym: u8, scale: f32) -> [f32; ldpc::N] {
    let mut m = [0f32; ldpc::N];
    let nsym = nsym.clamp(1, 3) as usize;
    let nbits = 3 * nsym;
    let ncomb = 1usize << nbits;
    let mut d = 0;
    while d < ND {
        // Groups never straddle the middle sync block.
        let group = nsym.min(if d < 29 { 29 - d } else { ND - d });
        let nb = 3 * group;
        let nc = 1usize << nb;
        let mut mags = [0f32; 512];
        for (c, mag) in mags.iter_mut().enumerate().take(nc.min(ncomb)) {
            let mut acc = Complex32::new(0.0, 0.0);
            for g in 0..group {
                let v = (c >> (3 * (group - 1 - g))) & 7;
                acc += z[data_symbol_pos(d + g)][super::GRAY[v] as usize];
            }
            *mag = acc.norm();
        }
        for b in 0..nb {
            let (mut m1, mut m0) = (f32::MIN, f32::MIN);
            for (c, &mag) in mags.iter().enumerate().take(nc) {
                if (c >> (nb - 1 - b)) & 1 == 1 {
                    m1 = m1.max(mag);
                } else {
                    m0 = m0.max(mag);
                }
            }
            m[3 * d + b] = m0 - m1;
        }
        d += group;
    }
    let rms = (m.iter().map(|x| x * x).sum::<f32>() / ldpc::N as f32).sqrt().max(1e-30);
    for v in m.iter_mut() {
        *v *= scale / rms;
    }
    m
}

/// Streaming receiver: slice samples in, decoded messages out at the end of
/// every slot window.
pub struct Ft8Receiver {
    rate: f64,
    first_unix: f64,
    dec: SlotDecoder,
    book: HashBook,
    buf: Vec<Complex32>,
    /// Samples of the current window that belong to the next one.
    carry: Vec<Complex32>,
    /// Global sample index of `buf[0]` (negative: zeros before the start).
    buf_start: i64,
    /// Global index of the next input sample.
    seen: i64,
    slot: i64,
    slots_done: usize,
    last: SlotStats,
}

impl Ft8Receiver {
    /// `rate`: slice rate (Hz, ~4-8 kHz); `first_unix`: UTC time of the
    /// first sample (unix s); `centre_audio_hz`: audio frequency (above the
    /// dial) of the slice's 0 Hz.
    pub fn new(rate: f64, first_unix: f64, centre_audio_hz: f64) -> Self {
        Self::with_params(rate, first_unix, centre_audio_hz, Params::default())
    }

    pub fn with_params(rate: f64, first_unix: f64, centre_audio_hz: f64, p: Params) -> Self {
        let dec = SlotDecoder::new(rate, centre_audio_hz, p);
        let slot = ((first_unix - START_S) / SLOT_S).ceil() as i64 * SLOT_S as i64;
        let mut r = Ft8Receiver {
            rate,
            first_unix,
            buf: Vec::with_capacity(dec.n_win),
            carry: Vec::with_capacity(((WINDOW_S - SLOT_S) * rate).ceil() as usize + 16),
            dec,
            book: HashBook::default(),
            buf_start: 0,
            seen: 0,
            slot,
            slots_done: 0,
            last: SlotStats::default(),
        };
        r.buf_start = r.window_start(slot);
        if r.buf_start < 0 {
            r.buf.resize((-r.buf_start) as usize, Complex32::new(0.0, 0.0));
        }
        r
    }

    fn window_start(&self, slot: i64) -> i64 {
        ((slot as f64 - PRE_S - self.first_unix) * self.rate).round() as i64
    }

    /// Slots decoded so far.
    pub fn slots_done(&self) -> usize {
        self.slots_done
    }

    pub fn last_slot(&self) -> SlotStats {
        self.last
    }

    /// Bytes held by the receiver (buffers, spectrogram, FFT scratch and an
    /// estimate of the FFT tables).
    pub fn memory_bytes(&self) -> usize {
        (self.buf.capacity() + self.carry.capacity()) * std::mem::size_of::<Complex32>() + self.dec.memory_bytes()
    }

    pub fn hash_book(&self) -> &HashBook {
        &self.book
    }

    pub fn process(&mut self, x: &[Complex32], out: &mut Vec<Ft8Decode>) {
        let mut x = x;
        // Skip input before the current window.
        let buf_end = self.buf_start + self.buf.len() as i64;
        if self.seen < buf_end {
            let skip = ((buf_end - self.seen) as usize).min(x.len());
            x = &x[skip..];
            self.seen += skip as i64;
        }
        while !x.is_empty() {
            let need = self.dec.n_win - self.buf.len();
            let take = need.min(x.len());
            self.buf.extend_from_slice(&x[..take]);
            x = &x[take..];
            self.seen += take as i64;
            if self.buf.len() == self.dec.n_win {
                self.run_slot(out);
                // Skip input before the next window if it starts later.
                let buf_end = self.buf_start + self.buf.len() as i64;
                if self.seen < buf_end {
                    let skip = ((buf_end - self.seen) as usize).min(x.len());
                    x = &x[skip..];
                    self.seen += skip as i64;
                }
            }
        }
    }

    /// Decodes the pending slot if at least 13.5 s of it (from its start)
    /// were received; the rest of its window is zero.
    pub fn flush(&mut self, out: &mut Vec<Ft8Decode>) {
        let covered_to = self.buf_start + self.buf.len() as i64;
        let need = self.window_start(self.slot) + ((PRE_S + 13.5) * self.rate).round() as i64;
        if covered_to >= need && !self.buf.is_empty() {
            self.buf.resize(self.dec.n_win, Complex32::new(0.0, 0.0));
            self.run_slot(out);
        }
    }

    fn run_slot(&mut self, out: &mut Vec<Ft8Decode>) {
        let next = self.slot + SLOT_S as i64;
        let next_start = self.window_start(next);
        let keep_from = (next_start - self.buf_start).max(0) as usize;
        self.carry.clear();
        if keep_from < self.buf.len() {
            self.carry.extend_from_slice(&self.buf[keep_from..]);
        }
        self.last = self.dec.decode_slot(&mut self.buf, self.slot, &mut self.book, out);
        self.slots_done += 1;
        self.buf.clear();
        self.buf.extend_from_slice(&self.carry);
        self.buf_start = next_start;
        self.slot = next;
    }
}
