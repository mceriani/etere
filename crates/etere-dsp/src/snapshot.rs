//! Identification of the emissions seen in one short wide-band snapshot
//! (raw i8 IQ, the hardware tuning of a scan chunk).
//!
//! Extraction: an FFT channelizer (overlap-save). The snapshot is cut into
//! overlapping blocks of N samples; each block's FFT is computed once and
//! shared by every target: for each target the M bins around it are
//! weighted by a low-pass response and inverse-transformed, giving the
//! target's complex baseband at `rate * M / N` (the classifier's wide rate,
//! ~500 kS/s). Cost per snapshot: one N-point FFT per block plus one
//! M-point inverse FFT per block and target, instead of a full-rate
//! filter per target (the quick classifier fed at 20 MS/s could not keep
//! up with the stream).
//!
//! Analysis per target: the quick classifier (fixed dwell, see
//! [`crate::classify`]) on the baseband, the 4FSK sync-word detector
//! ([`crate::fsk4`]) and, failing a sync word, its four-level test. The
//! result is one [`Snap`] per target. A narrow target in which the modem of
//! the 300 Bd telemetry is heard ([`crate::tlm300::Hint`]) counts as FM
//! modulation: its tones are no evidence of speech, nor a symbol rate.

use std::collections::HashMap;
use std::sync::Arc;
use std::time::Instant;

use num_complex::Complex32;
use rustfft::{Fft, FftPlanner};

use crate::classify::{Classification, Classifier, ClassifierState, SignalKind};
use crate::demod::Mode;
use crate::fir::{kaiser_taps, lowpass, FirStage};
use crate::fsk4::{Fsk4Detection, Fsk4Detector, FourLevel, System};
use crate::ident::{Ident, Snap, FOUR_LEVEL_FLAG};
use crate::speech::{SpeechEvidence, SpeechMeter, SpeechStats};
use crate::tlm300::Hint;

/// Bins per target (inverse FFT size).
const M: usize = 1024;
/// Targets extracted together (memory: one baseband each, ~1 MB at
/// 0.25 s; each further batch repeats the forward FFTs of the whole
/// buffer, so the scan's 12 targets go in one).
const BATCH: usize = 12;
/// Seconds analysed by the quick classifier (the snapshot must hold at
/// least this much after the filter start-up: the classifier ticks every
/// 33 ms and discards its first two, so 0.15 s needs 7 ticks, 0.23 s).
pub const CLASSIFY_S: f64 = 0.15;
/// Snapshot length the application should take, seconds.
pub const SNAPSHOT_S: f64 = 0.25;
/// Passband edge and stopband start of the extraction filter, Hz (the
/// classifier keeps +-0.4 of its wide rate).
const PASS_HZ: f64 = 200_000.0;
const STOP_HZ: f64 = 250_000.0;
/// Voice evidence on a narrow FM verdict: voice-band phase modulation over
/// its noise (dB), or a sub-audible tone line (dB). Below both the verdict
/// rests on a constant envelope alone, which digital FSK shares.
const FM_VOICE_PM_DB: f32 = 12.0;
const FM_TONE_DB: f32 = 18.0;
/// A symbol line this far above its surroundings (dB) on an otherwise
/// unrecognised signal makes it "digital" with that rate.
const SYMBOL_LINE_DB: f32 = 10.0;
/// Classifier confidence below which an analogue voice verdict counts as
/// "unknown".
const MIN_VOICE_CONFIDENCE: f32 = 0.5;
/// A bare line: carrier fraction, occupied width (Hz), voice-band envelope
/// and phase modulation over the noise (dB).
const CARRIER_FRACTION: f32 = 0.9;
const CARRIER_MAX_OCC_HZ: f32 = 500.0;
const CARRIER_MAX_MOD_DB: f32 = 6.0;

/// Audio rate of the speech analysis, Hz (the judge `parlato.py` works on
/// 48 kHz audio; at 16-24 kHz its verdict on borderline signals drifts,
/// measured at the checkpoint of 2026-12-07).
const SPEECH_AUDIO_HZ: f64 = 48_000.0;
/// Channel filter of the speech demodulation: stopband at this multiple of
/// the passband edge (the extraction filter's ratio, STOP_HZ / PASS_HZ),
/// 60 dB.
const SPEECH_STOP_RATIO: f64 = STOP_HZ / PASS_HZ;
const SPEECH_ATTEN_DB: f64 = 60.0;

/// One emission to identify.
#[derive(Clone, Debug, PartialEq)]
pub struct Target {
    pub id: u32,
    pub freq_hz: f64,
    pub width_hz: f64,
    /// Band plan: mode hint, channel width, plausible kinds.
    pub hint: Option<Mode>,
    pub channel_hz: f64,
    pub plausible: Vec<SignalKind>,
}

/// What the snapshot found for one target.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Outcome {
    pub id: u32,
    pub freq_hz: f64,
    pub snap: Snap,
    pub class: Option<Classification>,
    pub fsk: Option<Fsk4Detection>,
    pub four: Option<FourLevel>,
    /// Symbol line in the instantaneous frequency: (rate Hz, dB over its
    /// surroundings), see [`Snapshotter::fm_symbol_line`].
    pub fm_line: Option<(f64, f32)>,
    /// Speech evidence of the row after this snapshot (only for targets
    /// that would otherwise be voice), and the time spent on it
    /// (demodulation and analysis), ms.
    pub speech: Option<SpeechStats>,
    pub speech_ms: f32,
    /// TETRA synchronisation check (only on candidates, see
    /// `Snapshotter::tetra_check`) and its time, ms.
    pub tetra: Option<crate::tetra::PieceVerdict>,
    pub tetra_ms: f32,
    /// The 300 Bd telemetry modem heard in the snapshot (narrow targets with
    /// a signal other than a carrier and no sure sync word), and the time
    /// spent looking for it, ms.
    pub tlm_hint: Hint,
    pub tlm_ms: f32,
}

/// Rate the DMR decoder is fed at for the privacy reading, Hz (about).
const DMR_DECODE_HZ: f64 = 50_000.0;
/// Decimation before the frequency-line analysis, its FFT size, and the
/// symbol rates looked for, Hz.
const LINE_DECIM: usize = 5;
const LINE_FFT: usize = 4096;
const LINE_MIN_HZ: f64 = 1_500.0;
/// The symbol line must stand this far over every other bin of its
/// +-1.5 kHz surroundings (dB).
const LINE_ISOLATION_DB: f32 = 6.0;
const LINE_MAX_HZ: f64 = 20_000.0;
/// Widest emission the frequency-line analysis is run on, Hz.
const LINE_MAX_WIDTH_HZ: f64 = 60_000.0;
/// TETRA (ETSI EN 300 392-2, clause 5: pi/4-DQPSK at 18 ksymbols/s on a
/// 25 kHz raster): a symbol line within this fraction of
/// [`crate::classify::TETRA_SYMBOL_RATE`] on an emission this wide.
const TETRA_RATE_TOLERANCE: f64 = 0.01;
const TETRA_MIN_WIDTH_HZ: f64 = 15_000.0;
const TETRA_MAX_WIDTH_HZ: f64 = 30_000.0;
/// Lowest rate the TETRA recogniser is fed at (4 samples per symbol).
const TETRA_WORK_RATE: f64 = crate::tetra::MIN_SPS * crate::tetra::SYMBOL_RATE;

/// Channelizer and analysers for one input rate. Construct once (FFT plans
/// and filter), reuse for every snapshot.
pub struct Snapshotter {
    rate: f64,
    /// Output rate (the classifier's wide rate) and decimation N/M.
    out_rate: f64,
    d: usize,
    n: usize,
    /// Overlap (input samples) and hop.
    overlap: usize,
    hop: usize,
    fwd: Arc<dyn Fft<f32>>,
    inv: Arc<dyn Fft<f32>>,
    /// Filter response on the M bins around 0 (index m <-> bin m - M/2).
    h: Vec<Complex32>,
    block: Vec<Complex32>,
    scratch: Vec<Complex32>,
    small: Vec<Complex32>,
    outs: Vec<Vec<Complex32>>,
    fsk: Fsk4Detector,
    line_fft: Arc<dyn Fft<f32>>,
    /// Speech analysis: decimation to the audio rate (two stages), the
    /// meter and the evidence per target id.
    speech_d1: usize,
    speech_d2: usize,
    speech_meter: SpeechMeter,
    speech_rows: HashMap<u32, SpeechEvidence>,
    /// The current analysis is of a look just judged present (see
    /// [`Snapshotter::analyse_present`]).
    proven: bool,
}

impl Snapshotter {
    pub fn new(rate: u32) -> Self {
        let rate = rate as f64;
        // The classifier's wide rate at this input rate (its DDC decimates
        // by an integer d1 * 4).
        let wide = Classifier::quick(rate as u32, 0.0, None, CLASSIFY_S).wide_rate();
        let d = ((rate / wide).round() as usize).max(1);
        let n = M * d;
        let out_rate = rate / d as f64;
        let taps = kaiser_taps(60.0, (STOP_HZ - PASS_HZ) / rate);
        let proto = lowpass((PASS_HZ + STOP_HZ) / 2.0 / rate, taps, 60.0);
        let overlap = (proto.len() - 1).div_ceil(d) * d;
        assert!(overlap < n / 2, "extraction filter too long for the block");
        let hop = n - overlap;
        let mut planner = FftPlanner::new();
        let fwd = planner.plan_fft_forward(n);
        let inv = planner.plan_fft_inverse(M);
        let mut buf: Vec<Complex32> = vec![Complex32::new(0.0, 0.0); n];
        for (b, &v) in buf.iter_mut().zip(&proto) {
            *b = Complex32::new(v, 0.0);
        }
        fwd.process(&mut buf);
        let h: Vec<Complex32> = (0..M).map(|m| buf[(m as isize - (M / 2) as isize).rem_euclid(n as isize) as usize]).collect();
        let scratch_len = fwd.get_inplace_scratch_len().max(inv.get_inplace_scratch_len());
        let (speech_d1, speech_d2) = speech_decimation(out_rate);
        let speech_meter = SpeechMeter::new(out_rate / (speech_d1 * speech_d2) as f64);
        Snapshotter {
            rate,
            out_rate,
            d,
            n,
            overlap,
            hop,
            fwd,
            inv,
            h,
            block: vec![Complex32::new(0.0, 0.0); n],
            scratch: vec![Complex32::new(0.0, 0.0); scratch_len],
            small: vec![Complex32::new(0.0, 0.0); M],
            outs: Vec::new(),
            fsk: Fsk4Detector::new(out_rate),
            line_fft: FftPlanner::new().plan_fft_forward(LINE_FFT),
            speech_d1,
            speech_d2,
            speech_meter,
            speech_rows: HashMap::new(),
            proven: false,
        }
    }

    /// Keeps the speech evidence only of the rows `keep` accepts (the
    /// application drops rows that left its log).
    pub fn retain_speech(&mut self, keep: impl Fn(u32) -> bool) {
        self.speech_rows.retain(|&id, _| keep(id));
    }

    /// Rows with speech evidence held.
    pub fn speech_rows(&self) -> usize {
        self.speech_rows.len()
    }

    /// Moves the speech evidence to another snapshotter (a new input rate).
    pub fn take_speech_from(&mut self, other: &mut Snapshotter) {
        self.speech_rows = std::mem::take(&mut other.speech_rows);
    }

    /// Audio rate of the speech analysis, Hz.
    pub fn speech_rate(&self) -> f64 {
        self.speech_meter.rate()
    }

    /// The target's demodulated audio for the speech analysis: channel
    /// filter (passband the larger of channel and measured width, two
    /// decimating stages), then FM discriminator or envelope. Filter
    /// start-up removed.
    pub fn speech_audio(&self, x: &[Complex32], t: &Target, am: bool) -> Vec<f32> {
        let r0 = self.out_rate;
        let r1 = r0 / self.speech_d1 as f64;
        let ra = r1 / self.speech_d2 as f64;
        let cut = (0.5 * t.channel_hz.max(t.width_hz)).min(0.5 * ra / SPEECH_STOP_RATIO);
        let stop = SPEECH_STOP_RATIO * cut;
        let mut tmp: Vec<f32> = Vec::with_capacity(2 * x.len() / self.speech_d1 + 8);
        let mut skip1 = 0;
        if self.speech_d1 > 1 {
            // Aliases fold no nearer than r1 - stop: outside the band kept.
            let mut f1 = FirStage::new(self.speech_d1, 4096);
            f1.set_real_taps(&lowpass(0.5 * r1 / r0, kaiser_taps(SPEECH_ATTEN_DB, (r1 - 2.0 * stop) / r0), SPEECH_ATTEN_DB));
            f1.process_complex(x, &mut tmp);
            skip1 = f1.taps() / self.speech_d1 + 1;
        } else {
            tmp.extend(x.iter().flat_map(|z| [z.re, z.im]));
        }
        let mut f2 = FirStage::new(self.speech_d2, 4096);
        f2.set_real_taps(&lowpass(0.5 * (cut + stop) / r1, kaiser_taps(SPEECH_ATTEN_DB, (stop - cut) / r1), SPEECH_ATTEN_DB));
        let mut y: Vec<f32> = Vec::with_capacity(tmp.len() / self.speech_d2 + 8);
        let start = (2 * skip1).min(tmp.len());
        f2.process_f32(&tmp[start..], &mut y);
        let skip = (f2.taps() / self.speech_d2 + 1).min(y.len() / 2);
        let z: Vec<Complex32> = y.as_chunks::<2>().0.iter().skip(skip).map(|p| Complex32::new(p[0], p[1])).collect();
        if am {
            z.iter().map(|v| v.norm()).collect()
        } else {
            z.windows(2).map(|w| (w[1] * w[0].conj()).arg()).collect()
        }
    }

    /// Voice only with measured speech (see the module documentation):
    /// a voice FM / AM result becomes modulation FM / AM until the row's
    /// evidence says speech.
    fn speech_rule(&mut self, x: &[Complex32], t: &Target, s: Snap) -> (Snap, Option<SpeechStats>, f32) {
        let am = match s.ident {
            Ident::VoiceFm => false,
            Ident::VoiceAm => true,
            _ => return (s, None, 0.0),
        };
        let t0 = Instant::now();
        let mut ev = self.speech_rows.remove(&t.id).unwrap_or_default();
        if !ev.finished() {
            let audio = self.speech_audio(x, t, am);
            self.speech_meter.analyse(&audio, &mut ev);
        }
        let out = speech_snap(s, &ev);
        let st = ev.stats();
        self.speech_rows.insert(t.id, ev);
        (out, Some(st), (t0.elapsed().as_secs_f64() * 1e3) as f32)
    }

    /// TETRA only with its synchronisation (ETSI EN 300 392-2 training
    /// sequences, see [`crate::tetra`]): candidates are rows 15-30 kHz wide
    /// that the heuristics call TETRA, digital or unknown. The row's
    /// baseband is decimated to >= 72 kS/s and given to
    /// [`crate::tetra::analyse_piece`]. Recognised: TETRA, confidence 100,
    /// `extra` = [`crate::tetra::network_code`] of the identity decoded from
    /// a BSCH with an exact CRC (0 if none). A heuristic TETRA verdict the
    /// synchronisation does not confirm becomes generic digital (the
    /// symbol rate it carried is kept).
    fn tetra_check(&mut self, x: &[Complex32], t: &Target, s: Snap) -> (Snap, Option<crate::tetra::PieceVerdict>, f32) {
        let candidate = (TETRA_MIN_WIDTH_HZ..=TETRA_MAX_WIDTH_HZ).contains(&t.width_hz) && matches!(s.ident, Ident::Tetra | Ident::Digital | Ident::Unknown);
        let fallback = |s: Snap| if s.ident == Ident::Tetra { Snap { ident: Ident::Digital, ..s } } else { s };
        if !candidate {
            return (fallback(s), None, 0.0);
        }
        let t0 = Instant::now();
        let d = ((self.out_rate / TETRA_WORK_RATE).floor() as usize).max(1);
        let fs = self.out_rate / d as f64;
        let mut fir = FirStage::new(d, 4096);
        if d > 1 {
            // Passband +-(12.15 kHz + 3 kHz of carrier offset), stopband at
            // fs - pass (what folds back into the passband).
            let pass = 15_200.0;
            let tw = ((fs - 2.0 * pass) / self.out_rate).max(0.01);
            fir.set_real_taps(&lowpass(0.5 / d as f64, kaiser_taps(60.0, tw), 60.0));
        } else {
            fir.set_real_taps(&[1.0]);
        }
        let mut y: Vec<f32> = Vec::with_capacity(2 * x.len() / d + 8);
        fir.process_complex(x, &mut y);
        let skip = (fir.taps() / d + 1).min(y.len() / 2);
        let z: Vec<Complex32> = y.as_chunks::<2>().0[skip..].iter().map(|p| Complex32::new(p[0], p[1])).collect();
        let v = crate::tetra::analyse_piece(&z, fs);
        let out = if v.recognised {
            let extra = v.network.map_or(0, crate::tetra::network_code);
            Snap { ident: Ident::Tetra, confidence: 100, extra }
        } else {
            fallback(s)
        };
        (out, Some(v), (t0.elapsed().as_secs_f64() * 1e3) as f32)
    }

    pub fn input_rate(&self) -> f64 {
        self.rate
    }

    pub fn output_rate(&self) -> f64 {
        self.out_rate
    }

    /// Extracts the baseband of every target (offsets from the hardware
    /// centre `centre_hz`) from `iq`. Result in `self.outs[i]`.
    fn extract(&mut self, iq: &[i8], centre_hz: f64, targets: &[Target]) {
        let total = iq.len() / 2;
        let bin = self.rate / self.n as f64;
        let k0: Vec<isize> = targets.iter().map(|t| ((t.freq_hz - centre_hz) / bin).round() as isize).collect();
        let resid: Vec<f64> = targets.iter().zip(&k0).map(|(t, &k)| t.freq_hz - centre_hz - k as f64 * bin).collect();
        self.outs.resize_with(targets.len().max(self.outs.len()), Vec::new);
        let per_block = self.hop / self.d;
        let skip = self.overlap / self.d;
        let blocks = total.div_ceil(self.hop);
        for o in self.outs.iter_mut().take(targets.len()) {
            o.clear();
            o.reserve(blocks * per_block);
        }
        let scale = 1.0 / (128.0 * self.n as f32);
        let mut start: isize = -(self.overlap as isize);
        while start + (self.overlap as isize) < total as isize {
            for (j, b) in self.block.iter_mut().enumerate() {
                let i = start + j as isize;
                *b = if i >= 0 && (i as usize) < total {
                    let p = 2 * i as usize;
                    Complex32::new(iq[p] as f32 * scale, iq[p + 1] as f32 * scale)
                } else {
                    Complex32::new(0.0, 0.0)
                };
            }
            self.fwd.process_with_scratch(&mut self.block, &mut self.scratch);
            for (ti, &k) in k0.iter().enumerate() {
                for m in 0..M {
                    let src = (k + m as isize - (M / 2) as isize).rem_euclid(self.n as isize) as usize;
                    // Baseband index: bin offset m - M/2, stored modulo M.
                    let dst = (m + M / 2) % M;
                    self.small[dst] = self.block[src] * self.h[m];
                }
                self.inv.process_with_scratch(&mut self.small, &mut self.scratch);
                // Phase continuity of the integer-bin shift across blocks,
                // and the residual offset removed at the output rate.
                let ph0 = -2.0 * std::f64::consts::PI * (k as f64) * (start.rem_euclid(self.n as isize) as f64) / self.n as f64;
                let out = &mut self.outs[ti];
                let w = -2.0 * std::f64::consts::PI * resid[ti] / self.out_rate;
                for v in &self.small[skip..M] {
                    let gi = out.len() as f64;
                    let p = ph0 + w * gi;
                    let r = Complex32::new(p.cos() as f32, p.sin() as f32);
                    out.push(v * r);
                }
            }
            start += self.hop as isize;
        }
    }

    /// Identifies every target in `iq` (hardware centre `centre_hz`).
    /// Targets are extracted [`BATCH`] at a time (the basebands of a batch
    /// are held together).
    pub fn analyse(&mut self, iq: &[i8], centre_hz: f64, targets: &[Target]) -> Vec<Outcome> {
        let mut res = Vec::with_capacity(targets.len());
        for batch in targets.chunks(BATCH) {
            self.extract(iq, centre_hz, batch);
            for (i, t) in batch.iter().enumerate() {
                let x = std::mem::take(&mut self.outs[i]);
                let o = self.analyse_one(&x, t);
                self.outs[i] = x;
                res.push(o);
            }
        }
        res
    }

    /// Like [`Self::analyse`], for samples in which the emission was just
    /// proven present by a spectrum look taken from the same buffer (the
    /// scan's re-observation): a short transmission may sit anywhere in it,
    /// so a "no signal" verdict of the quick classifier (which judges only
    /// the first ~0.23 s) does not stop the sync-word search. On such a
    /// verdict only a known system read very confidently counts (DMR with
    /// its colour code, dPMR / NXDN at [`crate::ident::VERY_CONFIDENT`] or
    /// more); nothing else changes.
    pub fn analyse_present(&mut self, iq: &[i8], centre_hz: f64, targets: &[Target]) -> Vec<Outcome> {
        self.proven = true;
        let r = self.analyse(iq, centre_hz, targets);
        self.proven = false;
        r
    }

    /// The baseband of one target (output rate), for inspection tools.
    #[doc(hidden)]
    pub fn baseband(&mut self, iq: &[i8], centre_hz: f64, t: &Target) -> Vec<Complex32> {
        self.extract(iq, centre_hz, std::slice::from_ref(t));
        self.outs[0].clone()
    }

    /// Identifies a baseband already at [`Self::output_rate`], centred on
    /// the target (tests).
    #[doc(hidden)]
    pub fn analyse_baseband(&mut self, x: &[Complex32], t: &Target) -> Outcome {
        self.analyse_one(x, t)
    }

    fn analyse_one(&mut self, x: &[Complex32], t: &Target) -> Outcome {
        let mut cls = Classifier::quick(self.rate as u32, 0.0, t.hint, CLASSIFY_S);
        if t.channel_hz > 0.0 {
            cls.set_channel_width(t.channel_hz);
        }
        cls.set_plausible(&t.plausible);
        let class = match cls.push_wide_baseband(x) {
            ClassifierState::Done(c) => Some(c),
            _ => None,
        };
        // FSK analysis only where it can apply: narrow, constant envelope
        // possible (not AM/SSB/broadcast/TETRA).
        let narrow = t.width_hz <= 16_000.0;
        let fm_like = class.is_none_or(|c| !matches!(c.kind, SignalKind::Am | SignalKind::Usb | SignalKind::Lsb | SignalKind::Wfm | SignalKind::Tetra | SignalKind::NoSignal | SignalKind::Carrier));
        let silent = class.is_some_and(|c| c.kind == SignalKind::NoSignal);
        let (fsk, four) = if narrow && fm_like {
            let f = self.fsk.detect(x);
            let four = if f.is_none() { self.fsk.four_level() } else { None };
            (f, four)
        } else if narrow && silent && self.proven {
            (self.fsk.detect(x).filter(proven_system), None)
        } else {
            (None, None)
        };
        let fm_line = if fm_like && fsk.is_none() && four.is_none() && t.width_hz <= LINE_MAX_WIDTH_HZ && class.is_some_and(|c| c.kind != SignalKind::NoSignal) {
            self.fm_symbol_line(x, t.width_hz / 2.0)
        } else {
            None
        };
        // The modem of the 300 Bd telemetry: a snapshot cannot hold a whole
        // message, but what it hears is neither speech nor a symbol rate. A
        // sync word read with little confidence is as likely one of its tones;
        // the classifier takes some of them for AM.
        let weak_sync = fsk.as_ref().is_none_or(|f| to_snap(None, Some(f), None, None).confidence < crate::ident::VERY_CONFIDENT);
        let (mut tlm_hint, mut tlm_ms) = (Hint::None, 0.0);
        if narrow && weak_sync && (fm_like || class.is_some_and(|c| c.kind == SignalKind::Am)) {
            let t0 = Instant::now();
            tlm_hint = crate::tlm300::channel_hint(x, self.out_rate);
            tlm_ms = (t0.elapsed().as_secs_f64() * 1e3) as f32;
        }
        if tlm_hint != Hint::None {
            let snap = self.modulation_so_far(t.id, class.map_or(0, |c| pct(c.confidence)));
            return Outcome { id: t.id, freq_hz: t.freq_hz, snap, class, fsk, four, fm_line, speech: None, speech_ms: 0.0, tetra: None, tetra_ms: 0.0, tlm_hint, tlm_ms };
        }
        let mut snap = tetra_rule(to_snap(class.as_ref(), fsk.as_ref(), four.as_ref(), fm_line), t.width_hz);
        if snap.ident == Ident::Dmr {
            snap.extra |= self.dmr_privacy(x);
        }
        let (snap, tetra, tetra_ms) = self.tetra_check(x, t, snap);
        let (snap, speech, speech_ms) = self.speech_rule(x, t, snap);
        Outcome { id: t.id, freq_hz: t.freq_hz, snap, class, fsk, four, fm_line, speech, speech_ms, tetra, tetra_ms, tlm_hint, tlm_ms }
    }

    /// FM modulation, with the audio analysed for speech in the row's other
    /// snapshots.
    fn modulation_so_far(&self, id: u32, confidence: u8) -> Snap {
        let tenths = self.speech_rows.get(&id).map_or(0.0, |e| e.seconds() * 10.0);
        Snap { ident: Ident::ModulationFm, confidence, extra: tenths.floor().clamp(0.0, u16::MAX as f32) as u16 }
    }

    /// The DMR privacy declared in the snapshot: [`crate::ident::DMR_CLEAR_FLAG`]
    /// and/or [`crate::ident::DMR_ENCRYPTED_FLAG`] for every voice call LC
    /// (voice header, terminator, embedded LC) the DMR decoder read with a
    /// valid checksum, from its privacy service option; 0 when none was
    /// read (a decoding that fails declares nothing). Nothing protected is
    /// decoded: only the LC's option bit is looked at.
    fn dmr_privacy(&self, x: &[Complex32]) -> u16 {
        let d = ((self.out_rate / DMR_DECODE_HZ).round() as usize).max(1);
        let fs = self.out_rate / d as f64;
        let mut fir = FirStage::new(d, 4096);
        fir.set_real_taps(&lowpass(0.4 * fs / self.out_rate, kaiser_taps(60.0, 0.2 * fs / self.out_rate), 60.0));
        let mut tmp: Vec<f32> = Vec::with_capacity(2 * x.len() / d + 8);
        fir.process_complex(x, &mut tmp);
        let y: Vec<Complex32> = tmp.as_chunks::<2>().0.iter().map(|p| Complex32::new(p[0], p[1])).collect();
        let mut fe = crate::dmr::DmrFrontEnd::new(fs);
        let mut freq = Vec::with_capacity(y.len());
        fe.process(&y, &mut freq);
        let mut dec = crate::dmr::Dmr::new(fs);
        let mut ev = Vec::new();
        dec.process(&freq, &mut ev);
        dec.finish(&mut ev);
        let mut flags = 0;
        for e in &ev {
            if let crate::dmr::Event::Call(crate::dmr::CallInfo { lc: Some(lc), origin: Some(_), .. }) = &e.event {
                flags |= if lc.privacy() { crate::ident::DMR_ENCRYPTED_FLAG } else { crate::ident::DMR_CLEAR_FLAG };
            }
        }
        flags
    }

    /// Symbol rate of a constant-envelope digital emission (FSK, GMSK...):
    /// the line at the symbol rate in the spectrum of the squared
    /// instantaneous frequency (each symbol transition leaves the same
    /// mark). The emission (centred, half width `half_hz`) is filtered and
    /// decimated to ~100 kS/s first. Returns (rate, dB over the median of
    /// its +-1.5 kHz surroundings) when the line stands at least
    /// [`SYMBOL_LINE_DB`] out; speech FM and carriers have no such line.
    pub fn fm_symbol_line(&self, x: &[Complex32], half_hz: f64) -> Option<(f64, f32)> {
        let fs = self.out_rate / LINE_DECIM as f64;
        let cut = (1.25 * half_hz).clamp(6_000.0, 0.45 * fs);
        let tw = ((fs / 2.0 - cut).max(2_000.0)) / self.out_rate;
        let mut fir = FirStage::new(LINE_DECIM, 4096);
        fir.set_real_taps(&lowpass(cut / self.out_rate, kaiser_taps(60.0, tw), 60.0));
        let mut tmp: Vec<f32> = Vec::with_capacity(2 * x.len() / LINE_DECIM + 8);
        fir.process_complex(x, &mut tmp);
        let y: Vec<Complex32> = tmp.as_chunks::<2>().0.iter().map(|p| Complex32::new(p[0], p[1])).collect();
        let skip = (fir.taps() / LINE_DECIM + 1).min(y.len());
        let y = &y[skip..];
        if y.len() < 2 * LINE_FFT {
            return None;
        }
        let mut g: Vec<f32> = y.windows(2).map(|w| (w[1] * w[0].conj()).arg().powi(2)).collect();
        let mean = g.iter().sum::<f32>() / g.len() as f32;
        for v in &mut g {
            *v -= mean;
        }
        // Welch average, Hann window, half overlap.
        let win: Vec<f32> = (0..LINE_FFT).map(|i| (0.5 - 0.5 * (2.0 * std::f64::consts::PI * i as f64 / LINE_FFT as f64).cos()) as f32).collect();
        let mut acc = vec![0f32; LINE_FFT / 2];
        let mut buf = vec![Complex32::new(0.0, 0.0); LINE_FFT];
        let mut start = 0;
        while start + LINE_FFT <= g.len() {
            for (b, (v, w)) in buf.iter_mut().zip(g[start..start + LINE_FFT].iter().zip(&win)) {
                *b = Complex32::new(v * w, 0.0);
            }
            self.line_fft.process(&mut buf);
            for (a, b) in acc.iter_mut().zip(&buf) {
                *a += b.norm_sqr();
            }
            start += LINE_FFT / 2;
        }
        let bin = fs / LINE_FFT as f64;
        let lo = (LINE_MIN_HZ / bin).ceil() as usize;
        let hi = ((LINE_MAX_HZ.min(2.0 * half_hz.max(3_000.0))) / bin).floor() as usize;
        let hi = hi.min(acc.len() - 2);
        let around = (1_500.0 / bin) as usize;
        let mut best: Option<(usize, f32)> = None;
        let mut nb: Vec<f32> = Vec::with_capacity(2 * around);
        for k in lo..=hi {
            if acc[k] < acc[k - 1] || acc[k] < acc[k + 1] {
                continue;
            }
            nb.clear();
            let from = k.saturating_sub(around);
            for (j, &v) in acc.iter().enumerate().take((k + around + 1).min(acc.len())).skip(from) {
                if j.abs_diff(k) > 3 {
                    nb.push(v);
                }
            }
            if nb.is_empty() {
                continue;
            }
            nb.sort_by(|a, b| a.total_cmp(b));
            let med = nb[nb.len() / 2].max(1e-30);
            // A symbol line stands alone; voiced speech leaves a comb of
            // pitch harmonics of similar height.
            let top = nb[nb.len() - 1].max(1e-30);
            if 10.0 * (acc[k] / top).log10() < LINE_ISOLATION_DB {
                continue;
            }
            let db = 10.0 * (acc[k] / med).log10();
            if best.is_none_or(|b| db > b.1) {
                best = Some((k, db));
            }
        }
        let (k, db) = best?;
        if db < SYMBOL_LINE_DB {
            return None;
        }
        // Parabolic interpolation of the peak.
        let (a, b, c) = (acc[k - 1] as f64, acc[k] as f64, acc[k + 1] as f64);
        let den = a - 2.0 * b + c;
        let d = if den < 0.0 { (0.5 * (a - c) / den).clamp(-0.5, 0.5) } else { 0.0 };
        Some(((k as f64 + d) * bin, db))
    }
}

/// Decimations (stage 1, stage 2) from `rate` to about
/// [`SPEECH_AUDIO_HZ`]: the second stage, the narrow one, by at least 2
/// when the total allows it (the first, wide stage is then cheap).
fn speech_decimation(rate: f64) -> (usize, usize) {
    let d = ((rate / SPEECH_AUDIO_HZ).round() as usize).max(1);
    let d1 = (1..=d / 2).rev().find(|&k| d.is_multiple_of(k)).unwrap_or(1);
    (d1, d / d1)
}

/// The snapshot verdict with the row's speech evidence: voice FM / AM with
/// speech (confidence 100: measured), otherwise modulation FM / AM with
/// the audio analysed so far (tenths of a second, rounded down) in
/// `extra`. Other verdicts pass unchanged.
pub fn speech_snap(s: Snap, ev: &SpeechEvidence) -> Snap {
    let modulation = match s.ident {
        Ident::VoiceFm => Ident::ModulationFm,
        Ident::VoiceAm => Ident::ModulationAm,
        _ => return s,
    };
    if ev.is_speech() {
        Snap { ident: s.ident, confidence: 100, extra: 0 }
    } else {
        Snap { ident: modulation, confidence: s.confidence, extra: (ev.seconds() * 10.0).floor().clamp(0.0, u16::MAX as f32) as u16 }
    }
}

/// A generic digital verdict whose symbol line is TETRA's, on an emission
/// as wide as a TETRA carrier, is TETRA (the rate is kept in `extra`).
pub fn tetra_rule(s: Snap, width_hz: f64) -> Snap {
    let rate = (s.extra & !FOUR_LEVEL_FLAG) as f64;
    let tetra = s.ident == Ident::Digital
        && s.extra & FOUR_LEVEL_FLAG == 0
        && (rate - crate::classify::TETRA_SYMBOL_RATE).abs() <= TETRA_RATE_TOLERANCE * crate::classify::TETRA_SYMBOL_RATE
        && (TETRA_MIN_WIDTH_HZ..=TETRA_MAX_WIDTH_HZ).contains(&width_hz);
    if tetra {
        Snap { ident: Ident::Tetra, confidence: s.confidence.max(80), extra: s.extra }
    } else {
        s
    }
}

/// A sync-word detection that counts on a look proven present although
/// the quick classifier saw no signal: a known system read very
/// confidently (see [`to_snap`]: DMR with a colour code, dPMR with spaced
/// or repeated syncs, NXDN, P25).
fn proven_system(f: &Fsk4Detection) -> bool {
    match f.system {
        System::Dmr => f.colour_code.is_some(),
        System::Dpmr => f.spaced || f.syncs >= 2,
        System::Nxdn | System::P25 => true,
    }
}

fn pct(c: f32) -> u8 {
    (c.clamp(0.0, 1.0) * 100.0).round() as u8
}

/// The snapshot verdict from the analyses (see the module documentation).
pub fn to_snap(class: Option<&Classification>, fsk: Option<&Fsk4Detection>, four: Option<&FourLevel>, fm_line: Option<(f64, f32)>) -> Snap {
    if let Some(f) = fsk {
        let (ident, conf) = match f.system {
            System::Dmr => (Ident::Dmr, if f.spaced || f.colour_code.is_some() { 95 } else { 75 }),
            System::Dpmr => (Ident::Dpmr, if f.spaced || f.syncs >= 2 { 92 } else { 70 }),
            System::Nxdn => (Ident::Nxdn, 92),
            System::P25 => (Ident::P25, 95),
        };
        let voice = if f.voice { crate::ident::DMR_VOICE_FLAG } else { 0 };
        let extra = (f.colour_code.map_or(0, |c| c as u16 + 1)) | voice | (f.sync.code() as u16) << 8;
        return Snap { ident, confidence: conf, extra };
    }
    if let Some(f) = four {
        return Snap { ident: Ident::Digital, confidence: 80, extra: (f.symbol_rate.round() as u16) | FOUR_LEVEL_FLAG };
    }
    let Some(c) = class else { return Snap::default() };
    // A symbol line in the instantaneous frequency: digital, whatever the
    // voice-band phase modulation says (FSK has plenty of it).
    if let Some((r, _)) = fm_line.filter(|_| matches!(c.kind, SignalKind::Nfm | SignalKind::Unknown | SignalKind::Digital)) {
        return Snap { ident: Ident::Digital, confidence: 70, extra: r.round().clamp(1.0, 32_767.0) as u16 };
    }
    let conf = pct(c.confidence);
    let f = &c.features;
    // A symbol rate counts only on an emission at least half as wide.
    let rate = f.symbol_rate_hz.filter(|&r| f.symbol_line_db >= SYMBOL_LINE_DB && f.occupied_bw_hz >= 0.5 * r).map(|r| r.round().clamp(1.0, 32_767.0) as u16);
    // A bare line the classifier left undecided: all power in the line, a
    // few hundred hertz wide, no envelope or phase modulation in the voice
    // band.
    let bare_line = f.carrier_fraction >= CARRIER_FRACTION && f.occupied_bw_hz < CARRIER_MAX_OCC_HZ && f.pm_band_db < CARRIER_MAX_MOD_DB && f.am_band_db < CARRIER_MAX_MOD_DB && f.ampm_noise_db < FM_TONE_DB;
    if bare_line && matches!(c.kind, SignalKind::Unknown | SignalKind::Carrier) {
        return Snap { ident: Ident::Carrier, confidence: conf.max(70), extra: 0 };
    }
    // A voice verdict the classifier itself doubts is no evidence of voice.
    if c.kind.mode().is_some() && c.confidence < MIN_VOICE_CONFIDENCE {
        return Snap { ident: Ident::Unknown, confidence: conf, extra: 0 };
    }
    let ident = match c.kind {
        SignalKind::NoSignal => return Snap::default(),
        SignalKind::Nfm => {
            if c.features.pm_band_db >= FM_VOICE_PM_DB || c.features.ampm_noise_db >= FM_TONE_DB {
                Ident::VoiceFm
            } else if let Some(r) = rate {
                return Snap { ident: Ident::Digital, confidence: 60, extra: r };
            } else {
                Ident::Unknown
            }
        }
        SignalKind::Am => Ident::VoiceAm,
        SignalKind::Usb | SignalKind::Lsb => Ident::VoiceSsb,
        SignalKind::Wfm => Ident::BroadcastFm,
        SignalKind::Tetra => Ident::Tetra,
        SignalKind::Digital => return Snap { ident: Ident::Digital, confidence: conf, extra: rate.unwrap_or(0) },
        SignalKind::Carrier => Ident::Carrier,
        _ => {
            if let Some(r) = rate {
                return Snap { ident: Ident::Digital, confidence: 60, extra: r };
            }
            Ident::Unknown
        }
    };
    Snap { ident, confidence: conf, extra: 0 }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tetra::tests::{downlink_bits, modulate, Rng, ID};

    const FS: f64 = 20_000_000.0;
    const CENTRE: f64 = 390_000_000.0;

    /// 0.25 s of 20 MS/s i8 IQ: `x` (at FS, already offset) plus white
    /// noise of 20 counts RMS per component; `x` scaled by `gain`.
    fn wideband(x: &[Complex32], gain: f32, rng: &mut Rng) -> Vec<i8> {
        let n = (SNAPSHOT_S * FS) as usize;
        let mut out = Vec::with_capacity(2 * n);
        for i in 0..n {
            let v = x.get(i).copied().unwrap_or_default() * gain;
            let q = |a: f32, g: f64| (a as f64 + 20.0 * g).round().clamp(-127.0, 127.0) as i8;
            out.push(q(v.re, rng.gauss()));
            out.push(q(v.im, rng.gauss()));
        }
        out
    }

    fn target(off: f64, width: f64) -> Target {
        Target { id: 1, freq_hz: CENTRE + off, width_hz: width, hint: Some(Mode::Nfm), channel_hz: 25_000.0, plausible: Vec::new() }
    }

    #[test]
    fn tetra_in_wideband_snapshot_is_recognised_with_identity() {
        let mut rng = Rng(2024);
        let off = 2_150_000.0;
        let bits = downlink_bits(20, &mut rng);
        // In-band S/N 30 dB of the clean modulator; the wideband noise
        // added below sets the real S/N (about 20 dB in 25 kHz).
        let x = modulate(&bits, FS, off, 60.0, &mut rng);
        let p: f32 = x.iter().map(|v| v.norm_sqr()).sum::<f32>() / x.len() as f32;
        // Noise in 25 kHz: 2 * 400 * 25e3 / FS counts^2; signal 20 dB over it.
        let want = 2.0 * 400.0 * 25_000.0 / FS * 100.0;
        let gain = (want / p as f64).sqrt() as f32;
        let iq = wideband(&x, gain, &mut rng);
        let mut s = Snapshotter::new(FS as u32);
        let o = &s.analyse(&iq, CENTRE, &[target(off, 22_000.0)])[0];
        let v = o.tetra.expect("candidate");
        eprintln!("TETRA snapshot: {v:?}, {} ms, snap {:?}", o.tetra_ms, o.snap);
        assert_eq!(o.snap.ident, Ident::Tetra);
        assert_eq!(crate::tetra::network_from_code(o.snap.extra), Some(ID));
    }

    #[test]
    fn wide_four_level_fsk_is_not_tetra() {
        let mut rng = Rng(77);
        let off = -3_000_000.0;
        let n = (SNAPSHOT_S * FS) as usize;
        let dev = [-9_000.0, -3_000.0, 3_000.0, 9_000.0];
        let sps = FS / 4_800.0;
        let (mut ph, mut f, mut next) = (0.0f64, 0.0f64, 0.0f64);
        let x: Vec<Complex32> = (0..n)
            .map(|i| {
                if i as f64 >= next {
                    f = dev[(rng.next() >> 40) as usize & 3];
                    next += sps;
                }
                ph = (ph + 2.0 * std::f64::consts::PI * (f + off) / FS) % (2.0 * std::f64::consts::PI);
                Complex32::new(ph.cos() as f32, ph.sin() as f32)
            })
            .collect();
        let iq = wideband(&x, 40.0, &mut rng);
        let mut s = Snapshotter::new(FS as u32);
        let o = &s.analyse(&iq, CENTRE, &[target(off, 25_000.0)])[0];
        eprintln!("4FSK snapshot: {:?} {:?}", o.tetra, o.snap);
        assert_ne!(o.snap.ident, Ident::Tetra);
    }

    /// The privacy of a DMR call comes only from a checksum-valid voice LC:
    /// a call whose LC has the privacy option off gives "in chiaro", on
    /// gives "cifrata"; the same stream with every LC's checksum broken
    /// gives neither.
    #[test]
    fn dmr_privacy_from_checksum_valid_lc() {
        use crate::dmr::pdu::Lc;
        use crate::dmr::tests::{lead, Tx};
        use crate::ident::{DMR_CLEAR_FLAG, DMR_ENCRYPTED_FLAG};
        let s = Snapshotter::new(FS as u32);
        let fs = s.output_rate();
        let baseband = |tx: &Tx| -> Vec<Complex32> {
            let mut seed = 7u64;
            let f = tx.modulate_at(fs, 0.0, &mut seed);
            let mut ph = 0.0f64;
            f.iter()
                .map(|&v| {
                    ph = (ph + 2.0 * std::f64::consts::PI * v as f64 / fs) % (2.0 * std::f64::consts::PI);
                    Complex32::new(ph.cos() as f32, ph.sin() as f32)
                })
                .collect()
        };
        let lc = |so: u8| Lc { protect: false, flco: 0, fid: 0, service_options: so, target: 123456, source: 65432 };
        for (so, want) in [(0u8, DMR_CLEAR_FLAG), (0x40, DMR_ENCRYPTED_FLAG)] {
            let mut tx = Tx { cc: 3, sym: Vec::new(), n: 0 };
            lead(&mut tx);
            tx.call(&lc(so), None, 0);
            let got = s.dmr_privacy(&baseband(&tx));
            assert_eq!(got, want, "service options {so:#x}");
        }
        let mut tx = Tx { cc: 3, sym: Vec::new(), n: 0 };
        lead(&mut tx);
        crate::dmr::tests::bad_checksum_call(&mut tx, &[lc(0).bytes()], 2, true, 2, 0);
        assert_eq!(s.dmr_privacy(&baseband(&tx)), 0, "no checksum-valid LC: nothing declared");
    }
}
