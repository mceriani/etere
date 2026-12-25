//! Recognition of the common 4FSK digital voice systems by their frame
//! synchronisation words: DMR, dPMR, NXDN and P25 (first decoding step).
//!
//! Recognition means the label only. What is read here beyond the sync word
//! is the DMR colour code (4 bits), checked with its FEC parity. Decoding of
//! what DMR transmits in clear (addresses, talk groups, signalling, data
//! and voice frames) is done by [`crate::dmr`]; nothing encrypted is ever
//! decoded.
//!
//! # Method
//!
//! From the narrow-band complex baseband of one emission: a decimating
//! channel filter to [`WORK_RATE`], an FM discriminator (instantaneous
//! frequency, Hz), and a root-raised-cosine matched filter (roll-off 0.2,
//! the systems' transmit filter) per symbol rate (4800 and 2400 symbols/s).
//! Each sync word is correlated *softly* against the filtered frequency at
//! every sample offset: the 24 (or 12, 10) values one symbol apart are fitted
//! as `a * pattern + b` and the normalised correlation must reach
//! [`Pattern::min_r`] in magnitude (a negative `a` is the other spectral
//! sense). A candidate is then accepted only if
//! * the fitted deviation `3|a|` is within [`DEVIATION_TOLERANCE`] of the
//!   system's nominal outer deviation (`b`, the residual carrier offset,
//!   within [`MAX_OFFSET_HZ`]);
//! * every sync symbol lies within [`SYNC_SYMBOL_TOLERANCE`] level units of
//!   its nominal level;
//! * the symbols around the sync word (payload, slot type, CACH) sit on the
//!   four-level constellation: at least [`CONSTELLATION_FRACTION`] within
//!   half a level spacing. Speech FM and noise fail this test: their
//!   frequency is not quantised to four levels at the symbol instants.
//!
//! NXDN's 10-symbol word must be found twice at a multiple of its frame
//! spacing (192 symbols); dPMR's 12-symbol words need a cleaner
//! constellation ([`SHORT_CONSTELLATION_FRACTION`]).
//!
//! # Constants and their sources
//!
//! * DMR sync patterns, symbol mapping, deviation: ETSI TS 102 361-1
//!   V1.2.1, table 9.2 (BS/MS sourced voice and data), table 10.3 (dibit
//!   01 -> +3, 00 -> +1, 10 -> -1, 11 -> -3; +-3 = +-1944 Hz, +-1 = +-648 Hz),
//!   clause 10.2.1 (4800 symbols/s). The direct-mode (TDMA) TS1/TS2
//!   patterns are not in that edition; they are taken from the open
//!   implementation dsd-fme (`include/dsd.h`, `DMR_DIRECT_MODE_TS*_SYNC`,
//!   symbol strings converted to the ETSI dibit notation); the same file's
//!   BS/MS strings match table 9.2 exactly, which checks the conversion.
//! * DMR burst layout: TS 102 361-1 clause 6 (data burst: 98 info bits,
//!   10 slot type bits, 48 sync bits, 10 slot type bits, 98 info bits;
//!   voice burst: 108 + 48 + 108, the 48 being sync in burst A and
//!   EMB(8) + embedded signalling(32) + EMB(8) in bursts B-F).
//! * Slot type (CC 4 bits, data type 4 bits, Golay (20,8) parity 12 bits):
//!   clause 9.1.3 and annex B.3.1, generator matrix table B.11. EMB (CC 4,
//!   PI 1, LCSS 2, QR (16,7) parity 9): clause 9.1.2 and annex B.3.2, table
//!   B.12.
//! * dPMR: ETSI TS 102 490 V1.8.1, clause 6.1 (FS1 57FF5F75D577, FS2
//!   5FF77D in payload frames 1 and 3 of each 320 ms superframe, FS3 7DDFF5
//!   in the end frame, FS4 FD55F5DF7FDD), clause 12.2 (2400 symbols/s,
//!   same dibit mapping, +-3 = +-1050 Hz, +-1 = +-350 Hz), clause 4.2.2
//!   (80 ms frames of 384 bits). FS4 is the symbol-wise complement of FS1
//!   and so is found as FS1 in the other polarity.
//! * P25 phase 1: see [`crate::p25`]. DMR's symbol rate and mapping and
//!   nearly its deviation (+-3 = +-1800 Hz). A sync word counts only in the
//!   normal sense and with the network identifier after it within its code's
//!   reach (in place of the tests on the symbols, which this receive filter
//!   does not leave sharp).
//! * NXDN: frame sync word CDF59 (20 bits, 10 symbols), 384-bit frames
//!   (192 symbols at 2400 symbols/s): open implementation MMDVM
//!   (`NXDNDefines.h`, `NXDN_FSW_BITS = 0x000CDF59`, `NXDN_FRAME_LENGTH_BITS
//!   = 384`). The NXDN specification itself was not consulted; the 6.25 kHz
//!   NXDN deviation is taken equal to dPMR's (the tolerance covers it).
//!   NXDN at 4800 symbols/s (12.5 kHz) is not looked for.

use crate::fir::{kaiser_taps, lowpass, FirStage};
use num_complex::Complex32;
use std::f64::consts::PI;

/// Rate the detector works at, Hz (the input is decimated to it).
pub const WORK_RATE: f64 = 50_000.0;
/// DMR: symbols/s and the deviation of the outer symbols (+-3), Hz.
pub const DMR_SYMBOL_RATE: f64 = 4_800.0;
pub const DMR_OUTER_DEVIATION_HZ: f64 = 1_944.0;
/// dPMR and NXDN (6.25 kHz): symbols/s and outer deviation, Hz.
pub const FDMA_SYMBOL_RATE: f64 = 2_400.0;
pub const FDMA_OUTER_DEVIATION_HZ: f64 = 1_050.0;
/// Roll-off of the systems' root-raised-cosine filters.
pub const ROLLOFF: f64 = 0.2;
/// Fitted outer deviation within this factor of nominal (both ways).
pub const DEVIATION_TOLERANCE: f64 = 1.35;
/// Residual carrier offset accepted, Hz.
pub const MAX_OFFSET_HZ: f64 = 2_500.0;
/// Largest distance of a sync symbol from its level, in level units (the
/// levels are 2 apart).
pub const SYNC_SYMBOL_TOLERANCE: f32 = 0.8;
/// Fraction of the surrounding symbols within half a spacing of a level.
pub const CONSTELLATION_FRACTION: f32 = 0.75;
/// The same for the short (12-symbol) dPMR words.
pub const SHORT_CONSTELLATION_FRACTION: f32 = 0.85;
/// Symbols examined on each side of a sync word for the constellation test.
const DMR_SIDE: i32 = 20;
const FDMA_SIDE: i32 = 30;
/// Matched filter span, symbols on each side.
const RRC_SPAN: f64 = 4.0;
/// Spacing tolerance of repeated sync words, symbols.
const SPACING_TOLERANCE: f64 = 1.5;
/// DMR: same slot every 60 ms (288 symbols), a burst every 30 ms.
const DMR_BURST_SYMBOLS: f64 = 144.0;
const DMR_SLOT_REPEAT_SYMBOLS: f64 = 288.0;
/// dPMR and NXDN frames: 80 ms = 192 symbols.
const FDMA_FRAME_SYMBOLS: f64 = 192.0;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum System {
    Dmr,
    Dpmr,
    Nxdn,
    P25,
}

/// Which sync word was found.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum SyncKind {
    /// DMR, base-station sourced (repeater outbound).
    BsVoice,
    BsData,
    /// DMR, mobile sourced (inbound, simplex without repeater).
    MsVoice,
    MsData,
    /// DMR direct mode (TDMA), time slot 1 / 2.
    Ts1Voice,
    Ts1Data,
    Ts2Voice,
    Ts2Data,
    /// dPMR frame syncs (FS1 header, FS2 payload, FS3 end, FS4 packet header).
    Fs1,
    Fs2,
    Fs3,
    Fs4,
    /// NXDN frame sync word.
    Fsw,
    /// P25 phase 1 sync word (the same before every unit).
    P25,
}

impl SyncKind {
    pub fn system(self) -> System {
        use SyncKind::*;
        match self {
            BsVoice | BsData | MsVoice | MsData | Ts1Voice | Ts1Data | Ts2Voice | Ts2Data => System::Dmr,
            Fs1 | Fs2 | Fs3 | Fs4 => System::Dpmr,
            Fsw => System::Nxdn,
            P25 => System::P25,
        }
    }

    /// DMR voice sync (burst A of a voice superframe).
    pub fn is_voice(self) -> bool {
        matches!(self, SyncKind::BsVoice | SyncKind::MsVoice | SyncKind::Ts1Voice | SyncKind::Ts2Voice)
    }

    /// The DMR pattern of the other polarity (voice and data patterns are
    /// symbol-wise complements, TS 102 361-1 clause 9.1.1 note), and dPMR
    /// FS1 <-> FS4.
    pub fn complement(self) -> Option<SyncKind> {
        use SyncKind::*;
        Some(match self {
            BsVoice => BsData,
            BsData => BsVoice,
            MsVoice => MsData,
            MsData => MsVoice,
            Ts1Voice => Ts1Data,
            Ts1Data => Ts1Voice,
            Ts2Voice => Ts2Data,
            Ts2Data => Ts2Voice,
            Fs1 => Fs4,
            Fs4 => Fs1,
            _ => return None,
        })
    }

    /// Small stable code (0..=13) for compact storage.
    pub fn code(self) -> u8 {
        SYNC_KINDS.iter().position(|&k| k == self).unwrap_or(0) as u8
    }

    pub fn from_code(c: u8) -> Option<SyncKind> {
        SYNC_KINDS.get(c as usize).copied()
    }
}

const SYNC_KINDS: [SyncKind; 14] = [
    SyncKind::BsVoice,
    SyncKind::BsData,
    SyncKind::MsVoice,
    SyncKind::MsData,
    SyncKind::Ts1Voice,
    SyncKind::Ts1Data,
    SyncKind::Ts2Voice,
    SyncKind::Ts2Data,
    SyncKind::Fs1,
    SyncKind::Fs2,
    SyncKind::Fs3,
    SyncKind::Fs4,
    SyncKind::Fsw,
    SyncKind::P25,
];

/// Sync words: kind, bits (MSB first, two bits per symbol), symbols.
/// Sources: see the module documentation.
pub const SYNC_WORDS: [(SyncKind, u64, usize); 14] = [
    (SyncKind::BsVoice, 0x755F_D7DF_75F7, 24),
    (SyncKind::BsData, 0xDFF5_7D75_DF5D, 24),
    (SyncKind::MsVoice, 0x7F7D_5DD5_7DFD, 24),
    (SyncKind::MsData, 0xD5D7_F77F_D757, 24),
    (SyncKind::Ts1Voice, 0x5D57_7F77_57FF, 24),
    (SyncKind::Ts1Data, 0xF7FD_D5DD_FD55, 24),
    (SyncKind::Ts2Voice, 0x7DFF_D5F5_5D5F, 24),
    (SyncKind::Ts2Data, 0xD755_7F5F_F7F5, 24),
    (SyncKind::Fs1, 0x57FF_5F75_D577, 24),
    (SyncKind::Fs2, 0x5F_F77D, 12),
    (SyncKind::Fs3, 0x7D_DFF5, 12),
    (SyncKind::Fs4, 0xFD55_F5DF_7FDD, 24),
    (SyncKind::Fsw, 0xC_DF59, 10),
    (SyncKind::P25, crate::p25::SYNC, crate::p25::SYNC_SYMBOLS),
];

/// The sync word of `kind`: bits and symbols.
pub fn sync_word(kind: SyncKind) -> (u64, usize) {
    let w = SYNC_WORDS.iter().find(|w| w.0 == kind).expect("every kind has a word");
    (w.1, w.2)
}

/// Dibit (bit 1, bit 0) to symbol level (TS 102 361-1 table 10.3, TS 102
/// 490 table 12.1).
pub fn dibit_level(d: u8) -> i8 {
    match d & 3 {
        0b01 => 3,
        0b00 => 1,
        0b10 => -1,
        _ => -3,
    }
}

/// Symbol level to dibit.
pub fn level_dibit(l: i8) -> u8 {
    match l {
        3 => 0b01,
        1 => 0b00,
        -1 => 0b10,
        _ => 0b11,
    }
}

/// Symbol levels of `bits` (`n` symbols, MSB first).
pub fn bits_to_levels(bits: u64, n: usize) -> Vec<i8> {
    (0..n).map(|i| dibit_level((bits >> (2 * (n - 1 - i))) as u8)).collect()
}

/// Golay (20,8) parity rows, TS 102 361-1 table B.11 (the parity part of
/// the generator matrix; row i belongs to the i-th information bit, MSB
/// first).
const GOLAY_20_8: [u16; 8] = [0x3DA, 0xD99, 0x6CD, 0x367, 0xDC6, 0xA97, 0x93E, 0x8EB];
/// QR (16,7) parity rows, TS 102 361-1 table B.12.
const QR_16_7: [u16; 7] = [0x04F, 0x11E, 0x1B7, 0x1E2, 0x1C9, 0x0E5, 0x073];

/// Golay (20,8) codeword of 8 information bits (20 bits, info first).
pub fn golay_20_8(info: u8) -> u32 {
    let mut p = 0u16;
    for (i, r) in GOLAY_20_8.iter().enumerate() {
        if info >> (7 - i) & 1 == 1 {
            p ^= r;
        }
    }
    (info as u32) << 12 | p as u32
}

/// QR (16,7) codeword of 7 information bits (16 bits, info first).
pub fn qr_16_7(info: u8) -> u16 {
    let mut p = 0u16;
    for (i, r) in QR_16_7.iter().enumerate() {
        if info >> (6 - i) & 1 == 1 {
            p ^= r;
        }
    }
    ((info as u16 & 0x7F) << 9) | p
}

/// Slot type word (20 bits) for a colour code and data type.
pub fn slot_type(cc: u8, data_type: u8) -> u32 {
    golay_20_8((cc & 15) << 4 | (data_type & 15))
}

/// EMB word (16 bits) for a colour code, PI and LCSS.
pub fn emb(cc: u8, pi: bool, lcss: u8) -> u16 {
    qr_16_7((cc & 15) << 3 | (pi as u8) << 2 | (lcss & 3))
}

/// Colour code of a received slot type word if it is a codeword (at most
/// one bit wrong).
pub fn slot_type_cc(word: u32) -> Option<u8> {
    let info = (word >> 12) as u8;
    ((golay_20_8(info) ^ word).count_ones() <= 1).then_some(info >> 4)
}

/// Colour code of a received EMB word if it is a codeword (at most one bit
/// wrong).
pub fn emb_cc(word: u16) -> Option<u8> {
    let info = (word >> 9) as u8;
    ((qr_16_7(info) ^ word).count_ones() <= 1).then_some(info >> 3)
}

/// Root-raised-cosine impulse response at `t` symbols, unit energy.
pub fn rrc(t: f64, a: f64) -> f64 {
    if t.abs() < 1e-9 {
        return 1.0 - a + 4.0 * a / PI;
    }
    if a > 0.0 && ((4.0 * a * t).abs() - 1.0).abs() < 1e-9 {
        let x = PI / (4.0 * a);
        return a / 2f64.sqrt() * ((1.0 + 2.0 / PI) * x.sin() + (1.0 - 2.0 / PI) * x.cos());
    }
    let num = (PI * t * (1.0 - a)).sin() + 4.0 * a * t * (PI * t * (1.0 + a)).cos();
    num / (PI * t * (1.0 - (4.0 * a * t).powi(2)))
}

/// Result of [`Fsk4Detector::detect`] on one snapshot.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Fsk4Detection {
    pub system: System,
    /// The sync word found most often.
    pub sync: SyncKind,
    /// Sync words found (all kinds of this system).
    pub syncs: u32,
    /// At least two of them at the system's frame spacing.
    pub spaced: bool,
    /// DMR colour code, when read with a valid parity at least twice and
    /// the same each time.
    pub colour_code: Option<u8>,
    /// Valid colour-code reads (slot type or EMB) and how many agreed.
    pub colour_reads: u32,
    pub colour_agree: u32,
    /// The other spectral sense.
    pub inverted: bool,
    /// DMR: a voice sync (burst A) proven: under the polarity the colour
    /// code decided, a sync with the voice pattern whose own superframe's
    /// EMBs read the detection's colour code with a valid parity. Data and
    /// signalling alone never set it.
    pub voice: bool,
    /// Fitted outer deviation (+-3 symbol), Hz.
    pub deviation_hz: f32,
}

/// One accepted sync word.
#[derive(Clone, Copy, Debug, PartialEq)]
struct Hit {
    kind: SyncKind,
    /// Sample index of the first sync symbol.
    pos: f64,
    sps: f64,
    a: f32,
    b: f32,
}

struct Pattern {
    kind: SyncKind,
    levels: Vec<f32>,
    family: usize,
    min_r: f32,
}

/// 4FSK sync-word detector. Buffers are reused between calls; construct
/// once per input rate.
pub struct Fsk4Detector {
    d: usize,
    decim_taps: Vec<f32>,
    chan_taps: Vec<f32>,
    fs: f64,
    tmp: Vec<f32>,
    x: Vec<Complex32>,
    disc: Vec<f32>,
    /// Matched-filter taps and filtered frequency per family (0 = 4800,
    /// 1 = 2400 symbols/s).
    taps: [Vec<f32>; 2],
    y: [Vec<f32>; 2],
    patterns: Vec<Pattern>,
}

const FAMILY_RATE: [f64; 2] = [DMR_SYMBOL_RATE, FDMA_SYMBOL_RATE];

impl Fsk4Detector {
    /// `input_rate`: rate of the complex baseband given to [`detect`]
    /// (signal centred at 0 Hz), at least [`WORK_RATE`].
    ///
    /// [`detect`]: Fsk4Detector::detect
    pub fn new(input_rate: f64) -> Self {
        let d = ((input_rate / WORK_RATE).round() as usize).max(1);
        let fs = input_rate / d as f64;
        // Stage 1: anti-alias for the decimation (keep +-9 kHz clean).
        let decim_taps = if d > 1 {
            let tw = (fs - 2.0 * 9_000.0) / input_rate;
            lowpass(0.5 / d as f64, kaiser_taps(60.0, tw), 60.0)
        } else {
            vec![1.0]
        };
        // Stage 2: channel filter, flat to ~5.5 kHz (DMR occupies +-5 kHz),
        // the 12.5 kHz neighbour's near edge attenuated.
        let chan_taps = lowpass(7_000.0 / fs, kaiser_taps(50.0, 3_000.0 / fs), 50.0);
        let taps = FAMILY_RATE.map(|r| {
            let sps = fs / r;
            let half = (RRC_SPAN * sps).ceil() as i32;
            (-half..=half).map(|k| (rrc(k as f64 / sps, ROLLOFF) / sps) as f32).collect::<Vec<f32>>()
        });
        let mut patterns = Vec::new();
        for &(kind, bits, n) in &SYNC_WORDS {
            // Complements are found through the sign of the fit.
            if matches!(kind, SyncKind::BsVoice | SyncKind::MsVoice | SyncKind::Ts1Voice | SyncKind::Ts2Voice | SyncKind::Fs4) {
                continue;
            }
            let family = if matches!(kind.system(), System::Dmr | System::P25) { 0 } else { 1 };
            let min_r = match n {
                24 => 0.90,
                _ => 0.93,
            };
            patterns.push(Pattern { kind, levels: bits_to_levels(bits, n).into_iter().map(|l| l as f32).collect(), family, min_r });
        }
        Fsk4Detector {
            d,
            decim_taps,
            chan_taps,
            fs,
            tmp: Vec::new(),
            x: Vec::new(),
            disc: Vec::new(),
            taps,
            y: [Vec::new(), Vec::new()],
            patterns,
        }
    }

    pub fn work_rate(&self) -> f64 {
        self.fs
    }

    /// Looks for sync words in `x` (complex baseband, the emission centred).
    /// Filter state is reset, so separate calls are independent.
    pub fn detect(&mut self, x: &[Complex32]) -> Option<Fsk4Detection> {
        self.prepare(x);
        let mut hits: Vec<Hit> = Vec::new();
        for p in 0..self.patterns.len() {
            self.scan_pattern(p, &mut hits);
        }
        self.decide(&hits)
    }

    /// Decimation, channel filter, discriminator and matched filters.
    fn prepare(&mut self, x: &[Complex32]) {
        let mut decim = FirStage::new(self.d, 4096);
        decim.set_real_taps(&self.decim_taps);
        let mut chan = FirStage::new(1, 4096);
        chan.set_real_taps(&self.chan_taps);
        self.tmp.clear();
        decim.process_complex(x, &mut self.tmp);
        self.x.clear();
        self.x.extend(self.tmp.as_chunks::<2>().0.iter().map(|p| Complex32::new(p[0], p[1])));
        self.tmp.clear();
        chan.process_complex(&self.x, &mut self.tmp);
        self.x.clear();
        self.x.extend(self.tmp.as_chunks::<2>().0.iter().map(|p| Complex32::new(p[0], p[1])));
        // The filters' start-up transient (their delay) is dropped.
        let skip = (self.chan_taps.len() + self.decim_taps.len() / self.d).min(self.x.len());
        let k = self.fs as f32 / (2.0 * std::f32::consts::PI);
        self.disc.clear();
        let xs = &self.x[skip..];
        for w in xs.windows(2) {
            self.disc.push((w[1] * w[0].conj()).arg() * k);
        }
        for f in 0..2 {
            let t = &self.taps[f];
            let y = &mut self.y[f];
            y.clear();
            if self.disc.len() < t.len() {
                continue;
            }
            for w in self.disc.windows(t.len()) {
                let mut s = 0.0f32;
                for (a, b) in w.iter().zip(t) {
                    s += a * b;
                }
                y.push(s);
            }
        }
    }

    /// Correlates pattern `p` at every sample offset; accepted hits are
    /// appended.
    fn scan_pattern(&self, p: usize, hits: &mut Vec<Hit>) {
        let pat = &self.patterns[p];
        let y = &self.y[pat.family];
        let sps = self.fs / FAMILY_RATE[pat.family];
        let n = pat.levels.len();
        let offs: Vec<usize> = (0..n).map(|k| (k as f64 * sps).round() as usize).collect();
        let last = offs[n - 1];
        if y.len() <= last {
            return;
        }
        let np = n as f32;
        let sp: f32 = pat.levels.iter().sum();
        let spp: f32 = pat.levels.iter().map(|v| v * v).sum();
        let varp = spp - sp * sp / np;
        let corr = |i: usize| -> (f32, f32, f32) {
            let (mut sv, mut svv, mut spv) = (0.0f32, 0.0f32, 0.0f32);
            for (k, &o) in offs.iter().enumerate() {
                let v = y[i + o];
                sv += v;
                svv += v * v;
                spv += pat.levels[k] * v;
            }
            let cov = spv - sp * sv / np;
            let varv = svv - sv * sv / np;
            if varv <= 0.0 {
                return (0.0, 0.0, 0.0);
            }
            let r = cov / (varp * varv).sqrt();
            let a = cov / varp;
            let b = (sv - a * sp) / np;
            (r, a, b)
        };
        let end = y.len() - last;
        let win = sps.ceil() as usize;
        let mut i = 0usize;
        while i < end {
            let (r, _, _) = corr(i);
            if r.abs() < pat.min_r {
                i += 1;
                continue;
            }
            // Best offset within one symbol.
            let mut best = (i, r);
            for j in i + 1..(i + win).min(end) {
                let (rj, _, _) = corr(j);
                if rj.abs() > best.1.abs() {
                    best = (j, rj);
                }
            }
            let (r, a, b) = corr(best.0);
            // Fractional timing: parabola through |r| around the best offset
            // (at 10 samples per symbol and roll-off 0.2, half a sample of
            // timing error already closes much of the eye).
            let mut pos = best.0 as f64;
            if best.0 > 0 && best.0 + 1 < end {
                let (rm, rp) = (corr(best.0 - 1).0.abs() as f64, corr(best.0 + 1).0.abs() as f64);
                let den = rm - 2.0 * r.abs() as f64 + rp;
                if den < 0.0 {
                    pos += (0.5 * (rm - rp) / den).clamp(-0.5, 0.5);
                }
            }
            if let Some(h) = self.validate(pat, pos, sps, a, b) {
                hits.push(h);
                i = best.0 + last + 1;
            } else {
                i += 1;
            }
        }
    }

    /// The checks of the module documentation on a candidate.
    fn validate(&self, pat: &Pattern, pos: f64, sps: f64, a: f32, b: f32) -> Option<Hit> {
        let (nominal, side) = if pat.family == 0 { (DMR_OUTER_DEVIATION_HZ, DMR_SIDE) } else { (FDMA_OUTER_DEVIATION_HZ, FDMA_SIDE) };
        let dev = 3.0 * a.abs() as f64;
        if dev > nominal * DEVIATION_TOLERANCE || dev < nominal / DEVIATION_TOLERANCE || (b as f64).abs() > MAX_OFFSET_HZ {
            return None;
        }
        let y = &self.y[pat.family];
        let n = pat.levels.len();
        for (k, &l) in pat.levels.iter().enumerate() {
            let v = interp(y, pos + k as f64 * sps)?;
            if pat.kind != SyncKind::P25 && ((v - b) / a - l).abs() > SYNC_SYMBOL_TOLERANCE {
                return None;
            }
        }
        let (ok, total) = constellation(y, pos, sps, a, b, (-side..0).chain(n as i32..n as i32 + side));
        let need = if n <= 12 { SHORT_CONSTELLATION_FRACTION } else { CONSTELLATION_FRACTION };
        if pat.kind != SyncKind::P25 && (total < 16 || (ok as f32) < need * total as f32) {
            return None;
        }
        Some(Hit { kind: pat.kind, pos, sps, a, b })
    }

    /// Symbol level at symbol `k` from a hit (in the hit's polarity).
    fn level_at(&self, h: &Hit, family: usize, k: f64) -> Option<i8> {
        let u = (interp(&self.y[family], h.pos + k * h.sps)? - h.b) / h.a;
        Some(nearest_level(u))
    }

    /// `n` symbols from symbol `k` as bits (two per symbol, MSB first).
    fn bits_at(&self, h: &Hit, k: f64, n: usize) -> Option<u32> {
        let mut w = 0u32;
        for i in 0..n {
            w = w << 2 | level_dibit(self.level_at(h, 0, k + i as f64)?) as u32;
        }
        Some(w)
    }

    /// Colour code from a DMR hit taken as `kind` with fit slope `a`
    /// (sign = polarity): slot type around a data sync, EMB of the
    /// following bursts B-F of the same slot after a voice sync.
    fn colour_reads(&self, h: &Hit, kind: SyncKind, a: f32, out: &mut Vec<u8>) {
        let h = Hit { a, ..*h };
        if kind.is_voice() {
            // Bursts B-F after it, and those of the previous superframe.
            for m in (-5..=5).filter(|&m| m != 0) {
                let k = m as f64 * DMR_SLOT_REPEAT_SYMBOLS;
                let (Some(p), Some(q)) = (self.bits_at(&h, k, 4), self.bits_at(&h, k + 20.0, 4)) else { continue };
                if let Some(cc) = emb_cc((p << 8 | q) as u16) {
                    out.push(cc);
                }
            }
        } else if let (Some(p), Some(q)) = (self.bits_at(&h, -5.0, 5), self.bits_at(&h, 24.0, 5)) {
            if let Some(cc) = slot_type_cc(p << 10 | q) {
                out.push(cc);
            }
        }
    }

    /// The network identifier after a P25 sync word is within its code's
    /// reach (the status symbol in the middle left out).
    fn p25_identifier(&self, h: &Hit) -> bool {
        let parts = [(24.0, 11), (36.0, 11), (47.0, 10)].map(|(k, n)| self.bits_at(h, k, n).map(|b| (b as u64, 2 * n)));
        let word = parts.into_iter().try_fold(0u64, |w, p| p.map(|(b, n)| w << n | b));
        h.a > 0.0 && word.is_some_and(|w| crate::p25::coding::nid_decode(w, None).is_some())
    }

    fn decide(&self, hits: &[Hit]) -> Option<Fsk4Detection> {
        let mut best: Option<Fsk4Detection> = None;
        for system in [System::Dmr, System::Dpmr, System::Nxdn, System::P25] {
            let hs: Vec<&Hit> = hits.iter().filter(|h| h.kind.system() == system && (system != System::P25 || self.p25_identifier(h))).collect();
            if hs.is_empty() {
                continue;
            }
            let frame = match system {
                System::Dmr => DMR_BURST_SYMBOLS,
                _ => FDMA_FRAME_SYMBOLS,
            };
            let spaced = hs.iter().enumerate().any(|(i, a)| {
                hs[i + 1..].iter().any(|b| {
                    let d = (b.pos - a.pos).abs() / a.sps;
                    let m = (d / frame).round();
                    m >= 1.0 && (d - m * frame).abs() <= SPACING_TOLERANCE
                })
            });
            if system == System::Nxdn && !spaced {
                continue;
            }
            // Polarity: most hits with a positive slope = normal sense.
            let pos_n = hs.iter().filter(|h| h.a > 0.0).count();
            let mut inverted = pos_n * 2 < hs.len();
            let mut kinds: Vec<SyncKind> = Vec::with_capacity(hs.len());
            let mut ccs: Vec<u8> = Vec::new();
            if system == System::Dmr {
                // The patterns scanned are the data ones; a negative slope is
                // the voice pattern in the normal sense or the data pattern in
                // the inverted one. The colour code's parity decides; without
                // it the normal sense is assumed.
                let mut normal: Vec<u8> = Vec::new();
                let mut inv: Vec<u8> = Vec::new();
                // Normal sense: true level = (y - b) / |a|; inverted: the
                // opposite.
                for h in &hs {
                    let comp = h.kind.complement().unwrap_or(h.kind);
                    let (as_normal, as_inverted) = if h.a > 0.0 { (h.kind, comp) } else { (comp, h.kind) };
                    self.colour_reads(h, as_normal, h.a.abs(), &mut normal);
                    self.colour_reads(h, as_inverted, -h.a.abs(), &mut inv);
                }
                inverted = inv.len() > normal.len();
                for h in &hs {
                    let comp = h.kind.complement().unwrap_or(h.kind);
                    kinds.push(if (h.a > 0.0) != inverted { h.kind } else { comp });
                }
                ccs = if inverted { inv } else { normal };
            } else {
                for h in &hs {
                    let k = if h.a < 0.0 { h.kind.complement().unwrap_or(h.kind) } else { h.kind };
                    kinds.push(k);
                }
            }
            let sync = most_frequent(&kinds);
            let (colour_code, colour_agree) = match ccs.is_empty() {
                true => (None, 0),
                false => {
                    let cc = most_frequent(&ccs);
                    let n = ccs.iter().filter(|&&c| c == cc).count() as u32;
                    ((n >= 2).then_some(cc), n)
                }
            };
            let voice = system == System::Dmr
                && colour_code.is_some_and(|cc| {
                    hs.iter().zip(&kinds).any(|(h, k)| {
                        if !k.is_voice() {
                            return false;
                        }
                        let mut reads = Vec::new();
                        self.colour_reads(h, *k, if inverted { -h.a.abs() } else { h.a.abs() }, &mut reads);
                        reads.contains(&cc)
                    })
                });
            let mut devs: Vec<f32> = hs.iter().map(|h| 3.0 * h.a.abs()).collect();
            devs.sort_by(|a, b| a.total_cmp(b));
            let d = Fsk4Detection {
                system,
                sync,
                syncs: hs.len() as u32,
                spaced,
                colour_code,
                colour_reads: ccs.len() as u32,
                colour_agree,
                inverted,
                voice,
                deviation_hz: devs[devs.len() / 2],
            };
            if best.is_none_or(|b| d.syncs > b.syncs) {
                best = Some(d);
            }
        }
        best
    }
}

/// A four-level FSK signal recognised by its constellation alone (no sync
/// word in the snapshot: e.g. a DMR voice burst B-F only).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FourLevel {
    pub symbol_rate: f64,
    pub deviation_hz: f32,
    /// Symbols within half a level spacing of a level, and symbols examined.
    pub fraction: f32,
    pub symbols: u32,
}

/// Fraction of on-air symbols that must sit on the four levels.
pub const FOUR_LEVEL_FRACTION: f32 = 0.8;
/// Each of the inner and outer level pairs must hold this fraction (a
/// two-level FSK fits the outer pair alone).
const FOUR_LEVEL_MIN_SHARE: f32 = 0.2;
/// Symbols needed for a verdict.
const FOUR_LEVEL_MIN_SYMBOLS: usize = 150;

impl Fsk4Detector {
    /// After [`Fsk4Detector::detect`]: whether the filtered frequency,
    /// sampled at the best symbol timing of 4800 or 2400 symbols/s, sits
    /// on four equally spaced levels with the system's deviation. Samples
    /// where the carrier is off (bursts) are left out.
    pub fn four_level(&self) -> Option<FourLevel> {
        self.four_level_best().filter(|b| b.fraction >= FOUR_LEVEL_FRACTION)
    }

    /// [`Fsk4Detector::four_level`] before its threshold (diagnostics).
    #[doc(hidden)]
    pub fn four_level_best(&self) -> Option<FourLevel> {
        let skip = self.x.len().saturating_sub(self.disc.len() + 1);
        let mut p: Vec<f32> = self.x[skip..].iter().map(|c| c.norm_sqr()).collect();
        if p.is_empty() {
            return None;
        }
        let mut sorted = p.clone();
        sorted.sort_by(|a, b| a.total_cmp(b));
        let thr = 0.1 * sorted[(sorted.len() * 9) / 10];
        for v in &mut p {
            *v = if *v >= thr { 1.0 } else { 0.0 };
        }
        let mut best: Option<FourLevel> = None;
        for f in 0..2 {
            let y = &self.y[f];
            let sps = self.fs / FAMILY_RATE[f];
            let half = self.taps[f].len() / 2;
            let nominal = if f == 0 { DMR_OUTER_DEVIATION_HZ } else { FDMA_OUTER_DEVIATION_HZ };
            let mut vals: Vec<f32> = Vec::new();
            // Timing phases a quarter sample apart, read by interpolation.
            for ph in 0..(4.0 * sps).ceil() as usize {
                vals.clear();
                let mut k = 0usize;
                loop {
                    let t = 0.25 * ph as f64 + k as f64 * sps;
                    let Some(v) = interp(y, t) else { break };
                    // Power at the same instant (the matched filter's delay).
                    if p.get(t.round() as usize + half + 1).copied().unwrap_or(0.0) > 0.0 {
                        vals.push(v);
                    }
                    k += 1;
                }
                if vals.len() < FOUR_LEVEL_MIN_SYMBOLS {
                    continue;
                }
                // Levels and offset by least squares on the nearest-level
                // assignment, from the mean and the spread (four equiprobable
                // symmetric levels: mean 0, 75th percentile of |v| = 3a).
                let n = vals.len() as f32;
                let mut m = vals.iter().sum::<f32>() / n;
                let mut dev: Vec<f32> = vals.iter().map(|v| (v - m).abs()).collect();
                dev.sort_by(|a, b| a.total_cmp(b));
                let mut a = dev[(dev.len() * 3) / 4] / 3.0;
                if a <= 0.0 {
                    continue;
                }
                for _ in 0..4 {
                    let (mut sl, mut sll, mut sv, mut slv) = (0.0f32, 0.0f32, 0.0f32, 0.0f32);
                    for v in &vals {
                        let l = nearest_level((v - m) / a) as f32;
                        sl += l;
                        sll += l * l;
                        sv += v;
                        slv += l * v;
                    }
                    let den = n * sll - sl * sl;
                    if den <= 0.0 {
                        break;
                    }
                    let na = (n * slv - sl * sv) / den;
                    if na <= 0.0 {
                        break;
                    }
                    m = (sv - na * sl) / n;
                    a = na;
                }
                let d = 3.0 * a as f64;
                if d > nominal * DEVIATION_TOLERANCE || d < nominal / DEVIATION_TOLERANCE {
                    continue;
                }
                let (mut ok, mut inner, mut outer) = (0usize, 0usize, 0usize);
                for v in &vals {
                    let u = (v - m) / a;
                    let l = nearest_level(u);
                    if (u - l as f32).abs() < 0.5 {
                        ok += 1;
                        if l.abs() == 1 {
                            inner += 1;
                        } else {
                            outer += 1;
                        }
                    }
                }
                let frac = ok as f32 / n;
                if (inner as f32) < FOUR_LEVEL_MIN_SHARE * n || (outer as f32) < FOUR_LEVEL_MIN_SHARE * n {
                    continue;
                }
                if best.is_none_or(|b| frac > b.fraction) {
                    best = Some(FourLevel { symbol_rate: FAMILY_RATE[f], deviation_hz: d as f32, fraction: frac, symbols: vals.len() as u32 });
                }
            }
        }
        best
    }
}

/// `y` at fractional index `t` (linear interpolation; the matched filter
/// output is ~10 samples per symbol, smooth enough).
fn interp(y: &[f32], t: f64) -> Option<f32> {
    if t < 0.0 {
        return None;
    }
    let i = t.floor() as usize;
    if i + 1 >= y.len() {
        return (i < y.len() && t == i as f64).then(|| y[i]);
    }
    let u = (t - i as f64) as f32;
    Some(y[i] + u * (y[i + 1] - y[i]))
}

fn nearest_level(u: f32) -> i8 {
    if u >= 2.0 {
        3
    } else if u >= 0.0 {
        1
    } else if u >= -2.0 {
        -1
    } else {
        -3
    }
}

/// Symbols at offsets `ks` (in symbols from `pos`) within half a spacing
/// (1 level unit) of a level: (within, examined).
fn constellation(y: &[f32], pos: f64, sps: f64, a: f32, b: f32, ks: impl Iterator<Item = i32>) -> (u32, u32) {
    let (mut ok, mut total) = (0u32, 0u32);
    for k in ks {
        let Some(v) = interp(y, pos + k as f64 * sps) else { continue };
        let u = (v - b) / a;
        let l = nearest_level(u) as f32;
        total += 1;
        if (u - l).abs() < 0.5 {
            ok += 1;
        }
    }
    (ok, total)
}

fn most_frequent<T: Copy + PartialEq>(v: &[T]) -> T {
    let mut best = (v[0], 0usize);
    for &x in v {
        let n = v.iter().filter(|&&y| y == x).count();
        if n > best.1 {
            best = (x, n);
        }
    }
    best.0
}

#[cfg(test)]
mod tests {
    use super::*;

    fn min_distance(words: impl Iterator<Item = u32>) -> u32 {
        words.filter(|&w| w != 0).map(|w| w.count_ones()).min().unwrap()
    }

    #[test]
    fn fec_tables_have_their_distance() {
        // Golay (20,8) is quoted with d = 7 (it measures 8: a shortened
        // extended Golay code) and QR (16,7) with d = 6: a transcription error
        // in a row would show up as a lower minimum weight.
        assert!(min_distance((1..=255u8).map(golay_20_8)) >= 7);
        assert_eq!(min_distance((1..=127u8).map(|i| qr_16_7(i) as u32)), 6);
        for cc in 0..16u8 {
            assert_eq!(slot_type_cc(slot_type(cc, 9)), Some(cc));
            assert_eq!(slot_type_cc(slot_type(cc, 3) ^ 0x400), Some(cc));
            assert_eq!(emb_cc(emb(cc, false, 1)), Some(cc));
            assert_eq!(emb_cc(emb(cc, true, 3) ^ 0x10), Some(cc));
        }
        assert_eq!(slot_type_cc(slot_type(5, 9) ^ 0x3), None);
    }

    #[test]
    fn sync_words_from_the_standards() {
        // DMR voice and data patterns are symbol-wise complements (TS 102
        // 361-1 9.1.1 note); dPMR FS4 is the complement of FS1.
        for (v, d) in [(SyncKind::BsVoice, SyncKind::BsData), (SyncKind::MsVoice, SyncKind::MsData), (SyncKind::Ts1Voice, SyncKind::Ts1Data), (SyncKind::Ts2Voice, SyncKind::Ts2Data), (SyncKind::Fs1, SyncKind::Fs4)] {
            let (a, n) = sync_word(v);
            let (b, _) = sync_word(d);
            let la = bits_to_levels(a, n);
            let lb = bits_to_levels(b, n);
            assert!(la.iter().zip(&lb).all(|(x, y)| *x == -*y), "{v:?}");
        }
        // NXDN FSW CDF59: -3 +1 -3 +3 -3 -3 +3 +3 -1 +3 (dsd-fme's sign
        // pattern "3131331131").
        assert_eq!(bits_to_levels(0xCDF59, 10), vec![-3, 1, -3, 3, -3, -3, 3, 3, -1, 3]);
        for k in SYNC_KINDS {
            assert_eq!(SyncKind::from_code(k.code()), Some(k));
        }
    }
}
