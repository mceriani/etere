//! Pure half of the range scanner: tuning plan, composite spectrum, per-chunk
//! signal detector and a log that merges detections across passes.
//!
//! Spectra are given exactly as [`crate::Spectrum::compute`] produces them:
//! dBFS per bin, ascending frequency, index `N/2` = hardware centre.
//!
//! A *chunk* is one hardware tuning. Of each chunk only the central
//! `usable_fraction * sample_rate` is used (the baseband filter edges are
//! dropped) and a band of `dc_exclude_hz` around the centre is ignored (DC
//! spike). One *pass* is the whole tuning plan: a main sweep plus a sweep
//! staggered by a quarter of the usable span, whose chunks cover the DC gaps
//! of the main sweep (and vice versa).
//!
//! Composite spectrum representation: two `u8` arrays (last value, max-hold)
//! of the level *over the local noise floor* in 0.63 dB steps from -20 to
//! +140 dB (0 = never measured), so 2 bytes per bin, plus one `f32` floor per
//! 256 bins. Level-over-floor, not dBFS, because a scan runs AutoGain per
//! tuning: chunks taken at different gains have incomparable dBFS but
//! comparable SNR, and the HackRF's real gain steps differ from the nominal
//! ones by up to ~1 dB per 8 dB, so gain-normalised dBFS would show steps at
//! chunk boundaries. The stored floor is input-referred (dBFS minus the
//! nominal gain) when the chunk's gains are given, for an approximate
//! absolute scale. Detection never depends on absolute levels. The bin width is the caller's
//! choice, raised if needed so the composite never exceeds [`MAX_BINS`] bins
//! (16 MiB). The full 1 MHz - 6 GHz range at 1 kHz bins is 5 999 000 bins =
//! ~12 MB.
//!
//! Low gain warning: with an under-dithered converter (noise below ~0.5 LSB,
//! see `autogain`) the spectrum is not "noise plus signals": the quantizer is
//! stuck, weak signals are not converted at all and quantization produces
//! deterministic spurs. The detector still works on relative levels, but its
//! significance test assumes averaged Gaussian noise; the application should
//! warn when `Spectrum::noise_sigma_lsb` of the scan spectra is below 0.5.

pub use crate::autogain::Gains;
pub use crate::classify::SignalKind;
use crate::spectrum::Window;

/// Upper bound on composite bins (2 bytes each).
pub const MAX_BINS: usize = 8 << 20;
/// Composite bins sharing one stored noise floor.
pub const FLOOR_BLOCK: usize = 256;
const Q_MIN_DB: f32 = -20.0;
const Q_STEP_DB: f32 = 160.0 / 254.0;

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ScanConfig {
    pub start_hz: f64,
    pub stop_hz: f64,
    pub sample_rate: f64,
    /// Central fraction of each chunk that is used (0.1 ..= 0.95).
    pub usable_fraction: f64,
    /// Full width of the ignored region around each chunk centre.
    pub dc_exclude_hz: f64,
    /// Detection threshold above the chunk's noise floor.
    pub threshold_db: f32,
    /// Composite bin width (raised automatically to respect [`MAX_BINS`]).
    pub bin_hz: f64,
    /// Log matching tolerance: detections whose extents are closer than this
    /// are the same signal (across chunks and passes).
    pub merge_gap_hz: f64,
    /// FFT frames averaged into each chunk spectrum (sets the statistics of
    /// the noise, hence the minimum significance of a detection).
    pub frames_averaged: u32,
    /// Detected widths are measured this far below the peak (dB).
    pub width_db: f32,
    /// Criteria for flagging receiver spurs (multiples of the sample rate).
    pub spur: SpurCriteria,
    /// Window of the spectra passed in (for the converter-noise estimate).
    pub window: Window,
    /// Widest emission plausible in the scanned band (from the application's
    /// band plan); `None` = unknown. Used to group sidebands and to recognise
    /// noise structure (see [`NoiseStructureCriteria`]).
    pub max_emission_hz: Option<f64>,
    /// Channel raster of the band (from the band plan, e.g. 25 kHz or 8.33
    /// kHz); `None` = unknown. Used to split a region wider than
    /// `max_emission_hz` whose valleys cannot be resolved.
    pub channel_raster_hz: Option<f64>,
}

/// Receiver-line criteria. Measured on the board: strong narrow lines at
/// exact multiples of the sample rate (8 MS/s: 120, 128, 136 ... MHz; 20 MS/s:
/// every 10 MHz, i.e. multiples of half the rate), present in every
/// observation and unaffected by the RF amplifier. A narrow detection within
/// `tolerance_hz` of a multiple of `sample_rate_hz / 2` is flagged as an
/// artefact ([`Artefact::SampleRateMultiple`]). Narrow lines on multiples of
/// `round_step_hz` (0.5 MHz) are only *noted* (`LogEntry::round_multiple_hz`):
/// real channels sit there too (e.g. 122.000 MHz ATC), so those go to the
/// re-observation check instead of being flagged.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SpurCriteria {
    /// Sample rate of the scan (0 disables the flag).
    pub sample_rate_hz: f64,
    pub tolerance_hz: f64,
    /// Only detections at most this wide (peak-relative width) qualify.
    pub max_width_hz: f64,
    pub round_step_hz: f64,
}

impl Default for SpurCriteria {
    fn default() -> Self {
        SpurCriteria { sample_rate_hz: 0.0, tolerance_hz: 6_000.0, max_width_hz: 8_000.0, round_step_hz: 500_000.0 }
    }
}

impl ScanConfig {
    /// Defaults: 75% usable, 60 kHz DC exclusion, 10 dB threshold, 1 kHz
    /// composite bins, 5 kHz log tolerance, 8 frames averaged, widths at
    /// -15 dB from the peak, lines on multiples of half the sample rate
    /// flagged, Blackman-Harris spectra.
    pub fn new(start_hz: f64, stop_hz: f64, sample_rate: f64) -> Self {
        ScanConfig {
            start_hz: start_hz.min(stop_hz),
            stop_hz: stop_hz.max(start_hz),
            sample_rate,
            usable_fraction: 0.75,
            dc_exclude_hz: 60_000.0,
            threshold_db: 10.0,
            bin_hz: 1_000.0,
            merge_gap_hz: 5_000.0,
            frames_averaged: 8,
            width_db: 15.0,
            spur: SpurCriteria { sample_rate_hz: sample_rate, ..SpurCriteria::default() },
            window: Window::BlackmanHarris,
            max_emission_hz: None,
            channel_raster_hz: None,
        }
    }

    pub fn usable_hz(&self) -> f64 {
        self.usable_fraction.clamp(0.1, 0.95) * self.sample_rate
    }

    pub fn dc_hz(&self) -> f64 {
        self.dc_exclude_hz.clamp(0.0, self.usable_hz() / 4.0)
    }
}

/// One hardware tuning of the plan.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Tune {
    pub centre_hz: f64,
    /// 0 = main sweep, 1 = staggered sweep covering the main sweep's DC gaps.
    pub sweep: u8,
}

/// Hardware centre frequencies for one pass, in ascending frequency (main
/// and staggered tunings interleaved, so the sweep moves one way).
///
/// Main sweep: centres `start + U/2 + k*U` (n tunings). Staggered sweep:
/// centres `start + U/4 + k*U` (n + 1 tunings), offset by a quarter of the
/// usable span `U`: each main DC gap falls U/4 from a staggered centre and
/// vice versa, and every frequency of the range is observed by both sweeps
/// (needed for the cross-sweep artefact test), apart from the DC gaps.
pub fn plan(cfg: &ScanConfig) -> Vec<Tune> {
    let u = cfg.usable_hz();
    let span = (cfg.stop_hz - cfg.start_hz).max(0.0);
    let n = ((span / u).ceil() as usize).max(1);
    let mut v = Vec::with_capacity(2 * n + 1);
    for k in 0..=n {
        v.push(Tune { centre_hz: cfg.start_hz + u / 4.0 + k as f64 * u, sweep: 1 });
        if k < n {
            v.push(Tune { centre_hz: cfg.start_hz + u / 2.0 + k as f64 * u, sweep: 0 });
        }
    }
    v
}

/// Usable input-bin index ranges of a chunk (below and above the DC gap).
fn usable_ranges(n: usize, sample_rate: f64, usable_hz: f64, dc_hz: f64) -> [(usize, usize); 2] {
    let bin = sample_rate / n as f64;
    let half = n as f64 / 2.0;
    let edge = (usable_hz / 2.0 / bin).floor();
    let dc = (dc_hz / 2.0 / bin).ceil();
    let lo = (half - edge).max(0.0) as usize;
    let hi = ((half + edge) as usize).min(n - 1);
    let dlo = (half - dc) as usize;
    let dhi = (half + dc) as usize;
    // Exclusive ends.
    [(lo, dlo.max(lo)), ((dhi + 1).min(hi + 1), hi + 1)]
}

#[inline]
fn quantize(db: f32) -> u8 {
    if !db.is_finite() {
        return if db > 0.0 { 255 } else { 1 };
    }
    (1.0 + ((db - Q_MIN_DB) / Q_STEP_DB).round()).clamp(1.0, 255.0) as u8
}

#[inline]
fn dequantize(q: u8) -> Option<f32> {
    (q != 0).then(|| Q_MIN_DB + (q - 1) as f32 * Q_STEP_DB)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Trace {
    /// Most recent measurement of each bin.
    Last,
    /// Maximum since the composite was created or `clear_max_hold`.
    MaxHold,
}

/// Composite spectrum of the whole range at a fixed bin width.
#[derive(Clone, Debug)]
pub struct Composite {
    start_hz: f64,
    bin_hz: f64,
    last: Vec<u8>,
    max: Vec<u8>,
    floor: Vec<f32>,
}

/// Maps the usable bins of a chunk onto a grid of `len` bins of `bin_hz`
/// starting at `start_hz`: `put(j, value)` for every grid bin covered.
#[allow(clippy::too_many_arguments)]
fn map_chunk(start_hz: f64, bin_hz: f64, len: usize, centre_hz: f64, sample_rate: f64, spectrum: &[f32], usable_hz: f64, dc_hz: f64, mut put: impl FnMut(usize, f32)) {
    let n = spectrum.len();
    let in_bin = sample_rate / n as f64;
    let len = len as isize;
    for (a, b) in usable_ranges(n, sample_rate, usable_hz, dc_hz) {
        if a >= b {
            continue;
        }
        let seg_lo = centre_hz + (a as f64 - n as f64 / 2.0 - 0.5) * in_bin;
        let seg_hi = centre_hz + (b as f64 - n as f64 / 2.0 - 0.5) * in_bin;
        for (i, &db) in spectrum.iter().enumerate().take(b).skip(a) {
            let f = centre_hz + (i as f64 - n as f64 / 2.0) * in_bin;
            let lo = (f - in_bin / 2.0).max(seg_lo);
            let hi = (f + in_bin / 2.0).min(seg_hi);
            let ja = ((lo - start_hz) / bin_hz).floor() as isize;
            // A bin is covered if its centre lies in [lo, hi).
            let jb = ((hi - start_hz) / bin_hz - 0.5).ceil() as isize - 1;
            let (ja, jb) = (ja.max(0), jb.min(len - 1));
            if jb < ja {
                // Composite bins wider than input bins: contribute to the bin containing f.
                let j = ((f - start_hz) / bin_hz).floor() as isize;
                if (0..len).contains(&j) {
                    put(j as usize, db);
                }
                continue;
            }
            for j in ja..=jb {
                put(j as usize, db);
            }
        }
    }
}

impl Composite {
    pub fn new(start_hz: f64, stop_hz: f64, bin_hz: f64) -> Self {
        let span = (stop_hz - start_hz).max(1.0);
        let bin = bin_hz.max(1.0).max(span / MAX_BINS as f64);
        let n = ((span / bin).ceil() as usize).clamp(1, MAX_BINS);
        Composite {
            start_hz,
            bin_hz: bin,
            last: vec![0; n],
            max: vec![0; n],
            floor: vec![f32::NAN; n.div_ceil(FLOOR_BLOCK)],
        }
    }

    pub fn len(&self) -> usize {
        self.last.len()
    }

    pub fn is_empty(&self) -> bool {
        self.last.is_empty()
    }

    pub fn bin_hz(&self) -> f64 {
        self.bin_hz
    }

    pub fn start_hz(&self) -> f64 {
        self.start_hz
    }

    /// Centre frequency of composite bin `i`.
    pub fn freq(&self, i: usize) -> f64 {
        self.start_hz + (i as f64 + 0.5) * self.bin_hz
    }

    pub fn memory_bytes(&self) -> usize {
        self.last.len() + self.max.len() + self.floor.len() * 4
    }

    pub fn last_db(&self, i: usize) -> Option<f32> {
        dequantize(self.last[i])
    }

    pub fn max_db(&self, i: usize) -> Option<f32> {
        dequantize(self.max[i])
    }

    /// Noise floor of the chunk that last wrote bin `i` (per [`FLOOR_BLOCK`] bins).
    pub fn floor_db(&self, i: usize) -> Option<f32> {
        let f = self.floor[i / FLOOR_BLOCK];
        (!f.is_nan()).then_some(f)
    }

    pub fn clear_max_hold(&mut self) {
        self.max.copy_from_slice(&self.last);
    }

    /// Writes the usable part of a chunk. `floor_db` is stored for display.
    pub fn add(&mut self, centre_hz: f64, sample_rate: f64, spectrum: &[f32], usable_hz: f64, dc_hz: f64, floor_db: f32) {
        if spectrum.len() < 4 {
            return;
        }
        let mut last_j: isize = -1;
        let (start, bin, len) = (self.start_hz, self.bin_hz, self.last.len());
        map_chunk(start, bin, len, centre_hz, sample_rate, spectrum, usable_hz, dc_hz, |j, db| self.put(j, db, &mut last_j));
        // Floor for the blocks touched.
        let lo = ((centre_hz - usable_hz / 2.0 - self.start_hz) / self.bin_hz).floor().max(0.0) as usize;
        let hi = (((centre_hz + usable_hz / 2.0 - self.start_hz) / self.bin_hz).ceil().max(0.0) as usize).min(self.last.len());
        if lo < hi {
            self.floor[lo / FLOOR_BLOCK..=(hi - 1) / FLOOR_BLOCK].fill(floor_db);
        }
    }

    #[inline]
    fn put(&mut self, j: usize, db: f32, last_j: &mut isize) {
        let q = quantize(db);
        if j as isize > *last_j {
            self.last[j] = q;
            *last_j = j as isize;
        } else {
            self.last[j] = self.last[j].max(q);
        }
        self.max[j] = self.max[j].max(q);
    }

    /// Reduces `[lo_hz, hi_hz)` to `columns.len()` pixel columns (maximum per
    /// column). Columns with no data get `f32::NEG_INFINITY`.
    pub fn render(&self, lo_hz: f64, hi_hz: f64, trace: Trace, columns: &mut [f32]) {
        let src = match trace {
            Trace::Last => &self.last,
            Trace::MaxHold => &self.max,
        };
        let m = columns.len();
        let n = src.len() as isize;
        for (c, col) in columns.iter_mut().enumerate() {
            let f0 = lo_hz + (hi_hz - lo_hz) * c as f64 / m as f64;
            let f1 = lo_hz + (hi_hz - lo_hz) * (c + 1) as f64 / m as f64;
            let a = ((f0 - self.start_hz) / self.bin_hz).floor() as isize;
            let b = (((f1 - self.start_hz) / self.bin_hz).ceil() as isize).max(a + 1);
            let (a, b) = (a.clamp(0, n), b.clamp(0, n));
            let q = src[a as usize..b as usize].iter().copied().max().unwrap_or(0);
            *col = dequantize(q).unwrap_or(f32::NEG_INFINITY);
        }
    }
}

/// One emission found in one chunk.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Detection {
    /// Midpoint of the peak-relative extent.
    pub centre_hz: f64,
    /// Extent where the spectrum is within `width_db` of the peak (or above
    /// the floor + 3 dB for weak signals).
    pub lo_hz: f64,
    pub hi_hz: f64,
    pub width_hz: f64,
    /// Width at 6 dB below the peak (the "shoulder"); `width_6db_hz /
    /// width_hz` is close to 1 for flat-topped digital carriers.
    pub width_6db_hz: f64,
    pub peak_hz: f64,
    pub peak_dbfs: f32,
    /// Peak minus the local noise floor.
    pub snr_db: f32,
    /// Local noise floor at the peak, dBFS/bin.
    pub floor_dbfs: f32,
    /// Spectral flatness over the 6 dB extent: 10*log10(geometric /
    /// arithmetic mean power). 0 = flat top.
    pub flatness_db: f32,
    /// The extent reaches the edge of the chunk's usable band or its DC gap:
    /// the emission continues outside this chunk.
    pub truncated: bool,
    /// Something at least [`IMAGE_MIN_DB`] stronger sits at the mirrored
    /// position about the hardware centre: this may be its IQ image.
    pub image_suspect: bool,
    /// A broad, low rise of the floor (wider than any plausible emission)
    /// with narrower emissions standing on it: noise structure. Those
    /// emissions are separate detections, measured against it.
    pub pedestal: bool,
}

/// An emission this much stronger at the mirrored frequency makes a
/// detection image-suspect (the HackRF rejects images by ~30-40 dB).
pub const IMAGE_MIN_DB: f32 = 20.0;

/// Reusable buffers for [`detect`].
#[derive(Clone, Debug, Default)]
pub struct DetectScratch {
    /// ~5 kHz average of the power ratio (residual decisions).
    sw: Vec<f64>,
    /// Level over the local floor for every bin of the last chunk (NaN
    /// outside the usable band and in the DC gap).
    over: Vec<f32>,
    floor_db: Vec<f32>,
    ratio: Vec<f64>,
    s3: Vec<f64>,
    s5: Vec<f64>,
    blocks: Vec<f32>,
    sel: Vec<f32>,
    ped: Vec<f64>,
    tmp: Vec<f64>,
    /// `sw` before any pedestal re-flooring (skirt test).
    sw0: Vec<f64>,
    /// Raster phase (centre of one channel modulo the raster), estimated by
    /// the [`Scanner`] from the data (the board's crystal offset moves it).
    raster_phase_hz: Option<f64>,
}

impl DetectScratch {
    /// Sets the channel-raster phase used to split unresolvable wide regions
    /// (see [`ScanConfig::channel_raster_hz`]); `None` disables the split.
    pub fn set_raster_phase(&mut self, phase_hz: Option<f64>) {
        self.raster_phase_hz = phase_hz;
    }

    /// Level over the local noise floor (dB) of every bin of the last chunk
    /// passed to [`detect`]; NaN outside the usable band and in the DC gap.
    pub fn over_floor_db(&self) -> &[f32] {
        &self.over
    }
}

/// Robust noise floor of a set of dB values: the 20th percentile of the
/// medians of segments of the input. Needs ~20% of the segments to be clean.
pub fn noise_floor(values: &[f32], scratch: &mut Vec<f32>) -> f32 {
    if values.is_empty() {
        return f32::NAN;
    }
    let seg = (values.len() / 64).clamp(8, 256).min(values.len());
    let mut medians: Vec<f32> = values
        .chunks(seg)
        .filter(|s| s.len() * 2 >= seg)
        .map(|s| median(s, scratch))
        .collect();
    let k = (medians.len() - 1) / 5;
    *medians.select_nth_unstable_by(k, |a, b| a.total_cmp(b)).1
}

fn median(v: &[f32], scratch: &mut Vec<f32>) -> f32 {
    scratch.clear();
    scratch.extend_from_slice(v);
    let mid = scratch.len() / 2;
    *scratch.select_nth_unstable_by(mid, |a, b| a.total_cmp(b)).1
}

/// Local floor (dB) for every bin of `db`: medians of ~25 kHz blocks, the
/// 20th percentile of those within +-500 kHz, interpolated between block
/// centres, plus the median-to-mean correction for `k` averaged frames.
/// Follows a sloped or rippled receiver floor and ignores occupied blocks.
fn local_floor(db: &[f32], bin_hz: f64, k: u32, out: &mut Vec<f32>, blocks: &mut Vec<f32>, sel: &mut Vec<f32>) {
    let n = db.len();
    out.clear();
    if n == 0 {
        return;
    }
    let b = ((25_000.0 / bin_hz).round() as usize).clamp(8, n.max(8));
    blocks.clear();
    for c in db.chunks(b) {
        blocks.push(median(c, sel));
    }
    let nb = blocks.len();
    let r = ((500_000.0 / (b as f64 * bin_hz)).round() as usize).max(3);
    // Median of the average of K periodograms vs its mean (Wilson-Hilferty).
    let corr = (-30.0 * (1.0 - 1.0 / (9.0 * k.max(1) as f64)).log10()) as f32;
    let mut local = Vec::with_capacity(nb);
    for i in 0..nb {
        let (a, e) = (i.saturating_sub(r), (i + r + 1).min(nb));
        sel.clear();
        sel.extend_from_slice(&blocks[a..e]);
        let q = (sel.len() - 1) / 5;
        local.push(*sel.select_nth_unstable_by(q, |x, y| x.total_cmp(y)).1 + corr);
    }
    for j in 0..n {
        // Block centres at (i + 0.5) * b.
        let x = (j as f64 + 0.5) / b as f64 - 0.5;
        let i0 = (x.floor().max(0.0) as usize).min(nb - 1);
        let i1 = (i0 + 1).min(nb - 1);
        let t = (x - i0 as f64).clamp(0.0, 1.0) as f32;
        out.push(local[i0] + (local[i1] - local[i0]) * t);
    }
}

fn box_smooth(x: &[f64], half: usize, out: &mut Vec<f64>) {
    let n = x.len();
    out.clear();
    out.resize(n, 0.0);
    let mut sum = 0.0;
    let mut cnt = 0usize;
    for v in &x[..half.min(n)] {
        sum += v;
        cnt += 1;
    }
    for i in 0..n {
        if i + half < n {
            sum += x[i + half];
            cnt += 1;
        }
        if i > half {
            sum -= x[i - half - 1];
            cnt -= 1;
        }
        out[i] = sum / cnt as f64;
    }
}

/// Splits `[s, e]` of `y` (linear) at valleys at least `depth` (ratio) below
/// both neighbouring significant peaks (topographic prominence).
fn split_at_valleys(y: &[f64], s: usize, e: usize, depth: f64) -> Vec<(usize, usize)> {
    let r = &y[s..=e];
    let n = r.len();
    if n < 3 {
        return vec![(s, e)];
    }
    let peaks = (0..n).filter(|&i| (i == 0 || r[i] >= r[i - 1]) && (i + 1 == n || r[i] > r[i + 1]));
    let mut keep = Vec::new();
    for pk in peaks {
        let h = r[pk];
        let (mut lo_l, mut lo_r) = (h, h);
        let (mut hl, mut hr) = (false, false);
        for i in (0..pk).rev() {
            if r[i] > h {
                hl = true;
                break;
            }
            lo_l = lo_l.min(r[i]);
        }
        for &v in &r[pk + 1..] {
            if v > h {
                hr = true;
                break;
            }
            lo_r = lo_r.min(v);
        }
        let base = match (hl, hr) {
            (true, true) => lo_l.max(lo_r),
            (true, false) => lo_l,
            (false, true) => lo_r,
            (false, false) => 0.0,
        };
        if base <= 0.0 || h >= base * depth {
            keep.push(pk);
        }
    }
    let mut out = Vec::with_capacity(keep.len());
    let mut start = 0;
    for w in keep.windows(2) {
        let cut = (w[0]..=w[1]).min_by(|&a, &b| r[a].total_cmp(&r[b])).unwrap_or(w[0]);
        out.push((s + start, s + cut));
        start = cut + 1;
    }
    out.push((s + start.min(n - 1), e));
    out
}

/// Splits `[s, e]` at shallow dips between two wide, strong shoulders:
/// adjacent 25 kHz carriers leave a gap narrower than an FFT bin, which the
/// window smears into a dip of only a few dB. A dip qualifies when the mean
/// of `w` bins on each side, starting 2 bins away (past the roll-off), is at
/// least [`DIP_DB`] above it and both sides are within 6 dB of the segment
/// peak. Recursive.
fn split_at_dips(y: &[f64], s: usize, e: usize, w: usize, out: &mut Vec<(usize, usize)>) {
    if e < s + 2 * w + 6 {
        out.push((s, e));
        return;
    }
    let peak = y[s..=e].iter().copied().fold(0.0, f64::max);
    let dip = 10f64.powf(DIP_DB / 10.0);
    let mut best: Option<(usize, f64)> = None;
    for v in s + w + 2..=e - w - 2 {
        if y[v] > y[v - 1] || y[v] > y[v + 1] {
            continue;
        }
        let l = y[v - 2 - w..v - 2].iter().sum::<f64>() / w as f64;
        let r = y[v + 3..v + 3 + w].iter().sum::<f64>() / w as f64;
        let side = l.min(r);
        if side >= peak / 4.0 && side >= dip * y[v] && best.is_none_or(|(_, d)| side / y[v] > d) {
            best = Some((v, side / y[v]));
        }
    }
    match best {
        Some((v, _)) => {
            split_at_dips(y, s, v, w, out);
            split_at_dips(y, v + 1, e, w, out);
        }
        None => out.push((s, e)),
    }
}

/// Dip between two strong shoulders that separates adjacent carriers (dB).
pub const DIP_DB: f64 = 5.0;

/// A rise of the floor wider than any plausible emission and at most this
/// high (dB, median) is a pedestal (noise structure) when narrower emissions
/// stand on it; higher, it is a block of contiguous channels.
pub const PEDESTAL_MAX_DB: f64 = 18.0;

/// A weak region at most this many plausible emissions wide may be split on
/// the channel raster (see `detect`).
pub const RASTER_SPLIT_MAX_EMISSIONS: usize = 4;

/// Converter noise (LSB RMS per component) implied by a mean floor in dBFS
/// per bin of an `n`-point spectrum with `window`.
fn noise_lsb(floor_dbfs: f32, n: usize, window: Window) -> f32 {
    let enbw = match window {
        Window::Hann => 1.5,
        Window::BlackmanHarris => 2.0044,
    };
    let p = 10f64.powf(floor_dbfs as f64 / 10.0) * n as f64 * 128.0 * 128.0 / enbw;
    (p / 2.0).sqrt() as f32
}

/// Upper-tail standard normal quantile for a small probability `p`
/// (Abramowitz-Stegun 26.2.23, |error| < 5e-4): returns z < 0 with P(Z < z) = p.
fn normal_quantile(p: f64) -> f64 {
    let t = (-2.0 * p.max(1e-300).ln()).sqrt();
    -(t - (2.515517 + 0.802853 * t + 0.010328 * t * t) / (1.0 + 1.432788 * t + 0.189269 * t * t + 0.001308 * t * t * t))
}

/// Valleys this deep (dB) separate two emissions.
pub const VALLEY_DB: f64 = 8.0;
/// A detection whose own peak is at least this much (dB) below a neighbour
/// it is not separated from by a [`VALLEY_DB`] valley is that neighbour's
/// skirt. Not less: a real adjacent TETRA carrier 15 dB weaker than its
/// neighbour shows no 8 dB valley either (see the UHF scene test).
pub const SKIRT_DB: f64 = 20.0;
/// Hysteresis: a detection seeded above the threshold extends down to this
/// many dB below it.
pub const HYSTERESIS_DB: f64 = 6.0;

/// Finds the emissions in one chunk (dBFS per bin, ascending, centre at
/// index N/2) and appends them to `out`. Returns the median local floor.
///
/// 1. Local noise floor per bin (see `local_floor`): follows the receiver's
///    uneven floor, so noise on a raised part of it is not "signal".
/// 2. Significance on a 3-bin average of power/floor: a detection is seeded
///    where it exceeds `threshold_db` and at least 6 standard deviations of
///    averaged noise (with `frames_averaged` frames), and extends down to
///    6 dB below the threshold (hysteresis: flanks stay attached instead of
///    breaking into fragments).
/// 3. Each extended region is split at valleys >= 8 dB below the peaks on
///    both sides (5-bin average): adjacent carriers become separate entries.
/// 4. Widths are measured relative to the peak (`width_db`, and 6 dB), not
///    at the threshold, so a strong carrier is not reported wider than it is.
pub fn detect(centre_hz: f64, spectrum: &[f32], cfg: &ScanConfig, scratch: &mut DetectScratch, out: &mut Vec<Detection>) -> f32 {
    let n = spectrum.len();
    if n < 16 {
        return f32::NAN;
    }
    let fs = cfg.sample_rate;
    let bin = fs / n as f64;
    let k = cfg.frames_averaged.max(1) as f64;
    // Blackman-Harris bins are correlated (ENBW ~2 bins): ~1.5 independent
    // values in a 3-bin average.
    let sigma3 = 1.0 / (k * 1.5).sqrt();
    let t_hi = 10f64.powf(cfg.threshold_db as f64 / 10.0).max(1.0 + 6.0 * sigma3);
    // A single bin may also seed a detection (narrow carriers lose up to
    // ~5 dB in the 3-bin average), at a level that averaged noise (an average
    // of K exponentials) exceeds in fewer than 1e-3 of the chunks:
    // Wilson-Hilferty quantile with z = 5.3 at N = 16384 bins.
    let z = -normal_quantile(1e-3 / n as f64);
    let wh = 1.0 / (9.0 * k);
    let t_raw = 10f64.powf(cfg.threshold_db as f64 / 10.0).max((1.0 - wh + z * wh.sqrt()).powi(3));
    let t_lo = (t_hi / 10f64.powf(HYSTERESIS_DB / 10.0)).max(1.0 + 3.0 * sigma3);
    let depth = 10f64.powf(VALLEY_DB / 10.0);
    let wl = 10f64.powf(cfg.width_db as f64 / 10.0);
    let freq = |i: usize| centre_hz + (i as f64 - n as f64 / 2.0) * bin;
    let first = out.len();
    let mut floors = Vec::new();
    scratch.over.clear();
    scratch.over.resize(n, f32::NAN);
    for (a, b) in usable_ranges(n, fs, cfg.usable_hz(), cfg.dc_hz()) {
        if b <= a + 8 {
            continue;
        }
        let db = &spectrum[a..b];
        let DetectScratch { sw, over, floor_db, ratio, s3, s5, blocks, sel, ped, tmp, sw0, raster_phase_hz } = scratch;
        local_floor(db, bin, cfg.frames_averaged, floor_db, blocks, sel);
        floors.extend_from_slice(floor_db);
        for ((o, &d), &f) in over[a..b].iter_mut().zip(db).zip(floor_db.iter()) {
            *o = d - f;
        }
        ratio.clear();
        // 10^(x/10) = e^(x ln10/10); f32 precision is ample at this level.
        ratio.extend(db.iter().zip(floor_db.iter()).map(|(&d, &f)| ((d - f) * 0.230_258_5).exp() as f64));
        box_smooth(ratio, 1, s3);
        box_smooth(ratio, 2, s5);
        box_smooth(ratio, ((2_500.0 / bin).round() as usize).max(2), sw);
        sw0.clear();
        sw0.extend_from_slice(sw);
        let m = db.len();
        let mut i = 0;
        while i < m {
            if s3[i] < t_hi && ratio[i] < t_raw {
                i += 1;
                continue;
            }
            // Extend the seed with hysteresis.
            let mut s = i;
            while s > 0 && s3[s - 1] >= t_lo {
                s -= 1;
            }
            let mut e = i;
            while e + 1 < m && s3[e + 1] >= t_lo {
                e += 1;
            }
            let dip_w = ((5_000.0 / bin).round() as usize).max(3);
            let mut segs = Vec::new();
            for (ss, ee) in split_at_valleys(s5, s, e, depth) {
                split_at_dips(s5, ss, ee, dip_w, &mut segs);
            }
            // A region wider than any emission plausible in the band is not
            // one emission. Narrow emissions standing on a broad, low pedestal
            // (noise structure) become their own detections, measured against
            // the pedestal; a block of contiguous channels (adjacent TETRA
            // carriers, too close for any valley) is split on the band's
            // channel raster. Otherwise it stays as found.
            let mut pedestals: Vec<(usize, usize, f64)> = Vec::new();
            if let Some(mw) = cfg.max_emission_hz {
                let wb = ((mw / bin).ceil() as usize).max(3);
                if segs.iter().any(|&(ss, ee)| ee + 1 - ss > wb) {
                    let mut resolved = Vec::with_capacity(segs.len() + 4);
                    for (ss, ee) in segs {
                        if ee + 1 - ss <= wb {
                            resolved.push((ss, ee));
                            continue;
                        }
                        // Pedestal: running median over one plausible emission
                        // width (a narrower emission does not move it),
                        // evaluated every few bins and interpolated.
                        let half = wb / 2;
                        let stride = (wb / 8).max(1);
                        ped.clear();
                        let mut knots: Vec<(usize, f64)> = Vec::new();
                        let mut x = ss;
                        loop {
                            let (a0, b0) = (x.saturating_sub(half).max(ss), (x + half).min(ee));
                            tmp.clear();
                            tmp.extend_from_slice(&ratio[a0..=b0]);
                            let mid = tmp.len() / 2;
                            knots.push((x, *tmp.select_nth_unstable_by(mid, f64::total_cmp).1));
                            if x == ee {
                                break;
                            }
                            x = (x + stride).min(ee);
                        }
                        for w in knots.windows(2) {
                            let ((x0, v0), (x1, v1)) = (w[0], w[1]);
                            for xx in x0..x1 {
                                ped.push(v0 + (v1 - v0) * (xx - x0) as f64 / (x1 - x0) as f64);
                            }
                        }
                        ped.push(knots.last().map(|k| k.1).unwrap_or(1.0));
                        tmp.clear();
                        tmp.extend_from_slice(ped);
                        let mid = tmp.len() / 2;
                        let ped_med = *tmp.select_nth_unstable_by(mid, f64::total_cmp).1;
                        let low = ped_med <= 10f64.powf(PEDESTAL_MAX_DB / 10.0);
                        // What stands on a pedestal must be carrier-like: a
                        // line >= 3 dB over its ~5 kHz surroundings (an AM
                        // carrier, a narrow emission), not a bump of the
                        // pedestal's own uneven shape.
                        let stands = (ss..=ee).any(|x| s3[x] >= t_hi && s3[x] >= t_hi * ped[x - ss].max(1.0) && ratio[x] >= 2.0 * sw[x]);
                        let peak5 = s5[ss..=ee].iter().copied().fold(0.0, f64::max);
                        if low && stands {
                            if ped_med >= t_hi {
                                pedestals.push((ss, ee, ped_med));
                            }
                            // Re-floor the region on the pedestal.
                            for x in ss..=ee {
                                let p = ped[x - ss].max(1.0);
                                ratio[x] /= p;
                                floor_db[x] += (10.0 * p.log10()) as f32;
                            }
                            for (h, dst) in [(1usize, &mut *s3), (2, &mut *s5), (((2_500.0 / bin).round() as usize).max(2), &mut *sw)] {
                                box_smooth(&ratio[ss..=ee], h, tmp);
                                dst[ss..=ee].copy_from_slice(tmp);
                            }
                            let mut x = ss;
                            while x <= ee {
                                if (s3[x] < t_hi && ratio[x] < t_raw) || ratio[x] < 2.0 * sw[x] {
                                    x += 1;
                                    continue;
                                }
                                let (mut s2, mut e2) = (x, x);
                                while s2 > ss && s3[s2 - 1] >= t_lo {
                                    s2 -= 1;
                                }
                                while e2 < ee && s3[e2 + 1] >= t_lo {
                                    e2 += 1;
                                }
                                for (a2, b2) in split_at_valleys(s5, s2, e2, depth) {
                                    split_at_dips(s5, a2, b2, dip_w, &mut resolved);
                                }
                                x = e2 + 1;
                            }
                        } else if let (Some(r), Some(ph), true) = (
                            cfg.channel_raster_hz,
                            *raster_phase_hz,
                            // Only where one raster cell is one emission (TETRA:
                            // 25 kHz cells in a 25 kHz band) and the block is a
                            // few channels wide or strong. Where the raster is
                            // finer than an emission (8.33 kHz in the airband)
                            // a cell boundary means nothing: an AM channel
                            // always shows its carrier, and adjacent channels
                            // without a valley between them do not occur; only
                            // carrier-like peaks over a pedestal (above) count.
                            cfg.channel_raster_hz.is_some_and(|r| r >= 0.9 * mw)
                                && (peak5 > 10f64.powf(PEDESTAL_MAX_DB / 10.0) || ee + 1 - ss <= RASTER_SPLIT_MAX_EMISSIONS * wb),
                        ) {
                            // Channel cells: centres at ph + k r.
                            let cell = |x: usize| ((freq(a + x) - ph) / r).round() as i64;
                            let mut merged: Vec<(usize, usize)> = Vec::new();
                            let mut cs = ss;
                            for x in ss..=ee {
                                if x == ee || cell(x + 1) != cell(cs) {
                                    merged.push((cs, x));
                                    cs = x + 1;
                                }
                            }
                            for (c0, c1) in merged {
                                if (c0..=c1).any(|y| s3[y] >= t_hi || ratio[y] >= t_raw) {
                                    resolved.push((c0, c1));
                                }
                            }
                        } else {
                            resolved.push((ss, ee));
                        }
                    }
                    segs = resolved;
                }
            }
            // Work list: segments, plus the residual parts of a segment
            // outside the extent of its main emission (a weaker carrier on
            // the shoulder of a stronger one).
            let mut work = segs;
            let run_first = out.len();
            let mut bins: Vec<(usize, usize, usize)> = Vec::new(); // lo, hi, peak (range indices)
            while let Some((ss, ee)) = work.pop() {
                let p = (ss..=ee).max_by(|&x, &y| s3[x].total_cmp(&s3[y])).unwrap_or(ss);
                if s3[p] < t_hi && !(ss..=ee).any(|x| ratio[x] >= t_raw) {
                    continue; // a flank piece without a peak of its own
                }
                let pr = (ss..=ee).max_by(|&x, &y| ratio[x].total_cmp(&ratio[y])).unwrap_or(p);
                let peak = ratio[pr];
                // Walk outwards on the raw ratio; stop where two consecutive
                // bins are below the level (noise-robust edge).
                let edge = |level: f64| {
                    let lv = level.max(2.0);
                    let mut lo = pr;
                    while lo > ss && !(ratio[lo - 1] < lv && (lo < ss + 2 || ratio[lo - 2] < lv)) {
                        lo -= 1;
                    }
                    let mut hi = pr;
                    while hi < ee && !(ratio[hi + 1] < lv && (hi + 2 > ee || ratio[hi + 2] < lv)) {
                        hi += 1;
                    }
                    (lo, hi)
                };
                let (lo, hi) = edge(peak / wl);
                let (lo6, hi6) = edge(peak / 4.0);
                let (mut ar, mut ge) = (0.0f64, 0.0f64);
                for &r in &ratio[lo6..=hi6] {
                    ar += r;
                    ge += r.ln();
                }
                let c6 = (hi6 - lo6 + 1) as f64;
                let flatness = 10.0 * ((ge / c6).exp() / (ar / c6)).log10();
                // Residuals: a part beyond the extent is a separate emission if
                // it reaches the seed level and its own maximum stands out on a
                // ~5 kHz average (>= 3 dB above the residual's inner end, not
                // within 2 bins of it): a weaker carrier on the shoulder of a
                // stronger one. Narrow lines on a hump (stereo pilot) do not
                // stand out on that average. A rejected residual that is wide
                // (>= 2x this extent) is this emission's own hump (a broadcast
                // station's programme under its carrier): the extent grows to
                // include it.
                let resid = |a0: usize, b0: usize, inner: usize| -> bool {
                    if b0 < a0 + 2 {
                        return false;
                    }
                    let q = (a0..=b0).max_by(|&x, &y| sw[x].total_cmp(&sw[y])).unwrap_or(a0);
                    let seeded = (a0..=b0).any(|x| s3[x] >= t_hi || ratio[x] >= t_raw);
                    if !(seeded && q.abs_diff(inner) > 2 && sw[q] >= 2.0 * sw[inner]) {
                        return false;
                    }
                    // Not a mere line: its peak must not stand out of its own
                    // ~5 kHz surroundings (a pilot line on a programme hump
                    // does), and it must be >= 3 kHz wide at -6 dB.
                    let r = (a0..=b0).max_by(|&x, &y| ratio[x].total_cmp(&ratio[y])).unwrap_or(a0);
                    if ratio[r] >= 2.0 * sw[r] {
                        return false;
                    }
                    let lv = ratio[r] / 4.0;
                    let (mut l, mut h) = (r, r);
                    while l > a0 && !(ratio[l - 1] < lv && (l < a0 + 2 || ratio[l - 2] < lv)) {
                        l -= 1;
                    }
                    while h < b0 && !(ratio[h + 1] < lv && (h + 2 > b0 || ratio[h + 2] < lv)) {
                        h += 1;
                    }
                    (h - l + 1) as f64 * bin >= 3_000.0
                };
                let main = hi - lo + 1;
                let (mut lo, mut hi) = (lo, hi);
                let left = lo > ss + 2 && resid(ss, lo - 2, lo - 2);
                let right = hi + 2 < ee && resid(hi + 2, ee, hi + 2);
                // Residuals on both sides at mirrored positions and similar
                // levels are this emission's sidebands (stereo pilot on the
                // programme hump), not neighbours.
                let argmax = |a0: usize, b0: usize| (a0..=b0).max_by(|&x, &y| ratio[x].total_cmp(&ratio[y])).unwrap_or(a0);
                let mirrored = left && right && {
                    let (rl, rr) = (argmax(ss, lo - 2), argmax(hi + 2, ee));
                    let (dl, dr) = (pr - rl, rr - pr);
                    dl.abs_diff(dr) <= 2 && (ratio[rl] / ratio[rr]).max(ratio[rr] / ratio[rl]) <= 4.0
                };
                let mut push_resid = Vec::new();
                if lo > ss + 2 {
                    if left && !mirrored {
                        push_resid.push((ss, lo - 2));
                    } else if mirrored || lo - ss >= 2 * main {
                        lo = ss;
                    }
                }
                if hi + 2 < ee {
                    if right && !mirrored {
                        push_resid.push((hi + 2, ee));
                    } else if mirrored || ee - hi >= 2 * main {
                        hi = ee;
                    }
                }
                let (flo, fhi) = (freq(a + lo) - bin / 2.0, freq(a + hi) + bin / 2.0);
                // Centre from the -6 dB extent: the skirts (and anything on
                // them) do not bias it.
                let c6lo = freq(a + lo6) - bin / 2.0;
                let c6hi = freq(a + hi6) + bin / 2.0;
                out.push(Detection {
                    centre_hz: (c6lo + c6hi) / 2.0,
                    lo_hz: flo,
                    hi_hz: fhi,
                    width_hz: fhi - flo,
                    width_6db_hz: (hi6 - lo6 + 1) as f64 * bin,
                    peak_hz: freq(a + pr),
                    peak_dbfs: db[pr],
                    snr_db: db[pr] - floor_db[pr],
                    floor_dbfs: floor_db[pr],
                    flatness_db: flatness as f32,
                    truncated: lo == 0 || hi + 1 == m,
                    image_suspect: {
                        let gi = a + pr;
                        let mi = n as isize - gi as isize;
                        (mi - 2..=mi + 2).any(|x| x >= 0 && (x as usize) < n && spectrum[x as usize] >= db[pr] + IMAGE_MIN_DB)
                    },
                    pedestal: false,
                });
                bins.push((lo, hi, pr));
                work.extend(push_resid);
            }
            // Sidebands: a weaker piece whose peak is a line (>= 3 dB above
            // its ~5 kHz surroundings), within half the widest plausible
            // emission of a stronger detection, with a matching line at the
            // mirrored offset, belongs to that detection: the stereo pilot
            // at +-19 kHz of a broadcast carrier (alone in quiet passages, or
            // on top of the programme hump), or the tones of a modulated carrier.
            let max_half = cfg.max_emission_hz.unwrap_or(DEFAULT_MAX_EMISSION_HZ) / 2.0;
            let nd = bins.len();
            let mut order: Vec<usize> = (0..nd).collect();
            order.sort_by(|&x, &y| ratio[bins[y].2].total_cmp(&ratio[bins[x].2]));
            let mut gone = vec![false; nd];
            let line = |x: usize| ratio[x] >= 2.0 * sw[x];
            for &c in &order {
                if gone[c] {
                    continue;
                }
                for &p in &order {
                    if p == c || gone[p] {
                        continue;
                    }
                    let (pc, pp) = (bins[c].2, bins[p].2);
                    let dist = pc.abs_diff(pp);
                    if dist < 3 || dist as f64 * bin > max_half || ratio[pp] * 4.0 > ratio[pc] || !line(pp) {
                        continue;
                    }
                    let mirror = 2 * pc as isize - pp as isize;
                    if mirror < 2 || mirror + 2 >= m as isize {
                        continue;
                    }
                    let mirror = mirror as usize;
                    let Some(mx) = (mirror - 2..=mirror + 2).find(|&x| line(x) && ratio[x] >= 0.25 * ratio[pp] && ratio[x] * 4.0 >= ratio[pp] * 0.0625) else {
                        continue;
                    };
                    gone[p] = true;
                    bins[c].0 = bins[c].0.min(bins[p].0);
                    bins[c].1 = bins[c].1.max(bins[p].1);
                    // The piece holding the mirrored line, if separate.
                    for q in 0..nd {
                        if q != c && !gone[q] && bins[q].0 <= mx && mx <= bins[q].1 && ratio[bins[q].2] * 4.0 <= ratio[pc] {
                            gone[q] = true;
                            bins[c].0 = bins[c].0.min(bins[q].0);
                            bins[c].1 = bins[c].1.max(bins[q].1);
                        }
                    }
                }
            }
            let mut kept = Vec::with_capacity(nd);
            for (j, d) in out.drain(run_first..).enumerate() {
                if gone[j] {
                    continue;
                }
                let (l, h, _) = bins[j];
                let (flo, fhi) = (freq(a + l) - bin / 2.0, freq(a + h) + bin / 2.0);
                if flo < d.lo_hz || fhi > d.hi_hz {
                    kept.push(Detection { lo_hz: flo, hi_hz: fhi, width_hz: fhi - flo, truncated: d.truncated || l == 0 || h + 1 == m, ..d });
                } else {
                    kept.push(d);
                }
            }
            // A sliver of one or two bins touching a much stronger detection
            // (>= 10 dB) is that detection's skirt cut off by a valley or a
            // raster boundary, not an emission.
            {
                let others: Vec<(f64, f64, f32)> = kept.iter().map(|d| (d.lo_hz, d.hi_hz, d.snr_db)).collect();
                kept.retain(|d| {
                    d.width_hz > 2.5 * bin
                        || !others.iter().any(|&(lo, hi, snr)| snr >= d.snr_db + 10.0 && lo <= d.hi_hz + 1.5 * bin && hi >= d.lo_hz - 1.5 * bin)
                });
            }
            // On a broad rise of the floor (the board's humps), only what
            // stands out of it is an emission: a detection is measured
            // against the median level within +-2 plausible emissions around
            // its peak and dropped if it does not reach the seed level over
            // that pedestal (texture of the rise, which both tunings show at
            // the same RF and which would otherwise be "corroborated"). Not
            // where one raster cell is one emission (TETRA): there the
            // "surroundings" of a carrier are its neighbouring carriers, and
            // blocks are split on the raster instead. A detection wider than
            // plausible is the rise itself (noise structure) and stays.
            if let Some(mw) = cfg.max_emission_hz.filter(|&mw| cfg.channel_raster_hz.is_none_or(|r| r < 0.9 * mw)) {
                let hw = ((2.0 * mw / bin).round() as usize).max(4);
                kept.retain_mut(|d| {
                    if d.pedestal || d.width_hz > mw {
                        return true;
                    }
                    let pr = (((d.peak_hz - centre_hz) / bin + n as f64 / 2.0).round() as isize - a as isize).clamp(0, m as isize - 1) as usize;
                    let (w0, w1) = (pr.saturating_sub(hw), (pr + hw).min(m - 1));
                    tmp.clear();
                    tmp.extend_from_slice(&ratio[w0..=w1]);
                    let mid = tmp.len() / 2;
                    let ped = *tmp.select_nth_unstable_by(mid, f64::total_cmp).1;
                    if ped < 2.0 {
                        return true;
                    }
                    let avg3 = (ratio[pr.saturating_sub(1)] + ratio[pr] + ratio[(pr + 1).min(m - 1)]) / 3.0;
                    if avg3 < t_hi * ped && ratio[pr] < t_raw * ped {
                        return false;
                    }
                    let pdb = (10.0 * ped.log10()) as f32;
                    d.snr_db -= pdb;
                    d.floor_dbfs += pdb;
                    true
                });
            }
            // Skirts: a detection without a peak of its own standing out of
            // the slope of a much stronger neighbour is that neighbour's skirt
            // (transmitter sidebands of a strong carrier stay ~35 dB down for
            // ~100 kHz and get cut into pieces by the raster split, the
            // residual logic or dips of the skirt near the threshold). Its own
            // peak is its highest local maximum of the ~5 kHz average (a point
            // on the slope towards the neighbour is not one); it is a skirt
            // when, walking from it towards a point >= SKIRT_DB stronger, the
            // level never drops VALLEY_DB below it. A weaker carrier beside a
            // strong one is separated from it by such a valley. The walk ends
            // at the first such valley, so it stays short in the noise.
            {
                let skirt = 10f64.powf(SKIRT_DB / 10.0);
                let to_bin = |hz: f64| (((hz - centre_hz) / bin + n as f64 / 2.0).round() as isize - a as isize).clamp(0, m as isize - 1) as usize;
                let v = |x: usize| sw0[x];
                let others: Vec<(f64, f64)> = kept.iter().map(|d| (d.lo_hz, d.hi_hz)).collect();
                kept.retain(|d| {
                    if d.pedestal {
                        return true;
                    }
                    let (l, h) = (to_bin(d.lo_hz + bin / 2.0), to_bin(d.hi_hz - bin / 2.0));
                    let local_max = |x: usize| (x == 0 || v(x) >= v(x - 1)) && (x + 1 == m || v(x) >= v(x + 1));
                    let q = match (l..=h).filter(|&x| local_max(x)).max_by(|&x, &y| v(x).total_cmp(&v(y))) {
                        Some(q) => q,
                        None => {
                            // No local maximum inside: climb from its highest
                            // point to the maximum it lies under. Inside another
                            // detection, this is a piece of that one's slope (a
                            // carrier's edge cut off by a raster boundary);
                            // otherwise it is the smoothed top of a narrow line.
                            let mut x = (l..=h).max_by(|&x, &y| v(x).total_cmp(&v(y))).unwrap_or(l);
                            while !local_max(x) {
                                x = if x > 0 && v(x - 1) > v(x) { x - 1 } else { x + 1 };
                            }
                            let f = freq(a + x);
                            if others.iter().any(|&(lo, hi)| (lo != d.lo_hz || hi != d.hi_hz) && f >= lo && f <= hi) {
                                return false;
                            }
                            x
                        }
                    };
                    let top = v(q);
                    // true: a point >= SKIRT_DB above is reached before any
                    // valley VALLEY_DB below the top.
                    let slope_of_stronger = |path: &mut dyn Iterator<Item = usize>| {
                        for x in path {
                            if v(x) >= skirt * top {
                                return true;
                            }
                            if v(x) * depth <= top {
                                return false;
                            }
                        }
                        false
                    };
                    !(slope_of_stronger(&mut (0..q).rev()) || slope_of_stronger(&mut (q + 1..m)))
                });
            }
            out.extend(kept);
            for (ss, ee, level) in pedestals {
                let (flo, fhi) = (freq(a + ss) - bin / 2.0, freq(a + ee) + bin / 2.0);
                let mid = (ss + ee) / 2;
                let snr = (10.0 * level.log10()) as f32;
                out.push(Detection {
                    centre_hz: (flo + fhi) / 2.0,
                    lo_hz: flo,
                    hi_hz: fhi,
                    width_hz: fhi - flo,
                    width_6db_hz: fhi - flo,
                    peak_hz: freq(a + mid),
                    peak_dbfs: floor_db[mid],
                    snr_db: snr,
                    floor_dbfs: floor_db[mid] - snr,
                    flatness_db: 0.0,
                    truncated: ss == 0 || ee + 1 == m,
                    image_suspect: false,
                    pedestal: true,
                });
            }
            i = e + 1;
        }
    }
    let _ = first;
    if floors.is_empty() {
        return f32::NAN;
    }
    let mid = floors.len() / 2;
    *floors.select_nth_unstable_by(mid, |a, b| a.total_cmp(b)).1
}

/// Without band information, the widest emission considered when grouping
/// sidebands (a broadcast FM station).
pub const DEFAULT_MAX_EMISSION_HZ: f64 = 250_000.0;


/// What the application found out about a logged signal.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Identification {
    pub kind: SignalKind,
    pub confidence: f32,
    /// True when measured by the classifier on the signal's IQ; false when
    /// only suggested (e.g. from the band plan).
    pub measured: bool,
}

/// Which logged signals deserve an identification dwell: continuous,
/// flat-topped carriers about one 25 kHz channel wide (TETRA-like). All the
/// criteria live here; widths are the peak-relative widths of the detector.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DwellCriteria {
    /// Width at `ScanConfig::width_db` (15 dB) below the peak.
    pub min_width_hz: f64,
    pub max_width_hz: f64,
    /// `width_6db_hz / width_hz` at least this: flat top, steep sides
    /// (an RRC alpha = 0.35 carrier reads ~0.88; speech FM/AM far less).
    pub min_shoulder_ratio: f64,
    /// Seen in at least this many passes ...
    pub min_hits: u32,
    /// ... and in at least this fraction of the passes since first seen
    /// (real carriers miss a pass now and then: retune transients, bursts).
    pub min_pass_fraction: f64,
}

impl Default for DwellCriteria {
    fn default() -> Self {
        DwellCriteria { min_width_hz: 17_000.0, max_width_hz: 28_000.0, min_shoulder_ratio: 0.7, min_hits: 2, min_pass_fraction: 0.75 }
    }
}

/// Probable receiver artefacts (flags; the log keeps the entries).
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Artefact {
    /// Narrow line on an exact multiple of half the scan's sample rate
    /// (see [`SpurCriteria`]). These sit at fixed absolute frequencies for a
    /// given sample rate: no cross-sweep test can catch them.
    SampleRateMultiple { multiple_hz: f64 },
    /// Seen by only one of the two sweeps, in at least [`CENTRE_RELATIVE_MIN_PASSES`]
    /// passes and never by both, although both looked at that frequency:
    /// it moves with the hardware centre (spur at a fixed offset from the LO,
    /// IQ-imbalance image of a strong signal, residual DC/LO leakage).
    CentreRelative,
    /// The application re-observed it with a different sample rate and
    /// hardware centre and it moved or vanished ([`InternalCheck::Internal`]).
    Internal,
    /// Every sighting had a much stronger emission at its mirrored position
    /// about the hardware centre: an IQ image (see [`IMAGE_MIN_DB`]).
    Image,
    /// Member of a harmonic comb: one of at least [`CombCriteria::min_members`]
    /// persistent emissions of similar shape on integer multiples of a common
    /// fundamental (board: ~2.3123 MHz, harmonics 52-59 in the airband,
    /// drifting ~0.1% with temperature).
    Comb { fundamental_hz: f64, harmonic: u32 },
}

/// Harmonic-comb criteria (see [`Artefact::Comb`]). All in one place.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CombCriteria {
    pub min_members: usize,
    /// Lowest fundamental considered (below, coincidences become likely).
    pub min_fundamental_hz: f64,
    /// A member's centre is within this of its harmonic of the fitted
    /// fundamental (the members wander together, a few kHz between passes).
    pub tolerance_hz: f64,
    /// Always on: seen in at least this fraction of the looks.
    pub min_seen_fraction: f64,
    /// Similar shape: widths within this factor of the members' median.
    pub width_ratio: f64,    /// Distinct harmonics present / harmonics spanned, at least this.
    pub min_density: f64,
}

impl Default for CombCriteria {
    fn default() -> Self {
        CombCriteria { min_members: 3, min_fundamental_hz: 1_000_000.0, tolerance_hz: 15_000.0, min_seen_fraction: 0.6, width_ratio: 2.5, min_density: 0.6 }
    }
}

/// Broad, low-contrast, persistent rises of the floor (the board shows humps
/// ~0.5 MHz apart from interference conducted over USB, and wide images of
/// the FM band) are "noise structure", not signals. All criteria here.
///
/// A genuine wide signal is protected by the band information: an entry is
/// noise structure only if it is wider than `width_factor` x the widest
/// emission plausible in the band (passed by the caller from its band plan)
/// *and* its contrast is low. DAB (1.5 MHz) in a band where 1.6 MHz is
/// plausible, or a broadcast station (200 kHz) in the FM band, is never
/// caught. Without band information nothing is classified as noise structure.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct NoiseStructureCriteria {
    /// Wider than this many plausible emissions and low in contrast ...
    pub width_factor: f64,
    /// Highest peak SNR seen at most this (dB): a rise of the floor, not a
    /// carrier (the maximum over sightings of a ~12 dB hump reaches ~16 dB).
    pub max_contrast_db: f32,
    /// ... or wider than this many, whatever the contrast: the scanner
    /// splits what can be split (valleys, pedestals, the channel raster), so
    /// what is left this wide cannot be one plausible emission.
    pub always_factor: f64,
    /// ... up to this contrast (dB): a block this strong is a cluster of
    /// carriers the scanner could not resolve, not a rise of the floor.
    pub always_max_contrast_db: f32,
}

impl Default for NoiseStructureCriteria {
    fn default() -> Self {
        NoiseStructureCriteria { width_factor: 1.1, max_contrast_db: 18.0, always_factor: 1.5, always_max_contrast_db: 30.0 }
    }
}

/// How an entry should be presented.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum EntryClass {
    Emission,
    /// See [`NoiseStructureCriteria`].
    NoiseStructure,
    Artefact(Artefact),
}

/// Distance within which a narrow line near a multiple of half a sample
/// rate is suspicious (the board shows internal lines 16-32 kHz from
/// multiples of 8 MHz).
pub const SAMPLE_RATE_SUSPICION_HZ: f64 = 50_000.0;

/// The multiple of `rate / 2` nearest to `freq`, if within `within_hz`.
pub fn near_sample_rate_multiple(freq: f64, rate: f64, within_hz: f64) -> Option<f64> {
    if rate <= 0.0 {
        return None;
    }
    let step = rate / 2.0;
    let m = (freq / step).round() * step;
    ((freq - m).abs() <= within_hz).then_some(m)
}

/// Of the `candidates` sample rates, the one whose multiples of rate/2 lie
/// farthest from `freq`: re-observing a line at a rate with a multiple close
/// to it can show the same internal line again and "verify" it as real.
pub fn pick_reobservation_rate(freq: f64, candidates: &[f64]) -> Option<f64> {
    let d = |r: f64| {
        let step = r / 2.0;
        (freq - (freq / step).round() * step).abs()
    };
    candidates.iter().copied().filter(|&r| r > 0.0).max_by(|&a, &b| d(a).total_cmp(&d(b)))
}

/// Outcome of the application's re-observation of a persistent narrow line
/// with a different sample rate and hardware centre (internal lines move by
/// up to ~30 kHz or vanish; real transmitters stay put).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum InternalCheck {
    #[default]
    NotChecked,
    VerifiedReal,
    Internal,
}

/// Which entries deserve the re-observation check. All criteria live here.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct InternalCheckCriteria {
    /// Peak-relative width at most this (internal lines are narrow).
    pub max_width_hz: f64,
    /// Seen in at least this fraction of the chunks that looked at it.
    pub min_seen_fraction: f64,
    /// ... and in at least this many chunks ...
    pub min_observations: u32,
    /// ... and in at least this fraction of the passes since first seen
    /// (always on: an internal line does not miss passes).
    pub min_pass_fraction: f64,
}

impl Default for InternalCheckCriteria {
    fn default() -> Self {
        // Board: the internal family (121.1689, 124.7695 ... MHz) is seen in
        // 90-96% of observations, in practically every pass; genuine ATC
        // channels in 1-40% (a busy one can reach 75-80% of a short scan's
        // looks by chance, but keyed in whole passes, it misses passes).
        InternalCheckCriteria { max_width_hz: 8_000.0, min_seen_fraction: 0.7, min_observations: 3, min_pass_fraction: 0.85 }
    }
}

/// Which intermittent lines get a re-observation (see
/// [`SignalLog::intermittent_check_candidates`]). All criteria here.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct IntermittentCheckCriteria {
    /// Narrow (board: 127.605 and 127.899 measure 6-11 kHz).
    pub max_width_hz: f64,
    /// Strong: weak lines are not worth a retune.
    pub min_snr_db: f32,
    /// Seen in this many passes, by both tunings in this many.
    pub min_hits: u32,
    pub min_corroborated: u32,
}

impl Default for IntermittentCheckCriteria {
    fn default() -> Self {
        IntermittentCheckCriteria { max_width_hz: 12_000.0, min_snr_db: 25.0, min_hits: 3, min_corroborated: 2 }
    }
}

/// How sure the log is that an entry is a real emission.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Confidence {
    /// One marginal observation: shown on request.
    Unconfirmed,
    /// Seen in two or more chunks, or once strongly (see [`Confidence`] rule
    /// in `LogEntry::confidence`).
    Confirmed,
}

/// A copy one sample rate away is at least this much weaker than its
/// source (dB): board 20 dB (107.9 -> 127.9 MHz), simulator about 27 dB.
pub const COPY_UNDER_SOURCE_DB: f32 = 10.0;
/// Matching tolerance of the shifted peak against the source's extent, Hz.
pub const COPY_TOLERANCE_HZ: f64 = 2_000.0;

/// A single observation this far above the floor confirms on its own.
pub const CONFIRM_SINGLE_SNR_DB: f32 = 15.0;
/// Passes with a corroborating look by another tuning that confirm an entry.
pub const CONFIRM_CORROBORATED: u32 = 2;
/// Contradicted in at least this many passes, and at least this many times
/// as often as corroborated: tied to the tuning (an artefact).
pub const TUNING_TIED_MIN: u32 = 3;
pub const TUNING_TIED_RATIO: u32 = 3;
/// A sweep that sees a line in at least this fraction of its looks sees it
/// steadily (the centre-relative rule); under it in both sweeps, the line
/// comes and goes.
pub const CENTRE_RELATIVE_SEEN_FRACTION: f64 = 0.6;
/// A line at least this far over the floor does not flicker around the
/// detection threshold: when it is seen only now and then, it is on and off
/// (dB). The intermittent re-observation's default strength.
pub const STRONG_BURST_SNR_DB: f32 = 25.0;
/// A burst is seen in under this fraction of the passes since it first
/// appeared; a copy of a steady station comes back in every pass.
pub const BURST_PASS_FRACTION: f64 = 0.6;

/// Observations (chunks with a detection) that confirm a marginal entry.
pub const CONFIRM_OBSERVATIONS: u32 = 2;

/// A look by another tuning at most this far over its floor (dB) shows
/// nothing there (averaged noise reaches ~2 dB in the few bins inspected).
pub const FLOOR_LOOK_DB: f32 = 3.0;
/// Another tuning's level within this of a sighting's corroborates it; this
/// much lower contradicts it (dB). See `Scanner::cross_look`.
pub const CORROBORATE_DB: f32 = 6.0;
pub const CONTRADICT_DB: f32 = 10.0;
/// ... and at most this far below the detection threshold (dB): a weak
/// rise of the floor at the same RF (4-6 dB) is not a second sighting.
pub const CORROBORATE_BELOW_THRESHOLD_DB: f32 = 3.0;

/// Channel spacing assumed when the band has no raster and its widest
/// plausible emission is wider than [`WIDEST_CHANNEL_HZ`].
pub const DEFAULT_CHANNEL_HZ: f64 = 25_000.0;

/// Widest single channel (broadcast FM with its pilot sidebands); a widest
/// plausible emission beyond it says nothing about channel spacing.
pub const WIDEST_CHANNEL_HZ: f64 = 400_000.0;
/// Without a raster, a detection joins an entry by centre only at widths
/// within this ratio
/// (the same emission measured in passes with and without its modulation).
pub const SAME_EMISSION_WIDTH_RATIO: f64 = 3.0;

/// Entries are compared as possible duplicates only when their widths are
/// within this ratio.
pub const DUPLICATE_WIDTH_RATIO: f64 = 1.5;

/// Two channel-sized sightings whose peaks are this close are one carrier,
/// bare or modulated. Measured on the 140-175 MHz board dumps: the peak of
/// a modulated NFM sighting sits within 2 kHz of its bare carrier in 99.4 %
/// of 2180 sightings (max 3 kHz); neighbours on the 12.5 kHz raster are
/// 11-13 kHz apart.
pub const SAME_CARRIER_HZ: f64 = 3_000.0;

/// Without a raster, in a range whose widest plausible emission is wider
/// than any channel: sightings up to this width are one carrier, bare or
/// modulated; wider ones are humps. Measured on the 140-175 MHz board dumps:
/// sightings whose peak is on a known carrier are 4-15.9 kHz wide (2178 of
/// 2180), humps holding a carrier 22-40 kHz, nothing in between.
pub const WIDEST_CARRIER_HZ: f64 = 16_000.0;

/// Two sightings wider than a channel (humps, comb harmonics) are the same
/// hump when they overlap by this fraction of the narrower one.
pub const SAME_HUMP_OVERLAP: f64 = 0.05;

/// Round 7: an entry whose -6 dB width was at most this fraction of the
/// widest plausible emission, with more contrast than the noise-structure
/// limit, was classed as a carrier with its skirt. Since round 8 such a
/// carrier is logged as an entry of its own (see `SignalLog::carrier_of`)
/// and the region around it is noise structure; kept for API stability.
pub const CARRIER_6DB_FRACTION: f64 = 0.5;

/// A verdict "real" stays on an entry whose peak is within this of the
/// frequency it was given at (two FFT bins of jitter, see `SAME_LINE_HZ`).
pub const VERDICT_PEAK_HZ: f64 = 2.0 * SAME_LINE_HZ;


/// Two plausible entries overlapping by this fraction of the narrower one's
/// width are one emission logged twice (adjacent channels barely overlap).
pub const DUPLICATE_OVERLAP: f64 = 0.6;

/// The same-peak test applies to lines (narrow entries) only: the peak of a
/// flat-topped carrier wanders across its top.
pub const LINE_MAX_WIDTH_HZ: f64 = 8_000.0;

/// Two peaks this close are the same line (a few FFT bins at 20 MS/s).
pub const SAME_LINE_HZ: f64 = 1_500.0;

/// Seen in at least this fraction of looks, a narrow entry is established:
/// an unresolved wide detection over it does not absorb it.
pub const ESTABLISHED_SEEN_FRACTION: f64 = 0.05;

/// Passes with a one-sweep-only sighting needed to call an entry centre-relative.
pub const CENTRE_RELATIVE_MIN_PASSES: u32 = 2;

/// A signal in the scan log.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LogEntry {
    /// Stable identifier (survives merges of other entries).
    pub id: u32,
    pub centre_hz: f64,
    pub lo_hz: f64,
    pub hi_hz: f64,
    /// Peak-relative width (see [`Detection`]) in the latest pass.
    pub width_hz: f64,
    pub width_6db_hz: f64,
    /// Frequency of the strongest bin in the latest pass.
    pub peak_hz: f64,
    /// Highest peak seen.
    pub peak_dbfs: f32,
    /// Highest SNR seen.
    pub snr_db: f32,
    /// SNR in the most recent pass it was seen in.
    pub last_snr_db: f32,
    /// Number of passes in which it was seen.
    pub hits: u32,
    /// Passes closed since it was first seen, that one included (set at the
    /// end of each pass; 0 until its first pass closes).
    pub age_passes: u32,
    pub first_pass: u32,
    pub last_pass: u32,
    /// Flatness of the widest detection in the latest pass.
    pub flatness_db: f32,
    pub identification: Option<Identification>,
    /// Results of the identification snapshots (see [`crate::ident`]).
    pub tally: crate::ident::Tally,
    /// Set when the entry is a narrow line on a multiple of half the sample rate.
    pub sample_rate_multiple_hz: Option<f64>,
    /// Set when the entry is a narrow line on a multiple of 0.5 MHz (note only).
    pub round_multiple_hz: Option<f64>,
    /// Chunks in which it was detected / chunks whose usable band covered
    /// it (since first seen). `observations / looked` is how persistent it is.
    pub observations: u32,
    pub looked: u32,
    /// Sightings that were image-suspect (see [`Detection::image_suspect`]).
    pub image_observations: u32,
    /// Widest peak-relative width seen in any sighting.
    pub widest_hz: f64,
    /// The same per sweep (index 0 main, 1 staggered).
    pub observations_by_sweep: [u32; 2],
    pub looked_by_sweep: [u32; 2],
    /// Narrow line within [`SAMPLE_RATE_SUSPICION_HZ`] of a multiple of half
    /// the scan's sample rate (but outside the flag tolerance): suspicious,
    /// proposed for re-observation even if not very persistent.
    pub near_sample_rate_multiple_hz: Option<f64>,
    /// Outcome of the application's re-observation check.
    pub internal_check: InternalCheck,
    /// Peak input-referred level (dBFS minus the nominal gain of the chunk),
    /// when the chunk gains were given; otherwise NaN.
    pub peak_input_dbfs: f32,
    /// Passes in which both sweeps saw it / only one sweep saw it although
    /// both covered its frequency.
    pub sweeps_both: u32,
    pub sweeps_single: u32,
    /// A pedestal (see [`Detection::pedestal`]): always noise structure.
    pub pedestal: bool,
    /// Frequency the identification was measured at (the entry's centre when
    /// it was stored): if the entry later splits, the identification follows
    /// the piece that holds this frequency.
    pub identified_at_hz: Option<f64>,
    /// Peak frequency the re-observation verdict was given at: a verdict
    /// "real" follows the entry whose peak is there (see `end_pass`).
    pub checked_at_hz: Option<f64>,
    /// Sweeps that saw it in `mask_pass` (bit 0 = main, bit 1 = staggered).
    sweep_mask: u8,
    mask_pass: u32,
    truncated: bool,
    /// Index of the last chunk that counted as an observation.
    last_chunk: u64,
    /// Centre of the -6 dB extent of the latest detection (robust against
    /// skirts that vary from chunk to chunk; used to tell neighbours apart).
    centre6_hz: f64,
    /// Harmonic-comb membership from the latest fit: (fundamental, harmonic).
    pub comb: Option<(f64, u32)>,
    /// Passes in which another tuning of the same pass saw it too at the
    /// same RF (corroborated), or showed the floor there (contradicted).
    /// See [`SignalLog::note_cross_look`].
    pub corroborated: u32,
    pub contradicted: u32,
    /// Consecutive passes with a sighting: current run and longest.
    run: u32,
    pub longest_run: u32,
    /// Confirmation follows the cross-tuning counts (set by the [`Scanner`]).
    cross_tuning: bool,
    /// Wider than a channel, its peak on a carrier listed on its own (set at
    /// the end of each pass).
    on_carrier: bool,
    /// Set by the application for live sources (see
    /// [`SignalLog::set_verify_required`]): it shows an entry as confirmed
    /// only once the re-observation verified it real. Not used here.
    pub verify_required: bool,
    /// Set by the application: the re-observation of this entry was tried
    /// the allowed number of times and never gave a verdict (the entry was
    /// not visible when looked at again); it is not proposed again. Not
    /// used here.
    pub check_abandoned: bool,
    /// Centre of a much stronger logged emission exactly one scan sample
    /// rate away (see [`SignalLog::mark_copies`]): if this entry is a
    /// receiver artefact, it is that emission's copy. Set at each pass end.
    pub copy_of_hz: Option<f64>,
    /// A small device of the 433 / 868 MHz bands read by the scan's
    /// listening (see [`Device`]): the row is that device, whatever the
    /// spectrum said.
    pub device: Option<Device>,
}

/// A small device (sensor, remote, data link) heard by the scan's listening
/// in the 433 / 868 MHz bands: one per protocol and decoded centre (within
/// [`DEVICE_SAME_HZ`]).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Device {
    /// Decoder that read it (`ism::proto` name); for unrecognised pulses,
    /// [`Device::PULSES`].
    pub protocol: &'static str,
    /// Remote controls: the last two hex digits of the code (the only part
    /// ever shown).
    pub remote_tail: Option<u8>,
    /// Decoded centre (mean of the frames) and occupied band (widest burst).
    pub centre_hz: f64,
    pub band_hz: f64,
    /// Valid frames, passes with a valid frame, first and last of them.
    pub frames: u32,
    pub passes: u32,
    pub first_pass: u32,
    pub last_pass: u32,
    /// Listening centres (bit 0: the first, bit 1: the second) whose passes
    /// gave a valid frame: both = confirmed (a receiver copy moves with the
    /// centre, a device does not).
    pub centre_mask: u8,
    /// LoRa: a packet with a valid CRC was read.
    pub proven: bool,
    /// Strongest burst over the floor (dB).
    pub snr_db: f32,
    /// Byte-identical frames at the same instant on a stronger device:
    /// this one is its receiver copy (that device's centre).
    pub copy_of_hz: Option<f64>,
    /// Entry that shows it (log-internal).
    entry_id: Option<u32>,
}

/// Two frames of one protocol closer than this are one device (Hz).
pub const DEVICE_SAME_HZ: f64 = 15_000.0;
/// Half width of the row of a narrow device (Hz).
const DEVICE_MIN_HALF_HZ: f64 = 7_500.0;
/// LoRa packets sweep their whole channel: a line of the spectrum narrower
/// than this inside it is something else (Hz).
const LORA_LINE_HZ: f64 = 25_000.0;

impl Device {
    /// Protocol of the bursts of an emitter no decoder recognised.
    pub const PULSES: &'static str = "pulses not recognised";

    /// LoRa packets on a known channel (see [`crate::lora`]): a header with
    /// a valid checksum is a frame.
    pub const LORA: &'static str = "LoRa";

    /// Confirmed: valid frames from two passes with different listening
    /// centres, not a copy, not unrecognised pulses. LoRa: heard in two
    /// passes, or a packet with a valid CRC (its copies on the next channel
    /// were already left out, and the receiver's mirror image has its chirps
    /// inverted: it is not read).
    pub fn confirmed(&self) -> bool {
        if self.protocol == Self::LORA {
            return self.passes >= 2 || self.proven;
        }
        self.centre_mask == 0b11 && self.copy_of_hz.is_none() && self.protocol != Self::PULSES
    }

    /// Listed: a valid frame (pulses: bursts in two passes).
    pub fn listed(&self) -> bool {
        self.protocol != Self::PULSES || self.passes >= 2
    }

    /// The device takes in a line of the spectrum this wide in its band.
    fn takes(&self, width_hz: f64) -> bool {
        self.protocol != Self::LORA || width_hz >= LORA_LINE_HZ
    }

    fn half_hz(&self) -> f64 {
        (self.band_hz / 2.0).max(DEVICE_MIN_HALF_HZ)
    }
}

/// One valid frame (or unrecognised burst) of the scan's listening.
#[derive(Clone, Copy, Debug)]
pub struct DeviceFrame {
    pub protocol: &'static str,
    pub remote_tail: Option<u8>,
    pub freq_hz: f64,
    pub band_hz: f64,
    pub snr_db: f32,
    /// Index of the listening centre (0 or 1).
    pub centre: u8,
    /// See [`Device::proven`].
    pub proven: bool,
}

impl LogEntry {
    /// Established on its own: verified real by re-observation, identified
    /// by a dwell, or corroborated across tunings. Never absorbed into an
    /// entry that is not the same peak.
    pub fn established(&self) -> bool {
        self.internal_check == InternalCheck::VerifiedReal
            || self.identification.is_some_and(|i| i.measured)
            || (self.corroborated >= 2 && self.corroborated > self.contradicted)
    }

    /// Proven by a measurement of its own: verified real by a
    /// re-observation, or identified by a dwell.
    fn proven(&self) -> bool {
        self.internal_check == InternalCheck::VerifiedReal || self.identification.is_some_and(|i| i.measured)
    }

    /// Strong, seen in a minority of either tuning's looks and in a minority
    /// of the passes since it first appeared: a burst. The
    /// other tuning of the same pass looks at another moment, so its empty
    /// reading cannot tell a transmission that ended from a feature tied to
    /// the tuning. Such a line is left unconfirmed, not called an artefact.
    /// It is not proposed for the re-observation either: on the board the
    /// bursts were over before the retune (two attempts, both inconclusive)
    /// and in the simulated airband scene the extra checks used up the time
    /// of the others; its content has to be read from the sighting's own
    /// samples. Board,
    /// 2026-12-08: the DMR station of 460.5375 MHz, +45.6 dB, seen in 3 looks
    /// of 19 and contradicted in each of those passes, was listed as a
    /// receiver artefact. Weak texture of a hump (it flickers around the
    /// threshold) stays under the tuning-tied rule; so does a copy of a
    /// steady station, strong and at a place only one tuning shows, which
    /// comes back in every pass (simulated airband scene: without this,
    /// thirty such copies went to the re-observation and used up its time).
    pub fn strong_burst(&self) -> bool {
        let (o, l) = (self.observations_by_sweep, self.looked_by_sweep);
        let minority = |i: usize| (o[i] as f64) < CENTRE_RELATIVE_SEEN_FRACTION * l[i] as f64 || l[i] == 0;
        let few_passes = (self.hits as f64) < BURST_PASS_FRACTION * self.age_passes as f64;
        self.snr_db >= STRONG_BURST_SNR_DB && !self.pedestal && minority(0) && minority(1) && few_passes
    }

    /// Probable receiver artefact, if any.
    pub fn artefact(&self) -> Option<Artefact> {
        // A device read by its content: never an artefact of the spectrum
        // (its copies are marked by content, see [`Device::copy_of_hz`]).
        if self.device.is_some() {
            return None;
        }
        match self.internal_check {
            InternalCheck::Internal => return Some(Artefact::Internal),
            // Re-observed at another sample rate and hardware centre and
            // still there: not tied to this tuning, its sample rate or a
            // receiver comb, whatever its position suggests.
            InternalCheck::VerifiedReal => return None,
            _ => {}
        }
        if let Some((f0, n)) = self.comb {
            return Some(Artefact::Comb { fundamental_hz: f0, harmonic: n });
        }
        if let Some(m) = self.sample_rate_multiple_hz {
            return Some(Artefact::SampleRateMultiple { multiple_hz: m });
        }
        if self.observations > 0 && self.image_observations >= self.observations {
            return Some(Artefact::Image);
        }
        // Centre-relative: one sweep sees it in most of its looks, the other
        // never, although it looked as often. An intermittent real channel
        // is seen in a small fraction of either sweep's looks and so is
        // never flagged this way, whatever is next to it.
        let (o, l) = (self.observations_by_sweep, self.looked_by_sweep);
        let one_sided = |a: usize, b: usize| {
            o[a] >= CENTRE_RELATIVE_MIN_PASSES && o[a] as f64 >= CENTRE_RELATIVE_SEEN_FRACTION * l[a] as f64 && o[b] == 0 && l[b] >= CENTRE_RELATIVE_MIN_PASSES
        };
        // A strong line seen only now and then is not judged on those looks
        // (see `strong_burst`).
        let tied = self.cross_tuning
            && self.contradicted >= TUNING_TIED_MIN
            && self.contradicted >= TUNING_TIED_RATIO * self.corroborated
            && !self.strong_burst();
        // Only one sweep *detected* it, but the other tuning's look showed it
        // at the same RF more often than not: it is there (a neighbour's
        // detection took it in the other tuning), not tied to the tuning.
        let seen_by_both = self.cross_tuning && self.corroborated > self.contradicted;
        ((!seen_by_both && (one_sided(0, 1) || one_sided(1, 0))) || tied).then_some(Artefact::CentreRelative)
    }

    /// Presentation class, given the widest emission plausible at this
    /// frequency (from the band plan; `None` = unknown).
    pub fn class(&self, max_emission_hz: Option<f64>, c: &NoiseStructureCriteria) -> EntryClass {
        if let Some(a) = self.artefact() {
            return EntryClass::Artefact(a);
        }
        if self.pedestal {
            return EntryClass::NoiseStructure;
        }
        // Identified by measurement as a signal: an emission, whatever its
        // width (an entry wider than plausible is dropped by the log once its
        // pieces exist; until then it is not hidden as noise).
        if self.identification.is_some_and(|i| i.measured && !matches!(i.kind, SignalKind::NoSignal | SignalKind::Unknown)) {
            return EntryClass::Emission;
        }
        // A region wider than a channel whose highest point is a carrier
        // listed on its own: its contrast is that carrier's, not its own.
        // The carrier is the emission; the region is the hump around it.
        if self.on_carrier {
            return EntryClass::NoiseStructure;
        }
        if max_emission_hz.is_some_and(|w| self.width_hz > c.always_factor * w) && self.snr_db <= c.always_max_contrast_db {
            return EntryClass::NoiseStructure;
        }
        match max_emission_hz {
            // Currently too wide (a hump varies from pass to pass: its widest
            // sighting counts while it is still wider than plausible).
            // Too wide and of low contrast: a rise of the floor. A strong
            // entry a little wider than plausible (a carrier with its skirts,
            // two neighbours together) is not hidden as noise.
            Some(w) if self.width_hz > c.width_factor * w && self.snr_db <= c.max_contrast_db =>
            {
                EntryClass::NoiseStructure
            }
            _ => EntryClass::Emission,
        }
    }

    /// Promotion rule (the only place it is defined): confirmed when seen in
    /// at least [`CONFIRM_OBSERVATIONS`] chunks (two independent
    /// acquisitions: the other sweep of the same pass, or a later pass), or
    /// once at [`CONFIRM_SINGLE_SNR_DB`] or more over the floor.
    ///
    /// False confirmation by noise: the detector's per-bin seed levels are
    /// set so averaged noise crosses them in < 1e-3 of the chunks (for any
    /// number of averaged frames K); two such crossings at the same frequency
    /// (within one entry's extent, ~10 bins of 16384) in two chunks happen
    /// with probability ~1e-3 * 1e-3 * 10/16384 ~ 6e-10 per bin pair, i.e.
    /// essentially never over a whole scan. A single 3-bin average 15 dB over
    /// the floor needs an average of K periodograms to exceed ~31 times its
    /// mean: < 1e-12 per bin for K >= 4. 15 dB rather than more because an
    /// intermittent channel (board: 122.000 MHz, 2.4 % of observations) may
    /// be caught only once, and only partly inside the averaged frames. What
    /// can be confirmed falsely is not noise but receiver artefacts, which are
    /// persistent: those are handled by [`LogEntry::artefact`].
    pub fn confidence(&self) -> Confidence {
        // Re-observed at another sample rate and hardware centre and found
        // there: stronger evidence than any count of sightings.
        if self.internal_check == InternalCheck::VerifiedReal {
            return Confidence::Confirmed;
        }
        if self.cross_tuning {
            // Cross-tuning rule (the scanner looks at every frequency with
            // two tunings per pass): a real emission on the air during a pass
            // shows at the same RF in the other tuning too; texture of a
            // tuning (its humps, its spurs) does not, and chance exceedances
            // of the threshold pile up without limit over hundreds of
            // passes, so a count of sightings proves nothing. Confirmed:
            // corroborated in at least two passes, and more often than
            // contradicted; where only one tuning ever
            // covers the frequency, seen in two consecutive passes. A single
            // sighting, however strong, stays unconfirmed (shown on request).
            let single_cover = self.looked_by_sweep[0] == 0 || self.looked_by_sweep[1] == 0;
            let ok = (self.corroborated >= CONFIRM_CORROBORATED && self.corroborated > self.contradicted) || (single_cover && self.corroborated == 0 && self.contradicted == 0 && self.longest_run >= 2);
            return if ok { Confidence::Confirmed } else { Confidence::Unconfirmed };
        }
        if self.observations >= CONFIRM_OBSERVATIONS || self.snr_db >= CONFIRM_SINGLE_SNR_DB {
            Confidence::Confirmed
        } else {
            Confidence::Unconfirmed
        }
    }

    /// Fraction of the chunks that looked at it in which it was detected.
    pub fn seen_fraction(&self) -> f64 {
        if self.looked == 0 { 0.0 } else { self.observations as f64 / self.looked as f64 }
    }
}

/// Overlap of two extents (Hz, negative when apart).
fn overlap(alo: f64, ahi: f64, blo: f64, bhi: f64) -> f64 {
    ahi.min(bhi) - alo.max(blo)
}

/// A broadcast FM emission is at least this wide. Board, 100-108
/// MHz (2026-12-09): the 17 rows identified as broadcast FM were 51.9-217.9
/// kHz wide (median 142.8). In the airband the copies of the stations 20 MHz
/// below (one sampling rate: 107.9 -> 127.9 MHz, seven of seven) lie as
/// 90-150 kHz humps over the channels, and a 3.1 kHz row at 126.299 MHz,
/// verified real by the re-observation (which does not see the copy:
/// measured at 10 and 12.5 MS/s with the narrow filter), was listed as
/// "radio FM" from a snapshot of the hump.
pub const MIN_BROADCAST_WIDTH_HZ: f64 = 40_000.0;

/// Two extents, both wider than a line, that mostly coincide
/// ([`DUPLICATE_OVERLAP`] of the wider one) are one flat-topped emission
/// whatever their peaks: the peak of a flat top wanders across it (board,
/// 455-470 MHz: the peak of a 20 kHz TETRA carrier moved over 10 kHz from
/// pass to pass, and two entries each identified by its own snapshot were
/// kept as two rows on one carrier). Neighbours on a raster barely overlap.
fn same_flat_top(lo_a: f64, hi_a: f64, lo_b: f64, hi_b: f64) -> bool {
    let (wa, wb) = (hi_a - lo_a, hi_b - lo_b);
    wa > LINE_MAX_WIDTH_HZ && wb > LINE_MAX_WIDTH_HZ && overlap(lo_a, hi_a, lo_b, hi_b) >= DUPLICATE_OVERLAP * wa.max(wb)
}

/// Folds entry `o` into `e` (the same emission logged twice).
fn absorb(e: &mut LogEntry, o: LogEntry) {
    if o.last_pass == e.last_pass {
        e.lo_hz = e.lo_hz.min(o.lo_hz);
        e.hi_hz = e.hi_hz.max(o.hi_hz);
        e.last_snr_db = e.last_snr_db.max(o.last_snr_db);
    } else if o.last_pass > e.last_pass {
        e.lo_hz = o.lo_hz;
        e.hi_hz = o.hi_hz;
        e.last_snr_db = o.last_snr_db;
    }
    if o.mask_pass == e.mask_pass {
        e.sweep_mask |= o.sweep_mask;
    } else if o.mask_pass > e.mask_pass {
        e.sweep_mask = o.sweep_mask;
        e.mask_pass = o.mask_pass;
    }
    e.hits = e.hits.max(o.hits);
    e.age_passes = e.age_passes.max(o.age_passes);
    e.first_pass = e.first_pass.min(o.first_pass);
    e.last_pass = e.last_pass.max(o.last_pass);
    e.peak_dbfs = e.peak_dbfs.max(o.peak_dbfs);
    e.snr_db = e.snr_db.max(o.snr_db);
    e.sweeps_both = e.sweeps_both.max(o.sweeps_both);
    e.sweeps_single = e.sweeps_single.max(o.sweeps_single);
    e.observations = e.observations.max(o.observations);
    e.looked = e.looked.max(o.looked);
    e.image_observations = e.image_observations.max(o.image_observations).min(e.observations);
    e.widest_hz = e.widest_hz.max(o.widest_hz);
    e.corroborated = e.corroborated.max(o.corroborated);
    e.contradicted = e.contradicted.max(o.contradicted);
    e.longest_run = e.longest_run.max(o.longest_run);
    for i in 0..2 {
        e.observations_by_sweep[i] = e.observations_by_sweep[i].max(o.observations_by_sweep[i]);
        e.looked_by_sweep[i] = e.looked_by_sweep[i].max(o.looked_by_sweep[i]);
    }
    e.near_sample_rate_multiple_hz = e.near_sample_rate_multiple_hz.or(o.near_sample_rate_multiple_hz);
    e.peak_input_dbfs = e.peak_input_dbfs.max(o.peak_input_dbfs);
    if e.internal_check == InternalCheck::NotChecked {
        e.internal_check = o.internal_check;
        e.checked_at_hz = o.checked_at_hz;
    }
    e.tally.merge(&o.tally);
    // A measured identification wins over a suggested one or none.
    let (o_meas, e_meas) = (o.identification.is_some_and(|i| i.measured), e.identification.is_some_and(|i| i.measured));
    if o.identification.is_some() && ((o_meas && !e_meas) || e.identification.is_none()) {
        e.identification = o.identification;
        e.identified_at_hz = o.identified_at_hz;
    }
    // A verdict on one of them covers both.
    if o.internal_check == InternalCheck::Internal {
        e.internal_check = InternalCheck::Internal;
    }
}

/// Detections merged across chunks and passes. A detection belongs to an
/// entry when their extents overlap, or, if the detection or the entry was
/// truncated by a chunk edge or DC gap, when they are closer than
/// `tolerance_hz`. The extent is the union of the detections of the entry's
/// latest pass, so a signal split across two chunks is one entry, while
/// adjacent channels (whose peak-relative extents do not touch) stay apart.
#[derive(Clone, Debug, Default)]
pub struct SignalLog {
    entries: Vec<LogEntry>,
    tolerance_hz: f64,
    /// Widest plausible emission: two detections are never merged into an
    /// entry wider than this (see [`SignalLog::set_max_emission`]).
    max_emission_hz: Option<f64>,
    channel_raster_hz: Option<f64>,
    /// Confirmation by cross-tuning corroboration (see `note_cross_look`).
    cross_tuning: bool,
    next_id: u32,
    spur: Option<SpurCriteria>,
    chunk_counter: u64,
    /// Diagnostics: entries removed from the log (off unless enabled).
    removals: Option<Vec<Removal>>,
    /// Pass being processed (for the removal record).
    pass: u32,
    /// Copied into every entry (see [`LogEntry::verify_required`]).
    verify_required: bool,
    /// Small devices heard by the scan's listening (see [`Device`]).
    devices: Vec<Device>,
}

/// Why an entry left the log (diagnostics, see [`SignalLog::record_removals`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RemovalReason {
    /// A detection matched it and another entry: folded into that one.
    Fold,
    /// Same emission logged twice (end of pass).
    Duplicate,
    /// Wider than plausible, resolved into the pieces inside it.
    WideResolved,
}

/// One entry removed from the log.
#[derive(Clone, Copy, Debug)]
pub struct Removal {
    pub pass: u32,
    pub reason: RemovalReason,
    pub removed_peak_hz: f64,
    pub removed_centre_hz: f64,
    pub removed_width_hz: f64,
    pub removed_observations: u32,
    pub removed_confidence: Confidence,
    /// The entry that kept the record (none for `WideResolved`).
    pub kept_peak_hz: Option<f64>,
    pub kept_width_hz: Option<f64>,
}

impl SignalLog {
    pub fn new(tolerance_hz: f64) -> Self {
        SignalLog { entries: Vec::new(), tolerance_hz, max_emission_hz: None, channel_raster_hz: None, cross_tuning: false, next_id: 0, spur: Some(SpurCriteria::default()), chunk_counter: 0, removals: None, pass: 0, verify_required: false, devices: Vec::new() }
    }

    pub fn with_spur_criteria(tolerance_hz: f64, spur: SpurCriteria) -> Self {
        SignalLog { spur: Some(spur), ..Self::new(tolerance_hz) }
    }

    /// Widest emission plausible in the band (`None` = unknown): detections
    /// of distinct emissions whose union would be wider are never merged
    /// into one entry (an entry from an earlier pass is re-measured, not
    /// widened).
    pub fn set_max_emission(&mut self, hz: Option<f64>) {
        self.max_emission_hz = hz;
    }

    /// Channel raster of the band (`None` = unknown): with it, detections
    /// whose centres are more than half a channel apart are distinct.
    pub fn set_channel_raster(&mut self, hz: Option<f64>) {
        self.channel_raster_hz = hz;
    }

    /// Channel scale that tells neighbours apart: the raster; without one,
    /// the widest plausible emission, unless that is wider than any single
    /// channel (a range reaching into a wideband allocation), in which case
    /// channels are assumed [`DEFAULT_CHANNEL_HZ`] apart.
    fn channel_hz(&self, max_emission_hz: f64) -> f64 {
        let w = max_emission_hz;
        self.channel_raster_hz.unwrap_or(if w > WIDEST_CHANNEL_HZ { DEFAULT_CHANNEL_HZ } else { w }).min(w)
    }

    /// Widest single channel: entries no wider than this are one carrier,
    /// bare or modulated; wider ones are humps or groups. With a raster,
    /// the raster or [`DEFAULT_CHANNEL_HZ`] if wider; without one, the
    /// widest plausible emission, unless that is wider than any channel (a
    /// range reaching into a wideband allocation): then
    /// [`WIDEST_CARRIER_HZ`]. Never above the widest plausible emission.
    fn max_channel_hz(&self, max_emission_hz: f64) -> f64 {
        let w = max_emission_hz;
        match self.channel_raster_hz {
            Some(r) => r.max(DEFAULT_CHANNEL_HZ),
            None if w > WIDEST_CHANNEL_HZ => WIDEST_CARRIER_HZ,
            None => w,
        }
        .min(w)
    }

    /// The carrier standing on a sighting wider than a channel: without a
    /// raster in a range reaching into a wideband allocation, a hump whose
    /// peak stands 6 dB above it over a line's width, with more contrast
    /// than a hump's own texture reaches, carries a carrier; it is logged as
    /// a sighting of its own (the hump keeps its entry).
    fn carrier_of(&self, d: &Detection) -> Option<Detection> {
        let w = self.max_emission_hz?;
        (self.channel_raster_hz.is_none()
            && w > WIDEST_CHANNEL_HZ
            && !d.pedestal
            && !d.truncated
            && d.width_hz > WIDEST_CARRIER_HZ
            && d.width_6db_hz <= LINE_MAX_WIDTH_HZ
            && d.snr_db > NoiseStructureCriteria::default().max_contrast_db)
            .then(|| {
                let half = 0.5 * d.width_6db_hz;
                Detection { centre_hz: d.peak_hz, lo_hz: d.peak_hz - half, hi_hz: d.peak_hz + half, width_hz: d.width_6db_hz, ..*d }
            })
    }

    /// Diagnostics: keep a record of every entry removed from now on.
    pub fn record_removals(&mut self, on: bool) {
        self.removals = on.then(Vec::new);
    }

    /// Entries removed since recording was enabled (empty if off).
    pub fn removals(&self) -> &[Removal] {
        self.removals.as_deref().unwrap_or(&[])
    }

    fn note_removal(&mut self, reason: RemovalReason, o: &LogEntry, kept: Option<usize>) {
        let pass = self.pass;
        let kept = kept.map(|k| (self.entries[k].peak_hz, self.entries[k].width_hz));
        if let Some(r) = &mut self.removals {
            r.push(Removal {
                pass,
                reason,
                removed_peak_hz: o.peak_hz,
                removed_centre_hz: o.centre_hz,
                removed_width_hz: o.width_hz,
                removed_observations: o.observations,
                removed_confidence: o.confidence(),
                kept_peak_hz: kept.map(|k| k.0),
                kept_width_hz: kept.map(|k| k.1),
            });
        }
    }

    /// Marks every entry, present and future, as needing the application's
    /// re-observation before it is shown as confirmed (live sources).
    pub fn set_verify_required(&mut self, on: bool) {
        self.verify_required = on;
        for e in &mut self.entries {
            e.verify_required = on;
        }
    }

    /// Records the outcome of a re-observation check. False if `id` is gone.
    pub fn set_internal_check(&mut self, id: u32, outcome: InternalCheck) -> bool {
        match self.entries.iter_mut().find(|e| e.id == id) {
            Some(e) => {
                e.internal_check = outcome;
                e.checked_at_hz = Some(e.peak_hz);
                true
            }
            None => false,
        }
    }

    /// Marks an entry whose re-observation was given up (see
    /// [`LogEntry::check_abandoned`]). False if `id` is gone.
    pub fn set_check_abandoned(&mut self, id: u32, abandoned: bool) -> bool {
        match self.entries.iter_mut().find(|e| e.id == id) {
            Some(e) => {
                e.check_abandoned = abandoned;
                true
            }
            None => false,
        }
    }

    /// Ids of the entries that deserve a re-observation with a different
    /// sample rate and hardware centre: narrow, persistent lines not yet
    /// checked and not already flagged. Most persistent first.
    pub fn internal_check_candidates(&self, c: &InternalCheckCriteria) -> Vec<u32> {
        let mut v: Vec<&LogEntry> = self
            .entries
            .iter()
            .filter(|e| {
                e.width_hz <= c.max_width_hz
                    && e.observations >= c.min_observations
                    && e.seen_fraction() >= c.min_seen_fraction
                    && e.hits as f64 >= c.min_pass_fraction * (e.last_pass + 1 - e.first_pass) as f64
                    && e.internal_check == InternalCheck::NotChecked
                    && e.artefact().is_none()
                    || (e.near_sample_rate_multiple_hz.is_some()
                        && e.width_hz <= c.max_width_hz
                        && e.observations >= 2
                        && e.internal_check == InternalCheck::NotChecked
                        && e.artefact().is_none())
            })
            .collect();
        // A device is proven by its content (two listening centres).
        v.retain(|e| e.device.is_none());
        v.sort_by(|a, b| b.seen_fraction().total_cmp(&a.seen_fraction()).then(b.snr_db.total_cmp(&a.snr_db)));
        v.into_iter().map(|e| e.id).collect()
    }

    /// Ids of strong lines seen in pass `pass` (the one just closed) that
    /// deserve a re-observation although they are intermittent: the board's
    /// internal lines in the 127.6-127.9 MHz humps are up in 4-45 % of the
    /// looks only, so [`SignalLog::internal_check_candidates`] (always-on
    /// lines) never proposes them. Checked right after a sighting, while the
    /// line is up. A real intermittent channel is then present and verified
    /// real; the application should require two "absent" outcomes, in
    /// different passes, before calling such a line internal (it may have
    /// stopped in between). Strongest first.
    pub fn intermittent_check_candidates(&self, pass: u32, c: &IntermittentCheckCriteria) -> Vec<u32> {
        let mut v: Vec<&LogEntry> = self
            .entries
            .iter()
            .filter(|e| {
                e.last_pass == pass
                    && !e.pedestal
                    && e.width_hz <= c.max_width_hz
                    && e.snr_db >= c.min_snr_db
                    && e.hits >= c.min_hits
                    && e.corroborated >= c.min_corroborated
                    && e.internal_check == InternalCheck::NotChecked
                    && e.artefact().is_none()
                    && e.device.is_none()
                    && !e.identification.is_some_and(|i| i.measured && !matches!(i.kind, SignalKind::NoSignal | SignalKind::Unknown))
            })
            .collect();
        v.sort_by(|a, b| b.snr_db.total_cmp(&a.snr_db));
        v.into_iter().map(|e| e.id).collect()
    }

    /// Sets [`LogEntry::copy_of_hz`]: for every entry not verified real, the
    /// strongest other emission (not an artefact, at least
    /// [`COPY_UNDER_SOURCE_DB`] stronger) whose extent holds the entry's
    /// peak shifted by exactly `rate` either way (within
    /// [`COPY_TOLERANCE_HZ`]). A signal one sample rate away folds onto the
    /// same place in every tuning (board, 20 MS/s: 105.5-107.9 MHz at
    /// 125.5-127.9 MHz); only a source the scan itself logged is named.
    pub fn mark_copies(&mut self, rate: f64) {
        let found: Vec<Option<f64>> = self
            .entries
            .iter()
            .map(|e| {
                if e.internal_check == InternalCheck::VerifiedReal || e.pedestal {
                    return None;
                }
                [-rate, rate]
                    .iter()
                    .filter_map(|&d| {
                        let f = e.peak_hz + d;
                        self.entries
                            .iter()
                            .filter(|s| {
                                s.id != e.id
                                    && !s.pedestal
                                    && s.artefact().is_none()
                                    && s.lo_hz - COPY_TOLERANCE_HZ <= f
                                    && f <= s.hi_hz + COPY_TOLERANCE_HZ
                                    && s.snr_db >= e.snr_db + COPY_UNDER_SOURCE_DB
                            })
                            .max_by(|a, b| a.snr_db.total_cmp(&b.snr_db))
                    })
                    .max_by(|a, b| a.snr_db.total_cmp(&b.snr_db))
                    .map(|s| s.centre_hz)
            })
            .collect();
        for (e, c) in self.entries.iter_mut().zip(found) {
            e.copy_of_hz = c;
        }
    }

    /// Counts one opportunity (`looked`) for every entry whose peak lies in
    /// `in_view` (a chunk's usable band outside its DC gap).
    pub fn note_looked(&mut self, sweep: Option<u8>, in_view: impl Fn(f64) -> bool) {
        for e in &mut self.entries {
            if in_view(e.peak_hz) {
                e.looked += 1;
                if let Some(s) = sweep {
                    e.looked_by_sweep[s.min(1) as usize] += 1;
                }
            }
        }
    }

    pub fn get(&self, id: u32) -> Option<&LogEntry> {
        self.entries.iter().find(|e| e.id == id)
    }

    /// The entry whose extent contains `freq` (the narrowest if several),
    /// else the one whose centre is nearest within 5 kHz.
    pub fn entry_at(&self, freq: f64) -> Option<&LogEntry> {
        self.entries
            .iter()
            .filter(|e| e.lo_hz <= freq && freq <= e.hi_hz)
            .min_by(|a, b| a.width_hz.total_cmp(&b.width_hz))
            .or_else(|| {
                self.entries
                    .iter()
                    .filter(|e| (e.centre_hz - freq).abs() <= 5_000.0)
                    .min_by(|a, b| (a.centre_hz - freq).abs().total_cmp(&(b.centre_hz - freq).abs()))
            })
    }

    /// Stores the identification of entry `id`. Returns false if it no longer exists.
    pub fn set_identification(&mut self, id: u32, ident: Identification) -> bool {
        match self.entries.iter_mut().find(|e| e.id == id) {
            Some(e) => {
                e.identification = Some(ident);
                e.identified_at_hz = Some(e.centre_hz);
                true
            }
            None => false,
        }
    }

    /// Adds a snapshot result to entry `id` (or, if it was merged away, to
    /// the entry that now holds `freq`). When the results settle on a type
    /// (see [`crate::ident::Tally::settled`]) on a type other than a
    /// carrier or "unknown", the entry's identification is set to it,
    /// measured at `freq`. Returns false if no entry holds it.
    pub fn add_snapshot(&mut self, id: u32, freq: f64, snap: crate::ident::Snap) -> bool {
        let Some(i) = self.held_by(id, freq) else { return false };
        let e = &mut self.entries[i];
        // "Broadcast FM" read on an entry that is not as wide as a broadcast
        // emission is the content of something wider lying over it, not the
        // entry's: not counted.
        if snap.ident == crate::ident::Ident::BroadcastFm && e.width_hz < MIN_BROADCAST_WIDTH_HZ {
            return true;
        }
        e.tally.add(snap);
        self.store_type(i, freq);
        true
    }

    /// Entry `id` or, if it was merged away, the narrowest that holds `freq`.
    fn held_by(&self, id: u32, freq: f64) -> Option<usize> {
        self.entries.iter().position(|e| e.id == id).or_else(|| {
            self.entries.iter().enumerate().filter(|(_, e)| !e.pedestal && e.lo_hz <= freq && freq <= e.hi_hz).min_by(|a, b| a.1.width_hz.total_cmp(&b.1.width_hz)).map(|(i, _)| i)
        })
    }

    /// A snapshot of entry `id` (see [`Self::add_snapshot`]) heard the modem
    /// of the 300 Bd telemetry.
    pub fn note_tlm_hint(&mut self, id: u32, freq: f64) {
        if let Some(i) = self.held_by(id, freq) {
            self.entries[i].tally.note_tlm_hint();
        }
    }

    /// A telemetry message with a valid checksum was read on entry `id`.
    /// Returns false if no entry holds it.
    pub fn note_telemetry(&mut self, id: u32, freq: f64) -> bool {
        let Some(i) = self.held_by(id, freq) else { return false };
        self.entries[i].tally.note_telemetry();
        self.store_type(i, freq);
        true
    }

    /// Stores the settled type of entry `i`, measured at `freq`.
    fn store_type(&mut self, i: usize, freq: f64) {
        let e = &mut self.entries[i];
        // A carrier or "unknown" proves nothing about the entry (an internal
        // line is a carrier too): only a real type is stored.
        if let Some(st) = e.tally.settled().filter(|st| matches!(st.ident, crate::ident::Ident::Telemetry | crate::ident::Ident::Dmr) || e.tally.final_type()) {
            let kind = crate::ident::signal_kind(st.ident);
            e.identification = Some(Identification { kind, confidence: 0.9, measured: true });
            e.identified_at_hz = Some(freq);
        }
    }

    /// Ids of the entries worth a short identification dwell after pass
    /// `passes_completed - 1`: peak-relative width within the criteria,
    /// flat-topped (shoulder ratio), seen in at least `min_hits` passes and
    /// in `min_pass_fraction` of the passes since first seen, not a probable
    /// receiver artefact and not yet identified by measurement. Strongest
    /// first. Being strong never excludes a signal.
    pub fn dwell_candidates(&self, passes_completed: u32, c: &DwellCriteria) -> Vec<u32> {
        let Some(last) = passes_completed.checked_sub(1) else {
            return Vec::new();
        };
        let mut v: Vec<&LogEntry> = self
            .entries
            .iter()
            .filter(|e| {
                e.width_hz >= c.min_width_hz
                    && e.width_hz <= c.max_width_hz
                    && e.width_6db_hz >= c.min_shoulder_ratio * e.width_hz
                    && e.hits >= c.min_hits
                    && e.hits as f64 >= c.min_pass_fraction * (last + 1 - e.first_pass) as f64
                    && e.artefact().is_none()
                    && !e.pedestal
                    && e.confidence() == Confidence::Confirmed
                    && e.device.is_none()
                    && !e.identification.is_some_and(|i| i.measured)
            })
            .collect();
        v.sort_by(|a, b| b.snr_db.total_cmp(&a.snr_db));
        v.into_iter().map(|e| e.id).collect()
    }

    pub fn entries(&self) -> &[LogEntry] {
        &self.entries
    }

    pub fn clear(&mut self) {
        self.entries.clear();
        self.devices.clear();
    }

    /// Adds a detection (no sweep, chunk or gain information).
    pub fn add(&mut self, d: &Detection, pass: u32) {
        let c = self.chunk_counter;
        self.chunk_counter += 1;
        self.add_seen(d, pass, None, c, f32::NAN);
    }

    /// What another tuning of pass `pass` saw at the RF of entry `id`'s
    /// sighting: `Some(true)` clearly present there too (corroborated),
    /// `Some(false)` only the floor (contradicted), `None` undecided or not
    /// looked at. Once called, confirmation follows these counts (see
    /// [`LogEntry::confidence`]). Count once per entry and pass.
    pub fn note_cross_look(&mut self, id: u32, outcome: Option<bool>) {
        if let Some(e) = self.entries.iter_mut().find(|e| e.id == id) {
            match outcome {
                Some(true) => e.corroborated += 1,
                Some(false) => e.contradicted += 1,
                None => {}
            }
        }
    }

    /// Switches confirmation to the cross-tuning rule for new entries (the
    /// [`Scanner`] does this; a bare log keeps the sighting-count rule).
    pub fn set_cross_tuning(&mut self, on: bool) {
        self.cross_tuning = on;
    }

    /// Adds a detection made in `pass` by sweep `sweep` (0 main, 1
    /// staggered) in chunk number `chunk` (detections of the same chunk count
    /// as one observation); `gain_db` is the chunk's nominal total gain (NaN
    /// if unknown).
    pub fn add_seen(&mut self, d: &Detection, pass: u32, sweep: Option<u8>, chunk: u64, gain_db: f32) -> u32 {
        self.pass = pass;
        let tol = self.tolerance_hz;
        let near = |step: f64, tol: f64| {
            let m = (d.peak_hz / step).round() * step;
            ((d.peak_hz - m).abs() <= tol).then_some(m)
        };
        let (spur, round, suspect) = match self.spur {
            Some(c) if d.width_hz <= c.max_width_hz => {
                let spur = (c.sample_rate_hz > 0.0).then(|| near(c.sample_rate_hz / 2.0, c.tolerance_hz)).flatten();
                let suspect = if spur.is_none() { near_sample_rate_multiple(d.peak_hz, c.sample_rate_hz, SAMPLE_RATE_SUSPICION_HZ) } else { None };
                (spur, (c.round_step_hz > 0.0).then(|| near(c.round_step_hz, c.tolerance_hz)).flatten(), suspect)
            }
            // A wider detection whose peak sits on the multiple itself is the
            // same line with skirts (board: 400.000 MHz at 46 dB, 14 kHz wide).
            Some(c) if c.sample_rate_hz > 0.0 && d.width_hz <= self.max_emission_hz.unwrap_or(DEFAULT_MAX_EMISSION_HZ) => {
                (near(c.sample_rate_hz / 2.0, SAME_LINE_HZ), None, None)
            }
            _ => (None, None, None),
        };
        let si = sweep.map(|s| s.min(1) as usize);
        let input = d.peak_dbfs - gain_db;
        let bit = sweep.map(|s| 1u8 << s.min(1)).unwrap_or(0);
        // Distinct emissions: centres farther apart than half a channel (the
        // raster, or the widest plausible emission without one).
        let max_e = self.max_emission_hz.filter(|&w| d.width_hz <= w && !d.pedestal);
        // Without a raster, channels are assumed no closer than 25 kHz: the
        // widest plausible emission of a range spanning several bands can be
        // huge (140-175 MHz reaches into DAB: 1.5 MHz) and must not make
        // stations hundreds of kHz apart "the same".
        let apart = max_e.map(|w| 0.4 * self.channel_hz(w));
        let mut hits: Vec<usize> = self
            .entries
            .iter()
            .enumerate()
            .filter(|(_, e)| {
                let t = if d.truncated || e.truncated { tol } else { 0.0 };
                e.pedestal == d.pedestal
                    && d.lo_hz <= e.hi_hz + t
                    && d.hi_hz >= e.lo_hz - t
                    // A neighbouring emission is never folded in: the entry
                    // and the detection must have nearby centres. An entry
                    // left wider than plausible by an earlier pass is
                    // re-measured by this pass's detection instead.
                    // A detection wider than plausible (unresolved: a hump, a
                    // transmission with its skirts, neighbours together)
                    // never takes over an established plausible entry under
                    // it (verified real, identified, corroborated across
                    // tunings, persistent or strong); weak rare sightings
                    // there are the hump's own texture.
                    && self.max_emission_hz.is_none_or(|w| {
                        d.pedestal
                            || d.width_hz <= w
                            || e.width_hz > w
                            || (e.snr_db < CONFIRM_SINGLE_SNR_DB && e.seen_fraction() < ESTABLISHED_SEEN_FRACTION && !e.established())
                    })
                    && match (max_e, apart) {
                        // A plausible detection never joins an entry that is
                        // currently wider than plausible (it may re-measure one
                        // left so by an earlier pass). Same emission: -6 dB
                        // centres within 0.4 channel, or the same peak line.
                        (Some(w), Some(_)) if e.width_hz > w => e.last_pass < pass,
                        // Same emission: the same peak line, or nearby -6 dB
                        // centres at comparable widths (a narrow station and
                        // a hump around it share a centre, not a width).
                        // The peak test only between channel-sized
                        // detections: a wide region whose highest point is a
                        // station is not that station.
                        (Some(_), Some(h)) => {
                            // Without a raster, a narrow line and a region
                            // several times wider that shares its -6 dB
                            // centre (the line with its skirt reaching a
                            // neighbour) are not re-measurements of each
                            // other: each keeps its own entry.
                            let ratio = d.width_hz.max(e.width_hz) / d.width_hz.min(e.width_hz).max(1.0);
                            let comparable = self.channel_raster_hz.is_some() || ratio <= SAME_EMISSION_WIDTH_RATIO;
                            let chan = self.max_channel_hz(max_e.unwrap_or(f64::INFINITY));
                            d.truncated
                                || ((d.centre_hz - e.centre6_hz).abs() <= h && comparable)
                                || (d.width_hz <= LINE_MAX_WIDTH_HZ && e.width_hz <= LINE_MAX_WIDTH_HZ && (d.peak_hz - e.peak_hz).abs() <= SAME_LINE_HZ)
                                // One carrier, bare or modulated: both no
                                // wider than a channel, on the same peak.
                                || (d.width_hz <= chan && e.width_hz <= chan && (d.peak_hz - e.peak_hz).abs() <= SAME_CARRIER_HZ)
                                // One hump from pass to pass: both wider than
                                // a channel (the peak wanders over the whole
                                // hump), mostly overlapping.
                                || (d.width_hz > chan && e.width_hz > chan && overlap(d.lo_hz, d.hi_hz, e.lo_hz, e.hi_hz) >= SAME_HUMP_OVERLAP * d.width_hz.min(e.width_hz))
                        }
                        _ => true,
                    }
            })
            .map(|(i, _)| i)
            .collect();
        // A sighting that matches both channel-sized entries and wider ones
        // (a hump around a carrier) belongs with those of its own size: a
        // carrier is never folded into a hump, nor a hump into a carrier.
        if let Some(w) = max_e {
            let chan = self.max_channel_hz(w);
            let own = |e: &LogEntry| (e.width_hz <= chan) == (d.width_hz <= chan);
            if hits.iter().any(|&i| own(&self.entries[i])) {
                hits.retain(|&i| own(&self.entries[i]));
            }
        }
        // Several complete (untruncated) entries under one detection: this
        // chunk failed to separate adjacent emissions that others did. Credit
        // the nearest one without widening it; never fold them together.
        // Narrow entries entirely inside a much wider detection are pieces of
        // it (e.g. a broadcast carrier and pilot lines logged separately in a
        // pass where the group was not recognised): they are folded.
        // An entry proven by a measurement of its own (verified, identified)
        // whose peak is not this sighting's is another emission under it:
        // never folded, never a piece.
        let other_proven =
            |e: &LogEntry| e.proven() && (e.peak_hz - d.peak_hz).abs() > SAME_CARRIER_HZ && !same_flat_top(e.lo_hz, e.hi_hz, d.lo_hz, d.hi_hz);
        let mut keep_apart = false;
        if hits.len() >= 2 && hits.iter().any(|&i| other_proven(&self.entries[i])) {
            if hits.iter().all(|&i| other_proven(&self.entries[i])) {
                keep_apart = true;
            } else {
                hits.retain(|&i| !other_proven(&self.entries[i]));
            }
        }
        let piece = |e: &LogEntry| e.lo_hz >= d.lo_hz - tol && e.hi_hz <= d.hi_hz + tol && e.width_hz < 0.25 * d.width_hz;
        let complete = hits.iter().filter(|&&i| !self.entries[i].truncated && !piece(&self.entries[i])).count();
        if hits.len() >= 2 && (keep_apart || (complete >= 2 && !d.truncated)) {
            let near_entry = *hits
                .iter()
                .min_by(|&&a, &&b| {
                    let da = (self.entries[a].peak_hz - d.peak_hz).abs();
                    let db = (self.entries[b].peak_hz - d.peak_hz).abs();
                    da.total_cmp(&db)
                })
                .expect("non-empty");
            let e = &mut self.entries[near_entry];
            if e.last_chunk != chunk {
                e.observations += 1;
                e.image_observations += d.image_suspect as u32;
                if let Some(i) = si {
                    e.observations_by_sweep[i] += 1;
                    e.looked_by_sweep[i] = e.looked_by_sweep[i].max(e.observations_by_sweep[i]);
                }
                e.last_chunk = chunk;
            }
            e.looked = e.looked.max(e.observations);
            if pass > e.last_pass {
                e.run = if pass == e.last_pass + 1 { e.run + 1 } else { 1 };
                e.longest_run = e.longest_run.max(e.run);
                e.hits += 1;
                e.last_pass = pass;
            }
            if e.mask_pass == pass {
                e.sweep_mask |= bit;
            } else {
                e.sweep_mask = bit;
                e.mask_pass = pass;
            }
            e.peak_dbfs = e.peak_dbfs.max(d.peak_dbfs);
            e.snr_db = e.snr_db.max(d.snr_db);
            return e.id;
        }
        let Some(&first) = hits.first() else {
            self.entries.push(LogEntry {
                id: self.next_id,
                centre_hz: d.centre_hz,
                lo_hz: d.lo_hz,
                hi_hz: d.hi_hz,
                width_hz: d.width_hz,
                width_6db_hz: d.width_6db_hz,
                peak_hz: d.peak_hz,
                peak_dbfs: d.peak_dbfs,
                snr_db: d.snr_db,
                last_snr_db: d.snr_db,
                hits: 1,
                first_pass: pass,
                last_pass: pass,
                flatness_db: d.flatness_db,
                identification: None,
                tally: crate::ident::Tally::default(),
                sample_rate_multiple_hz: spur,
                round_multiple_hz: round,
                observations: 1,
                looked: 1,
                image_observations: d.image_suspect as u32,
                widest_hz: d.width_hz,
                observations_by_sweep: si.map(|i| if i == 0 { [1, 0] } else { [0, 1] }).unwrap_or([0, 0]),
                looked_by_sweep: si.map(|i| if i == 0 { [1, 0] } else { [0, 1] }).unwrap_or([0, 0]),
                near_sample_rate_multiple_hz: suspect,
                internal_check: InternalCheck::NotChecked,
                peak_input_dbfs: input,
                sweeps_both: 0,
                sweeps_single: 0,
                pedestal: d.pedestal,
                identified_at_hz: None,
                checked_at_hz: None,
                sweep_mask: bit,
                mask_pass: pass,
                truncated: d.truncated,
                last_chunk: chunk,
                centre6_hz: d.centre_hz,
                comb: None,
                corroborated: 0,
                contradicted: 0,
                run: 1,
                longest_run: 1,
                age_passes: 0,
                cross_tuning: self.cross_tuning,
                on_carrier: false,
                verify_required: self.verify_required,
                check_abandoned: false,
                copy_of_hz: None,
                device: None,
            });
            self.next_id += 1;
            return self.next_id - 1;
        };
        hits.remove(0);
        for &i in hits.iter().rev() {
            let o = self.entries.remove(i);
            self.note_removal(RemovalReason::Fold, &o, Some(first));
            absorb(&mut self.entries[first], o);
        }
        let e = &mut self.entries[first];
        if pass != e.last_pass {
            if pass > e.last_pass {
                e.run = if pass == e.last_pass + 1 { e.run + 1 } else { 1 };
                e.longest_run = e.longest_run.max(e.run);
                e.hits += 1;
                e.last_pass = pass;
            }
            e.lo_hz = d.lo_hz;
            e.hi_hz = d.hi_hz;
            e.last_snr_db = d.snr_db;
            e.flatness_db = d.flatness_db;
            e.width_6db_hz = d.width_6db_hz;
            e.peak_hz = d.peak_hz;
            e.sample_rate_multiple_hz = spur;
            e.round_multiple_hz = round;
            e.near_sample_rate_multiple_hz = suspect;
        } else {
            if d.width_hz > e.hi_hz - e.lo_hz {
                e.flatness_db = d.flatness_db;
                e.width_6db_hz = d.width_6db_hz;
                e.peak_hz = d.peak_hz;
                e.sample_rate_multiple_hz = spur;
                e.round_multiple_hz = round;
                e.near_sample_rate_multiple_hz = suspect;
            }
            e.lo_hz = e.lo_hz.min(d.lo_hz);
            e.hi_hz = e.hi_hz.max(d.hi_hz);
            e.last_snr_db = e.last_snr_db.max(d.snr_db);
        }
        if e.last_chunk != chunk {
            e.observations += 1;
            e.image_observations += d.image_suspect as u32;
            if let Some(i) = si {
                e.observations_by_sweep[i] += 1;
                e.looked_by_sweep[i] = e.looked_by_sweep[i].max(e.observations_by_sweep[i]);
            }
            e.last_chunk = chunk;
        }
        e.widest_hz = e.widest_hz.max(d.width_hz);
        // A chunk that detected it also looked at it (its peak may have
        // been just outside that chunk's band when the look was counted).
        e.looked = e.looked.max(e.observations);
        if !input.is_nan() && (e.peak_input_dbfs.is_nan() || input > e.peak_input_dbfs) {
            e.peak_input_dbfs = input;
        }
        // Truncated only while every piece of the current pass is truncated.
        e.truncated = if pass == e.mask_pass { e.truncated && d.truncated } else { d.truncated };
        if e.mask_pass == pass {
            e.sweep_mask |= bit;
        } else {
            e.sweep_mask = bit;
            e.mask_pass = pass;
        }
        e.first_pass = e.first_pass.min(pass);
        e.peak_dbfs = e.peak_dbfs.max(d.peak_dbfs);
        e.snr_db = e.snr_db.max(d.snr_db);
        e.centre_hz = (e.lo_hz + e.hi_hz) / 2.0;
        e.width_hz = e.hi_hz - e.lo_hz;
        if !d.truncated {
            e.centre6_hz = d.centre_hz;
        }
        // Without a raster in a range reaching into a wideband allocation, a
        // carrier entry is listed at its carrier (the -6 dB centre), not at
        // the middle of a skirt that leans to one side.
        if self.channel_raster_hz.is_none() && self.max_emission_hz.is_some_and(|w| w > WIDEST_CHANNEL_HZ) && e.width_hz <= WIDEST_CARRIER_HZ {
            e.centre_hz = e.centre6_hz;
        }
        e.id
    }

    /// Flags the entries wider than a channel whose peak is a carrier listed
    /// on its own (confirmed or established): see `LogEntry::class`.
    fn mark_on_carrier(&mut self) {
        let Some(w) = self.max_emission_hz else { return };
        let chan = self.max_channel_hz(w);
        for i in 0..self.entries.len() {
            let e = &self.entries[i];
            let on = !e.pedestal
                && e.width_hz > chan
                && self.entries.iter().enumerate().any(|(j, o)| {
                    j != i
                        && !o.pedestal
                        && o.width_hz <= chan
                        && (o.peak_hz - e.peak_hz).abs() <= SAME_CARRIER_HZ
                        && (o.established() || o.confidence() == Confidence::Confirmed)
                });
            self.entries[i].on_carrier = on;
        }
    }

    /// Folds entries that are the same emission logged twice (both
    /// plausible: the same peak line, or -6 dB centres within 0.4 channel),
    /// keeping the one with more sightings. Different detection paths in
    /// different passes (a raster cell, a plain detection) must not leave
    /// two entries.
    fn dedupe(&mut self) {
        let Some(w) = self.max_emission_hz else { return };
        let h = 0.4 * self.channel_hz(w);
        let raster = self.channel_raster_hz.is_some();
        // Without a raster, entries whose peaks are further apart than a
        // channel's centre tolerance are distinct emissions, whatever their
        // extents (a carrier with its skirt beside another region of the
        // same width). With a raster the channel centres decide: a weak
        // modulated carrier's spectral peak wanders across its channel.
        let peak_tol = if raster { f64::INFINITY } else { h.max(SAME_LINE_HZ) };
        let chan = self.max_channel_hz(w);
        let mut i = 0;
        while i < self.entries.len() {
            let mut j = i + 1;
            while j < self.entries.len() {
                let (a, b) = (&self.entries[i], &self.entries[j]);
                let comparable = a.width_hz.max(b.width_hz) <= DUPLICATE_WIDTH_RATIO * a.width_hz.min(b.width_hz).max(1.0);
                let same_peak = (a.peak_hz - b.peak_hz).abs() <= SAME_LINE_HZ;
                // Two narrow lines are the same only if they share the peak
                // (with a raster, also if on the same channel).
                let lines = a.width_hz <= LINE_MAX_WIDTH_HZ && b.width_hz <= LINE_MAX_WIDTH_HZ;
                let (pa, pb) = (a.established(), b.established());
                // Two entries each proven by a measurement of its own are
                // one emission only on the same carrier.
                // (a flat-topped one logged twice is one emission: its peak
                // wanders across the top).
                let both_proven_apart = a.proven()
                    && b.proven()
                    && (a.peak_hz - b.peak_hz).abs() > SAME_CARRIER_HZ
                    && !same_flat_top(a.lo_hz, a.hi_hz, b.lo_hz, b.hi_hz);
                let plain = !a.pedestal && !b.pedestal && a.width_hz <= 1.5 * w && b.width_hz <= 1.5 * w;
                // One carrier logged bare and modulated: both no wider than
                // a channel, on the same peak, whatever the width ratio.
                let one_carrier = a.width_hz <= chan && b.width_hz <= chan && (a.peak_hz - b.peak_hz).abs() <= SAME_CARRIER_HZ;
                // One hump logged twice: both wider than a channel (the peak
                // wanders over the whole hump), mostly overlapping.
                let one_hump = a.width_hz > chan
                    && b.width_hz > chan
                    && overlap(a.lo_hz, a.hi_hz, b.lo_hz, b.hi_hz) >= SAME_HUMP_OVERLAP * a.width_hz.min(b.width_hz);
                let same = !both_proven_apart
                    && (plain && (one_carrier || one_hump)
                    || !a.pedestal
                    && !b.pedestal
                    && a.width_hz <= 1.5 * w
                    && b.width_hz <= 1.5 * w
                    && (raster || !lines || same_peak)
                    && (a.peak_hz - b.peak_hz).abs() <= peak_tol
                    // Without a raster, a channel-sized entry and a wider one
                    // are never the same: a carrier is not a piece of the
                    // hump it stands on (each has its own entry). With a
                    // raster the channel decides: one channel, one emission.
                    && (raster || (comparable && (a.width_hz <= chan) == (b.width_hz <= chan)))
                    && ((lines && same_peak)
                        || (a.centre6_hz - b.centre6_hz).abs() <= h
                        || {
                            // One mostly inside the other.
                            let ov = a.hi_hz.min(b.hi_hz) - a.lo_hz.max(b.lo_hz);
                            ov >= DUPLICATE_OVERLAP * a.width_hz.min(b.width_hz).max(1.0)
                        }));
                if same {
                    // The established one keeps the record; otherwise the
                    // one seen more often.
                    let keep_i = if pa != pb { pa } else { self.entries[i].observations >= self.entries[j].observations };
                    let (keep, drop) = if keep_i { (i, j) } else { (j, i) };
                    let o = self.entries.remove(drop);
                    let k = if keep > drop { keep - 1 } else { keep };
                    self.note_removal(RemovalReason::Duplicate, &o, Some(k));
                    absorb(&mut self.entries[k], o);
                    if drop == i {
                        // Entry i was replaced: restart its comparisons.
                        j = i + 1;
                        continue;
                    }
                    continue;
                }
                j += 1;
            }
            i += 1;
        }
    }

    /// A re-observation verdict "internal" on a narrow line covers the
    /// entries that are the same line seen slightly differently: entries
    /// whose peak lies within the line's extent (or the reverse) and not
    /// wider than an emission.
    fn spread_internal_verdicts(&mut self) {
        let internal: Vec<(f64, f64, f64)> = self
            .entries
            .iter()
            .filter(|e| e.internal_check == InternalCheck::Internal && !e.pedestal && e.width_hz <= InternalCheckCriteria::default().max_width_hz)
            .map(|e| (e.lo_hz - SAME_LINE_HZ, e.hi_hz + SAME_LINE_HZ, e.peak_hz))
            .collect();
        // Only to channel-sized entries: a hump that holds an internal line
        // is not that line.
        let w = self.max_channel_hz(self.max_emission_hz.unwrap_or(DEFAULT_MAX_EMISSION_HZ));
        for e in &mut self.entries {
            if e.internal_check != InternalCheck::NotChecked || e.pedestal || e.width_hz > w || e.identification.is_some_and(|i| i.measured) {
                continue;
            }
            if internal.iter().any(|&(lo, hi, pk)| (lo <= e.peak_hz && e.peak_hz <= hi) || (e.lo_hz <= pk && pk <= e.hi_hz)) {
                e.internal_check = InternalCheck::Internal;
            }
        }
    }

    /// The harmonic comb found by the latest fit, if any: its fundamental
    /// and the number of members.
    pub fn comb(&self) -> Option<(f64, usize)> {
        let f0 = self.entries.iter().find_map(|e| e.comb.map(|c| c.0))?;
        Some((f0, self.entries.iter().filter(|e| e.comb.is_some()).count()))
    }

    /// Looks for a harmonic comb among the persistent entries (see
    /// [`CombCriteria`]) and flags its members. Entries identified as real
    /// signals (by a dwell or a re-observation) are never members.
    fn fit_comb(&mut self, c: &CombCriteria) {
        for e in &mut self.entries {
            e.comb = None;
        }
        let cand: Vec<(usize, f64, f64)> = self
            .entries
            .iter()
            .enumerate()
            .filter(|(_, e)| {
                !e.pedestal
                    && e.seen_fraction() >= c.min_seen_fraction
                    && e.observations >= 3
                    && e.internal_check != InternalCheck::VerifiedReal
                    && !e.identification.is_some_and(|i| i.measured && !matches!(i.kind, SignalKind::NoSignal | SignalKind::Unknown))
                    && e.sample_rate_multiple_hz.is_none()
            })
            .map(|(i, e)| (i, e.centre6_hz, e.width_hz))
            .collect();
        if cand.len() < c.min_members {
            return;
        }
        let tol = c.tolerance_hz;
        // Members of fundamental f0: harmonic number and residual.
        let members = |f0: f64| -> Vec<(usize, u32)> {
            cand.iter()
                .filter_map(|&(i, f, _)| {
                    let n = (f / f0).round();
                    (n >= 1.0 && (f - n * f0).abs() <= tol).then_some((i, n as u32))
                })
                .collect()
        };
        let mut best: Option<(f64, Vec<(usize, u32)>)> = None;
        for (a, &(_, fa, _)) in cand.iter().enumerate() {
            for &(_, fb, _) in &cand[a + 1..] {
                let d = (fb - fa).abs();
                let mut k = 1.0;
                while d / k >= c.min_fundamental_hz {
                    let f0 = d / k;
                    k += 1.0;
                    let m = members(f0);
                    if m.len() < c.min_members || best.as_ref().is_some_and(|b| b.1.len() >= m.len()) {
                        continue;
                    }
                    // Least-squares fundamental over the members, then
                    // members again with it.
                    let (num, den) = m.iter().fold((0.0, 0.0), |(p, q), &(i, n)| (p + self.entries[i].centre6_hz * n as f64, q + (n as f64).powi(2)));
                    let f0 = num / den;
                    let m = members(f0);
                    // Similar shape (widest sighting: the current width of a
                    // wandering member varies from pass to pass).
                    let mut w: Vec<f64> = m.iter().map(|&(i, _)| self.entries[i].widest_hz).collect();
                    w.sort_by(f64::total_cmp);
                    let med = w[w.len() / 2].max(1.0);
                    let m: Vec<(usize, u32)> = m
                        .into_iter()
                        .filter(|&(i, _)| {
                            let x = self.entries[i].widest_hz.max(1.0);
                            x <= med * c.width_ratio && x * c.width_ratio >= med
                        })
                        .collect();
                    // Distinct harmonics, and clearly more of them than chance
                    // would put within the tolerance of some multiple (each
                    // candidate does with probability 2 tol / f0; the margin
                    // covers the many fundamentals tried: a dense synthetic
                    // FM band reaches 5 chance members, the board's comb 7-12).
                    let mut ns: Vec<u32> = m.iter().map(|x| x.1).collect();
                    ns.sort_unstable();
                    ns.dedup();
                    let chance = cand.len() as f64 * 2.0 * tol / f0;
                    let needed = (c.min_members as f64).max(chance + 5.0 * chance.sqrt() + 2.0);
                    // Dense: an internal comb shows most of its harmonics
                    // across the span it covers (board: 7 of 8, 12 of 14);
                    // channels that happen to sit on multiples of a round
                    // frequency (broadcast stations on whole MHz) do not.
                    let dense = ns.len() >= 2 && ns.len() as f64 >= c.min_density * (ns[ns.len() - 1] - ns[0] + 1) as f64;
                    // Not channels on a common grid: members all sitting on
                    // a channel raster (any offset) are a band plan, not a
                    // comb (stations on whole MHz fit every multiple of 1
                    // MHz exactly).
                    let on_grid = [100_000.0, 50_000.0, 25_000.0, 12_500.0, 25_000.0 / 3.0].iter().any(|&g: &f64| {
                        let (cs, sn) = m.iter().fold((0.0, 0.0), |(a, b), &(i, _)| {
                            let th = (self.entries[i].centre6_hz / g).fract() * std::f64::consts::TAU;
                            (a + th.cos(), b + th.sin())
                        });
                        (cs * cs + sn * sn).sqrt() >= 0.9 * m.len() as f64
                    });
                    if dense && !on_grid && (ns.len() as f64) >= needed && best.as_ref().is_none_or(|b| b.1.len() < m.len()) {
                        best = Some((f0, m));
                    }
                }
            }
        }
        if let Some((f0, m)) = best {
            let (nmin, nmax) = (m.iter().map(|x| x.1).min().unwrap_or(0), m.iter().map(|x| x.1).max().unwrap_or(0));
            let mut w: Vec<f64> = m.iter().map(|&(i, _)| self.entries[i].widest_hz).collect();
            w.sort_by(f64::total_cmp);
            let med = w[w.len() / 2].max(1.0);
            for (i, n) in m {
                self.entries[i].comb = Some((f0, n));
            }
            // Once the comb is established, an entry of comb-like shape at a
            // predicted harmonic inside its span is a member too, even if
            // weaker or less persistent than the fit's members (board:
            // harmonic 55 at 127.13 MHz, 10 dB, seen 1 %). An identified
            // signal, a verified one, or a narrow line there stays.
            for e in &mut self.entries {
                if e.comb.is_some()
                    || e.pedestal
                    || e.width_hz <= LINE_MAX_WIDTH_HZ
                    || e.internal_check == InternalCheck::VerifiedReal
                    || e.identification.is_some_and(|i| i.measured && !matches!(i.kind, SignalKind::NoSignal | SignalKind::Unknown))
                {
                    continue;
                }
                let n = (e.centre6_hz / f0).round();
                let shape = e.widest_hz.max(e.width_hz);
                if n >= nmin as f64 && n <= nmax as f64 && (e.centre6_hz - n * f0).abs() <= tol && shape * c.width_ratio >= med && shape <= med * c.width_ratio {
                    e.comb = Some((f0, n as u32));
                }
            }
        }
    }

    /// Closes pass `pass` for the cross-sweep test: `covered(f, sweep)` says
    /// whether that sweep looked at frequency `f` (usable, outside its DC gap).
    /// The frames of one listening of the 433 / 868 MHz bands in pass
    /// `pass`: each goes to its device (a new one if none of its protocol
    /// within [`DEVICE_SAME_HZ`]); `copies`: (copy centre, source centre)
    /// pairs found by content in this listening.
    pub fn note_devices(&mut self, frames: &[DeviceFrame], copies: &[(f64, f64)], pass: u32) {
        let mut seen: Vec<usize> = Vec::new();
        // Unrecognised bursts overlapping a device that is read in other
        // bursts are that device.
        let read = |f: f64, half: f64, devs: &[Device]| {
            devs.iter().any(|d| d.protocol != Device::PULSES && (d.centre_hz - f).abs() <= d.half_hz().max(DEVICE_SAME_HZ) + half)
                || frames.iter().any(|x| x.protocol != Device::PULSES && (x.freq_hz - f).abs() <= (x.band_hz / 2.0).max(DEVICE_SAME_HZ) + half)
        };
        for f in frames {
            if f.protocol == Device::PULSES && read(f.freq_hz, f.band_hz / 2.0, &self.devices) {
                continue;
            }
            let at = self
                .devices
                .iter()
                .position(|d| d.protocol == f.protocol && (d.centre_hz - f.freq_hz).abs() <= DEVICE_SAME_HZ);
            let i = match at {
                Some(i) => i,
                None => {
                    self.devices.push(Device {
                        protocol: f.protocol,
                        remote_tail: f.remote_tail,
                        centre_hz: f.freq_hz,
                        band_hz: f.band_hz,
                        frames: 0,
                        passes: 0,
                        first_pass: pass,
                        last_pass: pass,
                        centre_mask: 0,
                        proven: false,
                        snr_db: f.snr_db,
                        copy_of_hz: None,
                        entry_id: None,
                    });
                    self.devices.len() - 1
                }
            };
            let d = &mut self.devices[i];
            d.centre_hz = (d.centre_hz * d.frames as f64 + f.freq_hz) / (d.frames + 1) as f64;
            d.frames += 1;
            d.band_hz = d.band_hz.max(f.band_hz);
            d.snr_db = d.snr_db.max(f.snr_db);
            d.centre_mask |= 1 << f.centre.min(1);
            d.proven |= f.proven;
            if !seen.contains(&i) {
                seen.push(i);
                if d.passes == 0 || d.last_pass != pass {
                    d.passes += 1;
                }
                d.last_pass = pass;
            }
        }
        for &(copy, source) in copies {
            if let Some(d) = self.devices.iter_mut().find(|d| (d.centre_hz - copy).abs() <= DEVICE_SAME_HZ) {
                d.copy_of_hz = Some(source);
            }
        }
        // Pulses an emitter read since: gone (their row is the device's).
        let devs = self.devices.clone();
        let covered = |d: &Device| d.protocol == Device::PULSES && devs.iter().any(|x| x.protocol != Device::PULSES && (x.centre_hz - d.centre_hz).abs() <= x.half_hz().max(DEVICE_SAME_HZ) + d.band_hz / 2.0);
        for e in &mut self.entries {
            if e.device.is_some_and(|d| covered(&d)) {
                e.device = None;
            }
        }
        self.devices.retain(|d| !covered(d));
        self.place_devices();
    }

    /// The devices of the listening.
    pub fn devices(&self) -> &[Device] {
        &self.devices
    }

    /// Every listed device has an entry of its own, which takes in the
    /// spectral entries inside its band (an FSK device's two tones, the
    /// hump around a remote): one row per device.
    fn place_devices(&mut self) {
        for k in 0..self.devices.len() {
            let d = self.devices[k];
            if !d.listed() {
                continue;
            }
            let (lo, hi) = (d.centre_hz - d.half_hz(), d.centre_hz + d.half_hz());
            let mine = |e: &LogEntry| e.device.is_some_and(|x| x.protocol == d.protocol && (x.centre_hz - d.centre_hz).abs() <= DEVICE_SAME_HZ);
            let i = match self.entries.iter().position(|e| Some(e.id) == d.entry_id || mine(e)) {
                Some(i) => i,
                None => {
                    // A spectral entry under it becomes its row; else a new one.
                    let under = self
                        .entries
                        .iter()
                        .enumerate()
                        .filter(|(_, e)| e.device.is_none() && !e.pedestal && e.lo_hz <= hi && e.hi_hz >= lo && d.takes(e.hi_hz - e.lo_hz))
                        .min_by(|a, b| (a.1.centre_hz - d.centre_hz).abs().total_cmp(&(b.1.centre_hz - d.centre_hz).abs()))
                        .map(|(i, _)| i);
                    match under {
                        Some(i) => i,
                        None => {
                            self.entries.push(self.device_entry(&d));
                            self.next_id += 1;
                            self.entries.len() - 1
                        }
                    }
                }
            };
            let id = self.entries[i].id;
            self.devices[k].entry_id = Some(id);
            // Spectral entries overlapping its band are this device (an FSK
            // tone, the skirt or hump a burst leaves in one sweep); not
            // those much wider than the device, which hold more than it.
            let mut j = 0;
            while j < self.entries.len() {
                let e = &self.entries[j];
                if e.id != id && e.device.is_none() && e.lo_hz <= hi && e.hi_hz >= lo && e.hi_hz - e.lo_hz <= 2.0 * (hi - lo) && d.takes(e.hi_hz - e.lo_hz) {
                    let o = self.entries.remove(j);
                    let at = self.entries.iter().position(|x| x.id == id).expect("kept");
                    self.note_removal(RemovalReason::Fold, &o, Some(at));
                    absorb(&mut self.entries[at], o);
                } else {
                    j += 1;
                }
            }
            let e = self.entries.iter_mut().find(|x| x.id == id).expect("kept");
            e.device = Some(self.devices[k]);
            e.centre_hz = d.centre_hz;
            e.centre6_hz = d.centre_hz;
            e.peak_hz = d.centre_hz;
            // Of a LoRa channel only the middle: a narrow signal elsewhere in
            // it is not joined to its row.
            let half = if d.protocol == Device::LORA { DEVICE_MIN_HALF_HZ } else { hi - d.centre_hz };
            e.lo_hz = d.centre_hz - half;
            e.hi_hz = d.centre_hz + half;
            e.width_hz = d.band_hz;
            e.width_6db_hz = d.band_hz;
            e.snr_db = e.snr_db.max(d.snr_db);
            e.identification = None;
            e.identified_at_hz = None;
            e.tally = crate::ident::Tally::default();
        }
    }

    fn device_entry(&self, d: &Device) -> LogEntry {
        LogEntry {
            id: self.next_id,
            centre_hz: d.centre_hz,
            lo_hz: d.centre_hz - d.half_hz(),
            hi_hz: d.centre_hz + d.half_hz(),
            width_hz: d.band_hz,
            width_6db_hz: d.band_hz,
            peak_hz: d.centre_hz,
            peak_dbfs: f32::NAN,
            snr_db: d.snr_db,
            last_snr_db: d.snr_db,
            hits: 1,
            first_pass: d.first_pass,
            last_pass: d.last_pass,
            flatness_db: 0.0,
            identification: None,
            tally: crate::ident::Tally::default(),
            sample_rate_multiple_hz: None,
            round_multiple_hz: None,
            observations: 0,
            looked: 0,
            image_observations: 0,
            widest_hz: d.band_hz,
            observations_by_sweep: [0, 0],
            looked_by_sweep: [0, 0],
            near_sample_rate_multiple_hz: None,
            internal_check: InternalCheck::NotChecked,
            peak_input_dbfs: f32::NAN,
            sweeps_both: 0,
            sweeps_single: 0,
            pedestal: false,
            identified_at_hz: None,
            checked_at_hz: None,
            sweep_mask: 0,
            mask_pass: d.last_pass,
            truncated: false,
            last_chunk: 0,
            centre6_hz: d.centre_hz,
            comb: None,
            corroborated: 0,
            contradicted: 0,
            run: 0,
            longest_run: 0,
            age_passes: 0,
            cross_tuning: self.cross_tuning,
            on_carrier: false,
            verify_required: self.verify_required,
            check_abandoned: false,
            copy_of_hz: None,
            device: None,
        }
    }

    pub fn end_pass(&mut self, pass: u32, covered: impl Fn(f64, u8) -> bool) {
        self.pass = pass;
        for e in &mut self.entries {
            e.age_passes = (pass + 1).saturating_sub(e.first_pass);
        }
        // An entry re-measured narrower (a merged region now resolved) keeps
        // its identification only if it still holds the frequency it was
        // measured at; otherwise the identification moves to the entry that
        // does (and has none of its own).
        for i in 0..self.entries.len() {
            let e = &self.entries[i];
            let (Some(f), Some(id)) = (e.identified_at_hz, e.identification) else { continue };
            if e.lo_hz <= f && f <= e.hi_hz {
                continue;
            }
            let to = self
                .entries
                .iter()
                .enumerate()
                .filter(|(j, o)| *j != i && !o.pedestal && o.lo_hz <= f && f <= o.hi_hz && !o.identification.is_some_and(|x| x.measured))
                .min_by(|a, b| a.1.width_hz.total_cmp(&b.1.width_hz))
                .map(|(j, _)| j);
            if let Some(j) = to {
                self.entries[j].identification = Some(id);
                self.entries[j].identified_at_hz = Some(f);
                self.entries[j].tally = self.entries[i].tally;
                self.entries[i].identification = None;
                self.entries[i].identified_at_hz = None;
                self.entries[i].tally = crate::ident::Tally::default();
            }
        }
        // A line verified real keeps its verdict where it was verified: if
        // the entry holding the verdict now peaks elsewhere (it was folded
        // into, or re-measured as, a region around a neighbour) and another
        // entry peaks at the verified frequency, the verdict moves there.
        for i in 0..self.entries.len() {
            let e = &self.entries[i];
            let (InternalCheck::VerifiedReal, Some(f)) = (e.internal_check, e.checked_at_hz) else { continue };
            if (e.peak_hz - f).abs() <= VERDICT_PEAK_HZ {
                continue;
            }
            let to = self
                .entries
                .iter()
                .enumerate()
                .filter(|(j, o)| *j != i && !o.pedestal && o.internal_check == InternalCheck::NotChecked && (o.peak_hz - f).abs() <= VERDICT_PEAK_HZ)
                .min_by(|a, b| (a.1.peak_hz - f).abs().total_cmp(&(b.1.peak_hz - f).abs()))
                .map(|(j, _)| j);
            if let Some(j) = to {
                self.entries[j].internal_check = InternalCheck::VerifiedReal;
                self.entries[j].checked_at_hz = Some(f);
                self.entries[i].internal_check = InternalCheck::NotChecked;
                self.entries[i].checked_at_hz = None;
            }
        }
        // An entry left wider than plausible by an earlier pass, not seen in
        // this one, whose extent now holds entries seen in this pass, has been
        // resolved into them: it goes (its identification to the piece that
        // holds the frequency it was measured at).
        if let Some(w) = self.max_emission_hz {
            let mut i = 0;
            while i < self.entries.len() {
                let e = &self.entries[i];
                // Wider than plausible, whether seen in this pass or not
                // (one tuning may detect the block whole while the other
                // resolves it): once its pieces exist, it goes.
                let stale = !e.pedestal && e.width_hz > w;
                let (lo, hi, ident, at, tally) = (e.lo_hz, e.hi_hz, e.identification, e.identified_at_hz, e.tally);
                // Pieces: plausible entries inside it, seen in this pass, or
                // seen more often than it (it is the same RF measured
                // unresolved now and then: a carrier with its hump).
                let obs = e.observations;
                let pieces = stale
                    && self.entries.iter().any(|o| {
                        !o.pedestal && o.width_hz <= w && o.centre6_hz >= lo && o.centre6_hz <= hi && (o.last_pass == pass || o.observations > obs)
                    });
                if !pieces {
                    i += 1;
                    continue;
                }
                let o = self.entries.remove(i);
                self.note_removal(RemovalReason::WideResolved, &o, None);
                if let (Some(id), Some(f)) = (ident, at) {
                    if let Some(o) = self
                        .entries
                        .iter_mut()
                        .filter(|o| !o.pedestal && o.lo_hz <= f && f <= o.hi_hz && !o.identification.is_some_and(|x| x.measured))
                        .min_by(|a, b| a.width_hz.total_cmp(&b.width_hz))
                    {
                        o.identification = Some(id);
                        o.identified_at_hz = Some(f);
                        o.tally = tally;
                    }
                }
            }
        }
        self.dedupe();
        self.mark_on_carrier();
        self.spread_internal_verdicts();
        self.fit_comb(&CombCriteria::default());
        self.place_devices();
        for e in &mut self.entries {
            if e.mask_pass != pass || e.sweep_mask == 0 {
                continue;
            }
            let f = e.peak_hz;
            if !(covered(f, 0) && covered(f, 1)) {
                continue;
            }
            if e.sweep_mask == 0b11 {
                e.sweeps_both += 1;
            } else {
                e.sweeps_single += 1;
            }
        }
    }
}

/// Ties the pieces together for the application's scan loop.
#[derive(Clone, Debug)]
pub struct Scanner {
    cfg: ScanConfig,
    tunes: Vec<Tune>,
    composite: Composite,
    log: SignalLog,
    pass: u32,
    detections: Vec<Detection>,
    /// What each sweep of the pass in progress saw (level over its local
    /// floor, quantized as the composite; 0 = not looked), on the composite
    /// grid: the other tuning's view of a sighting's RF.
    looks: [Vec<u8>; 2],
    /// Sightings of the pass in progress: entry id, sweep, peak frequency,
    /// level over the floor.
    sightings: Vec<(u32, u8, f64, f32)>,
    scratch: DetectScratch,
    chunks: u64,
    last: Option<ChunkInfo>,
    /// Raster phase estimate: sum of unit phasors of clean detection centres.
    phase_acc: (f64, f64, u32),
}

/// Clean detections needed before the raster phase is trusted, and the
/// minimum concentration of their phases (resultant length / count).
const RASTER_MIN_SAMPLES: u32 = 12;
const RASTER_MIN_CONCENTRATION: f64 = 0.5;

/// What the scanner learnt about the last chunk.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ChunkInfo {
    pub centre_hz: f64,
    /// Median local floor, dBFS per bin.
    pub floor_dbfs: f32,
    /// Converter noise implied by that floor, LSB RMS per component (see
    /// `Spectrum::noise_sigma_lsb`).
    pub noise_lsb: f32,
    /// Noise below 0.5 LSB: the quantizer is not dithered, weak signals are
    /// not converted and quantization products may appear as lines. The
    /// application should warn (and run AutoGain for this tuning).
    pub under_dithered: bool,
    pub gains: Option<Gains>,
}

impl Scanner {
    pub fn new(cfg: ScanConfig) -> Self {
        let tunes = plan(&cfg);
        let u = cfg.usable_hz();
        // The composite covers every usable bin of every tuning.
        let lo = cfg.start_hz;
        let hi = tunes.iter().map(|t| t.centre_hz + u / 2.0).fold(cfg.stop_hz, f64::max);
        let mut log = SignalLog::with_spur_criteria(cfg.merge_gap_hz, cfg.spur);
        log.set_cross_tuning(true);
        log.set_max_emission(cfg.max_emission_hz);
        log.set_channel_raster(cfg.channel_raster_hz);
        Scanner {
            composite: Composite::new(lo, hi, cfg.bin_hz),
            log,
            tunes,
            cfg,
            pass: 0,
            detections: Vec::new(),
            looks: [Vec::new(), Vec::new()],
            sightings: Vec::new(),
            scratch: DetectScratch::default(),
            chunks: 0,
            last: None,
            phase_acc: (0.0, 0.0, 0),
        }
    }

    /// Replaces the planned tunings (before the first chunk): recordings
    /// offer only the centres they were made at. The composite grows to
    /// cover them.
    pub fn set_tunes(&mut self, tunes: Vec<Tune>) {
        assert!(self.chunks == 0, "tunings replaced after the scan started");
        if tunes.is_empty() {
            return;
        }
        let u = self.cfg.usable_hz();
        let hi = tunes.iter().map(|t| t.centre_hz + u / 2.0).fold(self.cfg.stop_hz, f64::max);
        self.composite = Composite::new(self.cfg.start_hz, hi, self.cfg.bin_hz);
        self.tunes = tunes;
    }

    /// Channel-raster phase estimated so far (centre of one channel modulo
    /// the raster, in `[0, raster)`), if the band has a raster and enough
    /// clean detections agree on it.
    pub fn raster_phase_hz(&self) -> Option<f64> {
        let r = self.cfg.channel_raster_hz?;
        let (c, s, n) = self.phase_acc;
        if n < RASTER_MIN_SAMPLES || (c * c + s * s).sqrt() < RASTER_MIN_CONCENTRATION * n as f64 {
            return None;
        }
        Some((s.atan2(c) / std::f64::consts::TAU * r).rem_euclid(r))
    }

    /// Information on the last chunk added.
    pub fn last_chunk(&self) -> Option<ChunkInfo> {
        self.last
    }

    pub fn config(&self) -> &ScanConfig {
        &self.cfg
    }

    /// Tunings of one pass, in order.
    pub fn tunes(&self) -> &[Tune] {
        &self.tunes
    }

    /// Index of the pass in progress (0-based).
    pub fn pass(&self) -> u32 {
        self.pass
    }

    /// Passes finished with [`Scanner::end_pass`].
    pub fn passes_completed(&self) -> u32 {
        self.pass
    }

    /// Whether sweep `sweep` of the plan observes frequency `f` (inside a
    /// tuning's usable band, outside its DC gap, with a 2 kHz margin).
    pub fn covered(&self, f: f64, sweep: u8) -> bool {
        let (u, dc) = (self.cfg.usable_hz() / 2.0 - 2_000.0, self.cfg.dc_hz() / 2.0 + 2_000.0);
        self.tunes.iter().any(|t| t.sweep == sweep && {
            let d = (f - t.centre_hz).abs();
            d <= u && d >= dc
        })
    }

    /// Adds one chunk (dBFS, ascending, centre at index N/2) taken with
    /// unknown gains. See [`Scanner::add_chunk_at`].
    pub fn add_chunk(&mut self, centre_hz: f64, spectrum_dbfs: &[f32]) -> &[Detection] {
        self.add_chunk_at(centre_hz, spectrum_dbfs, None)
    }

    /// Adds one chunk taken with `gains` (pass the gains AutoGain chose for
    /// this tuning). Returns the chunk's detections, already merged into the
    /// log. Detections outside `[start, stop]` are dropped. Pass the
    /// `centre_hz` of the [`Tune`] so the sweep is known for the cross-sweep
    /// artefact test. Detection uses levels relative to the local floor only,
    /// so it does not depend on the gains.
    pub fn add_chunk_at(&mut self, centre_hz: f64, spectrum_dbfs: &[f32], gains: Option<Gains>) -> &[Detection] {
        self.detections.clear();
        self.scratch.set_raster_phase(self.raster_phase_hz());
        let floor = detect(centre_hz, spectrum_dbfs, &self.cfg, &mut self.scratch, &mut self.detections);
        // Raster phase from clean, strong, complete emissions of plausible
        // width (their centres sit on channel centres, offset by the board's
        // crystal error).
        if let Some(r) = self.cfg.channel_raster_hz {
            let mw = self.cfg.max_emission_hz.unwrap_or(r);
            for d in &self.detections {
                if !d.truncated && !d.pedestal && d.snr_db >= CONFIRM_SINGLE_SNR_DB && d.width_hz <= mw && d.width_hz >= 1_500.0 {
                    let th = (d.centre_hz / r).fract() * std::f64::consts::TAU;
                    self.phase_acc.0 += th.cos();
                    self.phase_acc.1 += th.sin();
                    self.phase_acc.2 += 1;
                }
            }
        }
        let gain_db = gains.map(|g| g.total() as f32).unwrap_or(f32::NAN);
        let input_floor = if gain_db.is_nan() { floor } else { floor - gain_db };
        let (u, dc) = (self.cfg.usable_hz(), self.cfg.dc_hz());
        self.composite
            .add(centre_hz, self.cfg.sample_rate, self.scratch.over_floor_db(), u, dc, input_floor);
        let noise = noise_lsb(floor, spectrum_dbfs.len(), self.cfg.window);
        self.last = Some(ChunkInfo { centre_hz, floor_dbfs: floor, noise_lsb: noise, under_dithered: noise < 0.5, gains });
        let sweep = self.tunes.iter().find(|t| (t.centre_hz - centre_hz).abs() < 1.0).map(|t| t.sweep);
        let (a, b) = (self.cfg.start_hz, self.cfg.stop_hz);
        self.detections.retain(|d| d.hi_hz >= a && d.lo_hz <= b);
        // One opportunity for every entry this chunk looked at.
        let (uh, dh) = (u / 2.0, dc / 2.0);
        self.log.note_looked(sweep, |f| {
            let d = (f - centre_hz).abs();
            d <= uh && d >= dh
        });
        let chunk = self.chunks;
        self.chunks += 1;
        if let Some(sw) = sweep {
            let n = self.composite.len();
            let look = &mut self.looks[sw.min(1) as usize];
            if look.len() != n {
                look.clear();
                look.resize(n, 0);
            }
            let (start, bin) = (self.composite.start_hz(), self.composite.bin_hz());
            map_chunk(start, bin, n, centre_hz, self.cfg.sample_rate, self.scratch.over_floor_db(), u, dc, |j, v| {
                if !v.is_nan() {
                    look[j] = look[j].max(quantize(v));
                }
            });
        }
        for d in &self.detections {
            let id = self.log.add_seen(d, self.pass, sweep, chunk, gain_db);
            if let Some(sw) = sweep {
                self.sightings.push((id, sw.min(1), d.peak_hz, d.snr_db));
            }
            if let Some(c) = self.log.carrier_of(d) {
                let id = self.log.add_seen(&c, self.pass, sweep, chunk, gain_db);
                if let Some(sw) = sweep {
                    self.sightings.push((id, sw.min(1), c.peak_hz, c.snr_db));
                }
            }
        }
        &self.detections
    }

    /// The other tuning's verdict on a sighting at `peak_hz`, `snr_db` over
    /// its floor, by sweep `sweep` (see [`SignalLog::note_cross_look`]). What
    /// is compared is the feature, not merely "something there": the other
    /// tuning's level at that RF (highest within [`SAME_LINE_HZ`], over its own
    /// floor) within [`CORROBORATE_DB`] of the sighting's level, and no lower
    /// than [`CORROBORATE_BELOW_THRESHOLD_DB`] under the threshold, corroborates: a carrier keeps
    /// its level from one tuning to the next (floors and gains differ by a
    /// few dB). More than [`CONTRADICT_DB`] lower (or at the floor) contradicts:
    /// the peak is not there; the texture of a broad hump present at that RF
    /// in both tunings (its peaks fall elsewhere in each) contradicts too.
    /// In between, or not looked at: no verdict.
    fn cross_look(&self, sweep: u8, peak_hz: f64, snr_db: f32) -> Option<bool> {
        let other = &self.looks[1 - sweep.min(1) as usize];
        if other.is_empty() {
            return None;
        }
        let bin = self.composite.bin_hz();
        let c = ((peak_hz - self.composite.start_hz()) / bin).floor() as isize;
        let r = (SAME_LINE_HZ / bin).ceil() as isize;
        let mut best: Option<f32> = None;
        for j in (c - r).max(0)..=(c + r).min(other.len() as isize - 1) {
            if let Some(v) = dequantize(other[j as usize]) {
                best = Some(best.map_or(v, |b| b.max(v)));
            }
        }
        let v = best?;
        if v >= self.cfg.threshold_db - CORROBORATE_BELOW_THRESHOLD_DB && v >= snr_db - CORROBORATE_DB {
            Some(true)
        } else if v <= FLOOR_LOOK_DB || v <= snr_db - CONTRADICT_DB {
            Some(false)
        } else {
            None
        }
    }

    /// Ends the pass: runs the cross-sweep test and advances the pass index.
    pub fn end_pass(&mut self) {
        let (u, dc) = (self.cfg.usable_hz() / 2.0 - 2_000.0, self.cfg.dc_hz() / 2.0 + 2_000.0);
        let tunes = &self.tunes;
        let covered = |f: f64, sweep: u8| {
            tunes.iter().any(|t| t.sweep == sweep && {
                let d = (f - t.centre_hz).abs();
                d <= u && d >= dc
            })
        };
        // Cross-tuning verdicts, once per entry and pass: corroborated if
        // any sighting is, else contradicted if any is.
        let mut verdicts: Vec<(u32, Option<bool>)> = Vec::with_capacity(self.sightings.len());
        for &(id, sw, f, snr) in &self.sightings {
            let v = self.cross_look(sw, f, snr);
            match verdicts.iter_mut().find(|x| x.0 == id) {
                Some(x) => {
                    x.1 = match (x.1, v) {
                        (Some(true), _) | (_, Some(true)) => Some(true),
                        (Some(false), _) | (_, Some(false)) => Some(false),
                        _ => None,
                    }
                }
                None => verdicts.push((id, v)),
            }
        }
        for (id, v) in verdicts {
            self.log.note_cross_look(id, v);
        }
        self.sightings.clear();
        for l in &mut self.looks {
            l.fill(0);
        }
        self.log.end_pass(self.pass, covered);
        self.log.mark_copies(self.cfg.sample_rate);
        self.pass += 1;
    }

    pub fn composite(&self) -> &Composite {
        &self.composite
    }

    pub fn log(&self) -> &SignalLog {
        &self.log
    }

    pub fn log_mut(&mut self) -> &mut SignalLog {
        &mut self.log
    }
}

#[cfg(test)]
mod device_tests {
    use super::*;

    fn frame(protocol: &'static str, mhz: f64, centre: u8) -> DeviceFrame {
        DeviceFrame { protocol, remote_tail: None, freq_hz: mhz * 1e6, band_hz: 12e3, snr_db: 20.0, centre, proven: false }
    }

    /// LoRa: a header makes the row, a second pass or a CRC confirms it.
    #[test]
    fn lora_rows() {
        let lora = |mhz: f64, proven| DeviceFrame { band_hz: 125e3, snr_db: -8.0, proven, ..frame(Device::LORA, mhz, 0) };
        let mut log = SignalLog::new(1_000.0);
        log.note_devices(&[lora(433.775, false)], &[], 0);
        let row = |log: &SignalLog, mhz: f64| log.entries().iter().find_map(|e| e.device.filter(|d| (d.centre_hz - mhz * 1e6).abs() < 1.0)).map(|d| d.confirmed());
        assert_eq!(row(&log, 433.775), Some(false));
        log.note_devices(&[lora(433.775, false), lora(433.9, true)], &[], 1);
        assert_eq!((row(&log, 433.775), row(&log, 433.9)), (Some(true), Some(true)));
        let d = log.devices()[0];
        assert!(d.takes(60e3) && !d.takes(8e3));
        assert_eq!(log.entries().len(), 2);
    }

    /// One row per device; confirmed only from two listening centres;
    /// a copy found by content is not confirmed; pulses need two passes
    /// and go when a device is read there.
    #[test]
    fn devices_rows_and_confirmation() {
        let mut log = SignalLog::new(1_000.0);
        log.note_devices(&[frame("oregon", 433.957, 0), frame("oregon", 433.958, 0)], &[], 0);
        let rows: Vec<&LogEntry> = log.entries().iter().filter(|e| e.device.is_some()).collect();
        assert_eq!(rows.len(), 1);
        let d = rows[0].device.unwrap();
        assert_eq!((d.frames, d.passes), (2, 1));
        assert!(!d.confirmed());
        log.note_devices(&[frame("oregon", 433.956, 0)], &[], 1);
        assert!(!log.devices()[0].confirmed(), "same centre twice is not a confirmation");
        log.note_devices(&[frame("oregon", 433.957, 1)], &[], 2);
        assert!(log.devices()[0].confirmed());
        assert_eq!(log.entries().iter().filter(|e| e.device.is_some()).count(), 1);
        // A copy, by content.
        log.note_devices(&[frame("jack", 433.25, 0), frame("jack", 433.45, 0)], &[(433.45e6, 433.25e6)], 3);
        log.note_devices(&[frame("jack", 433.25, 1), frame("jack", 433.45, 1)], &[], 4);
        let copy = log.devices().iter().find(|d| (d.centre_hz - 433.45e6).abs() < 1.0).unwrap();
        assert!(copy.copy_of_hz.is_some() && !copy.confirmed());
        // Pulses: listed only after two passes, never confirmed.
        log.note_devices(&[frame(Device::PULSES, 434.5, 0)], &[], 5);
        assert!(!log.entries().iter().any(|e| e.device.is_some_and(|d| d.protocol == Device::PULSES)));
        log.note_devices(&[frame(Device::PULSES, 434.5, 1)], &[], 6);
        let p = log.entries().iter().find(|e| e.device.is_some_and(|d| d.protocol == Device::PULSES)).unwrap();
        assert!(!p.device.unwrap().confirmed());
        // Read later as a device: the pulses row goes.
        log.note_devices(&[frame("keeloq", 434.501, 0)], &[], 7);
        assert!(!log.entries().iter().any(|e| e.device.is_some_and(|d| d.protocol == Device::PULSES)));
    }
}
