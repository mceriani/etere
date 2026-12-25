//! Generic burst analysis: down-conversion around the burst, modulation
//! class (on-off keying, 2-level FSK, chirp, carrier, other), pulse/gap or
//! symbol timing, deviation, and the bits after the usual line codes.
//!
//! Bit conventions (the same as the descriptions most device formats are
//! written in): pulse width, short pulse = 1; pulse position, short gap = 0;
//! Manchester, high-then-low half bits = 1; FSK, upper frequency = 1;
//! differential Manchester, no mid-bit transition = 1.

use super::bits::Bits;
use super::detect::RawBurst;
use num_complex::Complex32;
use std::f64::consts::PI;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ModClass {
    /// On-off keying (amplitude).
    Ook,
    /// 2-level frequency shift keying.
    Fsk,
    /// Frequency sweeps (chirp spread spectrum, e.g. LoRa).
    Chirp,
    /// One unmodulated pulse.
    Carrier,
    /// Anything else (or too weak to tell).
    Other,
}

impl ModClass {
    pub fn name(self) -> &'static str {
        match self {
            ModClass::Ook => "OOK",
            ModClass::Fsk => "FSK",
            ModClass::Chirp => "chirp",
            ModClass::Carrier => "carrier",
            ModClass::Other => "other",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LineCode {
    /// Pulse width (short pulse = 1).
    Pwm,
    /// Pulse position / gap width (short gap = 0).
    Ppm,
    /// Manchester (high-low = 1).
    Manchester,
    /// Differential Manchester (no mid-bit transition = 1).
    DiffManchester,
    /// Levels sampled at the symbol rate.
    Nrz,
    Unknown,
}

impl LineCode {
    pub fn name(self) -> &'static str {
        match self {
            LineCode::Pwm => "PWM",
            LineCode::Ppm => "PPM",
            LineCode::Manchester => "Manchester",
            LineCode::DiffManchester => "differential Manchester",
            LineCode::Nrz => "NRZ",
            LineCode::Unknown => "?",
        }
    }
}

/// A duration cluster: centre (us) and count.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Cluster {
    pub us: f32,
    pub count: u32,
}

#[derive(Clone, Debug, Default)]
pub struct Row {
    /// Bits after the line code.
    pub bits: Bits,
    /// Bits before decoding (for codes that halve the rate: the half-bit / chip stream).
    pub raw: Option<Bits>,
    /// FSK: length of the leading alternating preamble (bits of `bits`).
    pub preamble: usize,
}

#[derive(Clone, Debug)]
pub struct Analysis {
    /// Refined centre relative to the input centre (Hz).
    pub offset_hz: f64,
    /// Rate of the down-converted burst (Hz).
    pub rate: f64,
    /// From the first to the last "on" sample (s).
    pub on_s: f64,
    /// Start of the signal inside the burst record (s from its first sample).
    pub start_s: f64,
    /// Signal over noise in the analysis bandwidth (dB).
    pub level_db: f32,
    /// Noise power in the analysis band (dBFS).
    pub noise_dbfs: f32,
    pub class: ModClass,
    /// OOK: pulse and gap clusters (us); separator gaps (between rows).
    pub pulses: Vec<Cluster>,
    pub gaps: Vec<Cluster>,
    pub separators: Vec<Cluster>,
    /// OOK: the pulse/gap sequence (us), signed: + pulse, - gap.
    pub timeline: Vec<i32>,
    /// FSK: half the distance between the two tones (Hz).
    pub deviation_hz: f32,
    /// Symbol period (us) for NRZ / Manchester / FSK.
    pub symbol_us: f32,
    pub code: LineCode,
    pub rows: Vec<Row>,
    /// FSK: the bimodality figure (tone distance / spread) and fraction of the minor tone.
    pub fsk_quality: (f32, f32),
    /// Carrier / other: spread (standard deviation) of the frequency smoothed over 0.2 ms (Hz).
    pub freq_sd_hz: f32,
    /// Chirp: swept band (Hz), chirp duration (s) and number of chirps of that duration.
    pub chirp_bw_hz: f32,
    pub chirp_s: f32,
    pub chirps: u32,
}

impl Analysis {
    fn empty(offset_hz: f64, rate: f64) -> Self {
        Self {
            offset_hz,
            rate,
            on_s: 0.0,
            start_s: 0.0,
            level_db: 0.0,
            noise_dbfs: -200.0,
            class: ModClass::Other,
            pulses: Vec::new(),
            gaps: Vec::new(),
            separators: Vec::new(),
            timeline: Vec::new(),
            deviation_hz: 0.0,
            symbol_us: 0.0,
            code: LineCode::Unknown,
            rows: Vec::new(),
            fsk_quality: (0.0, 0.0),
            freq_sd_hz: 0.0,
            chirp_bw_hz: 0.0,
            chirp_s: 0.0,
            chirps: 0,
        }
    }

    /// An empty analysis of the given class (decoder tests).
    #[cfg(test)]
    pub(crate) fn empty_for_tests(class: ModClass) -> Self {
        Self { class, level_db: 20.0, ..Self::empty(0.0, 250e3) }
    }

    /// Symbol rate (Bd) for NRZ / Manchester / FSK.
    pub fn baud(&self) -> f32 {
        if self.symbol_us > 0.0 {
            1e6 / self.symbol_us
        } else {
            0.0
        }
    }
}

/// The down-converted burst.
pub struct Baseband {
    pub rate: f64,
    pub y: Vec<Complex32>,
    /// Samples (at `rate`) before the first hot frame.
    pub lead: usize,
}

/// Minimum rate of the analysis (Hz).
const MIN_RATE: f64 = 200e3;

/// Mixes the burst to 0 Hz (offset `offset_hz` from the input centre),
/// low-passes it to `cutoff_hz` and decimates to >= 250 kHz.
pub fn downconvert(b: &RawBurst, in_rate: f64, offset_hz: f64, cutoff_hz: f64) -> Baseband {
    let want = MIN_RATE.max(4.0 * cutoff_hz);
    let d = ((in_rate / want).floor() as usize).max(1);
    let rate = in_rate / d as f64;
    let n = b.samples();
    // Mixer with renormalised phasor.
    let step = Complex32::from_polar(1.0, (-2.0 * PI * offset_hz / in_rate) as f32);
    let mut ph = Complex32::new(1.0, 0.0);
    // First stage: third-order CIC kernel (three boxcars of d) applied at the output instants.
    let k1: Vec<f32> = if d > 1 { cic3(d) } else { vec![1.0] };
    let mut x = Vec::with_capacity(n);
    for (i, s) in b.iq.as_chunks::<2>().0.iter().enumerate() {
        let v = Complex32::new(s[0] as f32 - b.dc.0, s[1] as f32 - b.dc.1) * (1.0 / 128.0);
        x.push(v * ph);
        ph *= step;
        if i & 1023 == 1023 {
            ph /= ph.norm();
        }
    }
    let m = n / d;
    let mut y1 = Vec::with_capacity(m);
    for o in 0..m {
        let end = o * d + d; // exclusive; kernel centred-ish
        let mut acc = Complex32::new(0.0, 0.0);
        for (t, &h) in k1.iter().enumerate() {
            if t >= end {
                break;
            }
            acc += x[end - 1 - t] * h;
        }
        y1.push(acc);
    }
    // Second stage: windowed-sinc low-pass at the output rate.
    let trans = (0.75 * cutoff_hz).max(4e3);
    let mut taps = ((3.6 * rate / trans).ceil() as usize) | 1;
    taps = taps.clamp(15, 255);
    let h = lowpass(cutoff_hz / rate, taps);
    let half = taps / 2;
    // y[o] = sum over t of h[t] * y1[o + half - t], the taps outside y1 left
    // out: the valid taps are one contiguous range, walked without a test
    // per tap (the same sums in the same order, about 15 times faster).
    let mut y = vec![Complex32::new(0.0, 0.0); m];
    for (o, out) in y.iter_mut().enumerate() {
        let idx = o + half;
        let t_lo = (idx + 1).saturating_sub(m);
        let t_hi = idx.min(taps - 1);
        if t_lo > t_hi {
            continue;
        }
        let (mut re, mut im) = (0.0f32, 0.0f32);
        for (&c, z) in h[t_lo..=t_hi].iter().zip(y1[idx - t_hi..=idx - t_lo].iter().rev()) {
            re += z.re * c;
            im += z.im * c;
        }
        *out = Complex32::new(re, im);
    }
    Baseband { rate, y, lead: b.lead / d }
}

fn cic3(d: usize) -> Vec<f32> {
    let b = vec![1.0f32; d];
    let c = conv(&conv(&b, &b), &b);
    let s: f32 = c.iter().sum();
    c.iter().map(|v| v / s).collect()
}

fn conv(a: &[f32], b: &[f32]) -> Vec<f32> {
    let mut r = vec![0.0; a.len() + b.len() - 1];
    for (i, &x) in a.iter().enumerate() {
        for (j, &y) in b.iter().enumerate() {
            r[i + j] += x * y;
        }
    }
    r
}

/// Blackman-windowed sinc low-pass, cutoff as a fraction of the rate, unit DC gain.
pub fn lowpass(fc: f64, taps: usize) -> Vec<f32> {
    let m = (taps - 1) as f64;
    let mut h: Vec<f64> = (0..taps)
        .map(|i| {
            let x = i as f64 - m / 2.0;
            let s = if x == 0.0 { 2.0 * fc } else { (2.0 * PI * fc * x).sin() / (PI * x) };
            let w = 0.42 - 0.5 * (2.0 * PI * i as f64 / m).cos() + 0.08 * (4.0 * PI * i as f64 / m).cos();
            s * w
        })
        .collect();
    let s: f64 = h.iter().sum();
    for v in &mut h {
        *v /= s;
    }
    h.into_iter().map(|v| v as f32).collect()
}

/// Runs of a boolean sequence: (state, length).
fn runs(v: &[bool]) -> Vec<(bool, usize)> {
    let mut r: Vec<(bool, usize)> = Vec::new();
    for &b in v {
        match r.last_mut() {
            Some((s, n)) if *s == b => *n += 1,
            _ => r.push((b, 1)),
        }
    }
    r
}

/// Removes runs shorter than `min` (inside the sequence) by merging them into their neighbours.
fn deglitch(v: &mut [bool], min: usize) {
    if min <= 1 {
        return;
    }
    let r = runs(v);
    let mut pos = 0;
    for (i, &(s, n)) in r.iter().enumerate() {
        if n < min && i > 0 && i + 1 < r.len() {
            for x in &mut v[pos..pos + n] {
                *x = !s;
            }
        }
        pos += n;
    }
}

/// Clusters positive durations: sorted, a new cluster when a value exceeds the
/// running mean by more than 30 %. Clusters below 4 % of the values are kept
/// but flagged by the caller via their count.
pub fn cluster(values: &[f32]) -> Vec<Cluster> {
    let mut v: Vec<f32> = values.iter().cloned().filter(|x| *x > 0.0).collect();
    v.sort_by(|a, b| a.total_cmp(b));
    let mut out: Vec<(f64, u32)> = Vec::new();
    for x in v {
        match out.last_mut() {
            Some((s, c)) if (x as f64) <= 1.3 * (*s / *c as f64) => {
                *s += x as f64;
                *c += 1;
            }
            _ => out.push((x as f64, 1)),
        }
    }
    out.into_iter().map(|(s, c)| Cluster { us: (s / c as f64) as f32, count: c }).collect()
}

fn significant(c: &[Cluster], total: u32) -> Vec<Cluster> {
    c.iter().cloned().filter(|x| x.count as f32 >= 0.06 * total as f32 && x.count >= 2).collect()
}

/// Analyses one burst at the input rate `in_rate`.
pub fn analyse(b: &RawBurst, in_rate: f64) -> Analysis {
    let bw = (b.hi_hz - b.lo_hz).max(1.0);
    let cutoff = (bw / 2.0 + 5e3).max(10e3);
    let centre = 0.5 * (b.lo_hz + b.hi_hz);
    let bb = downconvert(b, in_rate, centre, cutoff);
    let mut a = Analysis::empty(centre, bb.rate);
    let n = bb.y.len();
    if n < 64 {
        return a;
    }
    let p: Vec<f32> = bb.y.iter().map(|c| c.norm_sqr()).collect();
    // Noise from the margins (away from the filter edges).
    let mg = ((0.002 * bb.rate) as usize).min(n / 4);
    let skip = mg / 5;
    let head = mean(&p[skip..(mg * 3 / 4).max(skip + 1)]);
    let tail = mean(&p[n - (mg * 3 / 4).max(skip + 1)..n - skip]);
    let noise = head.min(tail).max(1e-12);
    // Fine envelope: power averaged over about one period of the cutoff.
    let wf = ((bb.rate / (2.0 * cutoff)).round() as usize).max(1);
    let pf = movavg(&p, wf);
    let mut sorted = pf.clone();
    let k = (0.95 * (n - 1) as f32) as usize;
    let high = *sorted.select_nth_unstable_by(k, |x, y| x.total_cmp(y)).1;
    a.noise_dbfs = 10.0 * noise.log10();
    a.level_db = 10.0 * (high / noise).max(1e-6).log10();
    if a.level_db < 6.0 {
        return a;
    }
    let thr = (noise * high).sqrt();
    let mut on = mask(&pf, thr);
    deglitch(&mut on, wf.max(2));
    // Packets: envelope over 0.3 ms, gaps under 0.6 ms bridged.
    let wc = ((0.0003 * bb.rate) as usize).max(wf);
    let mut pk = mask(&movavg(&p, wc), thr);
    deglitch(&mut pk, (0.0006 * bb.rate) as usize);
    let (Some(f0), Some(f1)) = (on.iter().position(|&x| x), on.iter().rposition(|&x| x)) else {
        return a;
    };
    a.start_s = f0 as f64 / bb.rate;
    a.on_s = (f1 + 1 - f0) as f64 / bb.rate;
    let r = runs(&on);
    let packets = runs(&pk);
    // On-off keying leaves gaps at the noise level between its first and
    // last pulse. Two-means of the fine envelope there: the lower group near
    // the noise and holding >= 15 % of the samples means deep gaps.
    let inside: Vec<f32> = pf[f0..=f1].iter().map(|&x| (x.max(1e-12) / noise).log10()).collect();
    let (lo_db, _, _, lo_share) = if inside.len() >= 16 { two_means(&inside) } else { (1.0, 1.0, 1.0, 0.0) };
    let deep_gaps = lo_db < 0.3 && lo_share >= 0.15;
    let pulses_n = r.iter().filter(|x| x.0).count();
    // Instantaneous frequency during the "on" samples (away from edges).
    let fq: Vec<f32> = (0..n)
        .map(|i| if i == 0 { 0.0 } else { ((bb.y[i] * bb.y[i - 1].conj()).arg() as f64 * bb.rate / (2.0 * PI)) as f32 })
        .collect();
    let fs = movavg(&fq, 3);
    let mut onf: Vec<f32> = Vec::new();
    {
        let mut pos = 0;
        for &(s, len) in &r {
            if s && len > 6 {
                let e = (len / 10).max(2);
                onf.extend_from_slice(&fs[pos + e..pos + len - e]);
            }
            pos += len;
        }
    }
    if onf.len() < 16 {
        return a;
    }
    // Two tones: best bimodality over three smoothing lengths (the noise of
    // the frequency falls with smoothing, the tones stay apart).
    let (mut m0, mut m1, mut q, mut minor) = (0.0f32, 0.0f32, 0.0f32, 0.0f32);
    for w in [1usize, 2, 4] {
        let v: Vec<f32> = if w == 1 { onf.clone() } else { movavg(&onf, w) };
        let (x0, x1, sw, mi) = two_means(&v);
        let qq = (x1 - x0) / sw.max(1.0);
        if w == 1 {
            // Tone frequencies from the least smoothed version (smoothing pulls them together).
            (m0, m1) = (x0, x1);
        }
        if qq > q {
            (q, minor) = (qq, mi);
        }
    }
    a.fsk_quality = (q, minor);
    let us = 1e6 / bb.rate;
    let two_tones = q > 3.0 && minor > 0.1 && (m1 - m0) > 1500.0;
    if chirpiness(&onf, bb.rate, cutoff) {
        a.class = ModClass::Chirp;
        a.offset_hz = centre + median(&onf) as f64;
        chirp_timing(&mut a, &onf, bb.rate);
    } else if pulses_n >= 3 && deep_gaps && !(two_tones && q > 3.5) {
        a.class = ModClass::Ook;
        a.offset_hz = centre + mean(&onf) as f64;
        // Slow keying: smooth the envelope over a quarter of the shortest real
        // runs and slice again. Shortest real run: the duration-weighted 5th
        // percentile of the runs inside the burst (glitches weigh little).
        let mut lens: Vec<usize> = Vec::new();
        let mut pos = 0;
        for &(_, len) in &r {
            if pos >= f0 && pos + len <= f1 + 1 {
                lens.push(len);
            }
            pos += len;
        }
        lens.sort_unstable();
        let p5 = lens.iter().sum::<usize>() / 20;
        let mut acc = 0;
        let short = lens.iter().find(|&&x| {
            acc += x;
            acc > p5
        }).copied().unwrap_or(0) as f32;
        let w2 = (0.25 * short) as usize;
        if w2 >= 2 * wf {
            let mut on2 = mask(&movavg(&p, w2), thr);
            deglitch(&mut on2, w2);
            if let (Some(g0), Some(g1)) = (on2.iter().position(|&x| x), on2.iter().rposition(|&x| x)) {
                ook_bits(&mut a, &runs(&on2), us, g0, g1);
            }
        } else {
            ook_bits(&mut a, &r, us, f0, f1);
        }
        // One pulse after slicing (the rest were noise dips): a carrier.
        if a.timeline.iter().filter(|&&x| x > 0).count() == 1 {
            a.class = ModClass::Carrier;
            a.rows.clear();
            a.code = LineCode::Unknown;
            a.freq_sd_hz = freq_sd(&onf, bb.rate);
        }
    } else if two_tones {
        a.class = ModClass::Fsk;
        let mid = 0.5 * (m0 + m1);
        a.offset_hz = centre + mid as f64;
        a.deviation_hz = 0.5 * (m1 - m0);
        fsk_bits(&mut a, &fq, &fs, &packets, mid, us);
    } else {
        a.offset_hz = centre + mean(&onf) as f64;
        a.freq_sd_hz = freq_sd(&onf, bb.rate);
        a.class = if packets.iter().filter(|x| x.0).count() == 1 && !deep_gaps { ModClass::Carrier } else { ModClass::Other };
    }
    a
}

/// Spread of the frequency smoothed over 0.2 ms (Hz).
fn freq_sd(f: &[f32], rate: f64) -> f32 {
    let sm = movavg(f, ((0.0002 * rate) as usize).max(1));
    let mu = mean(&sm);
    (sm.iter().map(|&x| ((x - mu) as f64).powi(2)).sum::<f64>() / sm.len() as f64).sqrt() as f32
}

/// Moving average over `w` samples, centred.
fn movavg(v: &[f32], w: usize) -> Vec<f32> {
    let n = v.len();
    if w <= 1 || n == 0 {
        return v.to_vec();
    }
    let mut c = Vec::with_capacity(n + 1);
    let mut acc = 0.0f64;
    c.push(0.0);
    for &x in v {
        acc += x as f64;
        c.push(acc);
    }
    let h = w / 2;
    (0..n)
        .map(|i| {
            let a = i.saturating_sub(h);
            let b = (i + w - h).min(n);
            ((c[b] - c[a]) / (b - a) as f64) as f32
        })
        .collect()
}

/// On/off with hysteresis (+-1 dB) around `thr`.
fn mask(p: &[f32], thr: f32) -> Vec<bool> {
    let (on_t, off_t) = (thr * 1.25, thr / 1.25);
    let mut st = false;
    p.iter()
        .map(|&v| {
            if st && v < off_t {
                st = false;
            } else if !st && v > on_t {
                st = true;
            }
            st
        })
        .collect()
}

fn mean(v: &[f32]) -> f32 {
    if v.is_empty() {
        return 0.0;
    }
    (v.iter().map(|&x| x as f64).sum::<f64>() / v.len() as f64) as f32
}

fn median(v: &[f32]) -> f32 {
    let mut s = v.to_vec();
    let m = s.len() / 2;
    *s.select_nth_unstable_by(m, |a, b| a.total_cmp(b)).1
}

/// Two-means of a sample: (low mean, high mean, pooled spread, minor fraction).
fn two_means(v: &[f32]) -> (f32, f32, f32, f32) {
    let mut s = v.to_vec();
    let n = s.len();
    s.sort_by(|a, b| a.total_cmp(b));
    let mut lo = s[n / 4];
    let mut hi = s[3 * n / 4];
    let mut cut = 0;
    for _ in 0..8 {
        let mid = 0.5 * (lo + hi);
        cut = s.partition_point(|&x| x < mid);
        if cut == 0 || cut == n {
            break;
        }
        lo = mean(&s[..cut]);
        hi = mean(&s[cut..]);
    }
    if cut == 0 || cut == n {
        return (lo, hi, 1.0, 0.0);
    }
    let var: f64 = s[..cut].iter().map(|&x| ((x - lo) as f64).powi(2)).sum::<f64>() + s[cut..].iter().map(|&x| ((x - hi) as f64).powi(2)).sum::<f64>();
    let sd = (var / n as f64).sqrt() as f32;
    let minor = cut.min(n - cut) as f32 / n as f32;
    (lo, hi, sd, minor)
}

/// True when the frequency keeps sweeping one way over most of the signal.
fn chirpiness(f: &[f32], rate: f64, cutoff: f64) -> bool {
    // Slow sweeps need longer steps to rise above the frequency noise; the
    // wraps of fast sweeps spoil long steps: the best of three lengths.
    [64e-6, 256e-6, 1024e-6].iter().any(|&d| chirpiness_at(f, ((rate * d) as usize).max(4), cutoff))
}

fn chirpiness_at(f: &[f32], k: usize, cutoff: f64) -> bool {
    if f.len() < 8 * k {
        return false;
    }
    let mut s = f.to_vec();
    s.sort_by(|a, b| a.total_cmp(b));
    let spread = s[s.len() * 9 / 10] - s[s.len() / 10];
    if (spread as f64) < 0.6 * cutoff {
        return false;
    }
    // Steps across a wrap (or a tone change) are left out.
    let (mut up, mut tot) = (0usize, 0usize);
    let mut i = 0;
    while i + k < f.len() {
        let d = f[i + k] - f[i];
        if d.abs() < 0.4 * spread {
            up += (d > 0.0) as usize;
            tot += 1;
        }
        i += k / 2;
    }
    tot >= 8 && up.max(tot - up) as f32 > 0.8 * tot as f32
}

/// Chirp band and duration: the band is the 2..98 % span of the frequency
/// (scaled to the full span of a uniform sweep); the duration is the band
/// over the median slope (steps of 64 us in the dominant direction); the
/// chirps counted are the distances between the wraps (jumps of more than
/// half the band) that agree within 10 %; their mean is the duration.
fn chirp_timing(a: &mut Analysis, f: &[f32], rate: f64) {
    let sm = movavg(f, ((16e-6 * rate) as usize).max(1));
    let mut s = sm.clone();
    s.sort_by(|x, y| x.total_cmp(y));
    let bw = (s[s.len() * 98 / 100] - s[s.len() * 2 / 100]) / 0.96;
    a.chirp_bw_hz = bw;
    let k = ((64e-6 * rate) as usize).max(2);
    let steps: Vec<f32> = (0..sm.len().saturating_sub(k)).step_by(k / 2).map(|i| sm[i + k] - sm[i]).filter(|d| d.abs() < 0.3 * bw).collect();
    let up = steps.iter().filter(|&&d| d > 0.0).count() * 2 >= steps.len();
    let mut dir: Vec<f32> = steps.iter().filter(|&&d| (d > 0.0) == up).map(|d| d.abs()).collect();
    if dir.len() < 8 {
        return;
    }
    let m = dir.len() / 2;
    let slope = *dir.select_nth_unstable_by(m, |x, y| x.total_cmp(y)).1 as f64 * rate / k as f64;
    if slope <= 0.0 {
        return;
    }
    let dur = bw as f64 / slope;
    a.chirp_s = dur as f32;
    let kj = ((32e-6 * rate) as usize).max(1);
    let mut jumps: Vec<usize> = Vec::new();
    let mut i = 0;
    while i + kj < sm.len() {
        if (sm[i + kj] - sm[i]).abs() > 0.5 * bw {
            jumps.push(i + kj / 2);
            i += 4 * kj;
        } else {
            i += 1;
        }
    }
    // The chirp duration is the most common distance between wraps (within
    // 10 %) near the slope estimate; the count is how many distances agree.
    let per = dur * rate;
    let d: Vec<f64> = jumps.windows(2).map(|w| (w[1] - w[0]) as f64).filter(|&x| (x - per).abs() < 0.35 * per).collect();
    let mut best = (0usize, per);
    for &c in &d {
        let near: Vec<f64> = d.iter().copied().filter(|&x| (x - c).abs() < 0.1 * c).collect();
        if near.len() > best.0 {
            best = (near.len(), near.iter().sum::<f64>() / near.len() as f64);
        }
    }
    if best.0 >= 2 {
        a.chirp_s = (best.1 / rate) as f32;
    }
    a.chirps = best.0 as u32;
}

/// Alternating-bit preamble length at the start of a bit sequence.
fn preamble_len(bits: &[u8]) -> usize {
    if bits.len() < 2 {
        return 0;
    }
    let mut n = 1;
    while n < bits.len() && bits[n] != bits[n - 1] {
        n += 1;
    }
    if n >= 8 {
        n
    } else {
        0
    }
}

/// Symbol period from run lengths (samples). Candidates are the centres of
/// the run clusters (each refined by least squares); the score of a
/// candidate is the share of the total run duration made of runs within
/// 0.3 symbol of 1..=16 symbols. The longest candidate scoring >= 0.75 wins
/// (short noise runs fit any small period but carry little duration), else
/// the best scoring one.
fn symbol_period(rs: &[f32]) -> Option<f32> {
    let v: Vec<f32> = rs.iter().cloned().filter(|&x| x >= 1.5).collect();
    if v.len() < 6 {
        return None;
    }
    let total: f64 = v.iter().map(|&x| x as f64).sum();
    let refine = |mut t: f32| -> Option<(f32, f64)> {
        for _ in 0..4 {
            let (mut s, mut c) = (0.0f64, 0.0f64);
            for &x in &v {
                let k = (x / t).round();
                if (1.0..=16.0).contains(&k) && (x / t - k).abs() < 0.3 {
                    s += x as f64;
                    c += k as f64;
                }
            }
            if c == 0.0 {
                return None;
            }
            t = (s / c) as f32;
        }
        let fit: f64 = v
            .iter()
            .filter(|&&x| {
                let k = (x / t).round();
                (1.0..=16.0).contains(&k) && (x / t - k).abs() < 0.3
            })
            .map(|&x| x as f64)
            .sum();
        Some((t, fit / total))
    };
    let mut best: Option<(f32, f64)> = None;
    let mut longest_good: Option<f32> = None;
    for c in cluster(&v).iter().filter(|c| c.count >= 3) {
        let Some((t, score)) = refine(c.us) else { continue };
        if score >= 0.75 && longest_good.is_none_or(|l| t > l * 1.05) {
            longest_good = Some(t);
        }
        if best.is_none_or(|b| score > b.1) {
            best = Some((t, score));
        }
    }
    // A period of half the winner fitting nearly everything is the real one
    // (codes with mostly double-length runs, e.g. doubled Manchester).
    if let Some(l) = longest_good {
        let few = (0.05 * v.len() as f32).max(3.0) as u32;
        for c in cluster(&v).iter().filter(|c| c.count >= few && c.us > 0.4 * l && c.us < 0.6 * l) {
            if let Some((t, score)) = refine(c.us) {
                if score >= 0.9 {
                    return Some(t);
                }
            }
        }
    }
    longest_good.or(best.map(|b| b.0))
}

/// Run lengths (samples, interpolated at the zero crossings) of the sign of
/// `v`; crossings closer than 1.5 samples to the previous one are ignored.
fn sign_runs(v: &[f32]) -> Vec<f32> {
    let mut out = Vec::new();
    let mut last: Option<f32> = None;
    for i in 1..v.len() {
        if (v[i - 1] > 0.0) != (v[i] > 0.0) {
            let c = (i - 1) as f32 + v[i - 1] / (v[i - 1] - v[i]);
            if let Some(l) = last {
                if c - l < 1.5 {
                    continue;
                }
                out.push(c - l);
            }
            last = Some(c);
        }
    }
    out
}

/// Bits of a soft sequence (positive = 1) at period `t` samples:
/// integrate-and-dump between symbol boundaries kept on the zero
/// crossings of `smooth` by a first-order loop.
pub fn dpll_bits(raw: &[f32], smooth: &[f32], t: f32) -> Vec<u8> {
    dpll_symbols(raw, smooth, t).into_iter().map(|v| (v > 0.0) as u8).collect()
}

/// As [`dpll_bits`], the mean of `raw` over each symbol.
pub fn dpll_symbols(raw: &[f32], smooth: &[f32], t: f32) -> Vec<f32> {
    let n = raw.len().min(smooth.len());
    let mut bits = Vec::new();
    let mut cnt = 0u32;
    // Initial phase: circular mean of the crossings over the first 64 symbols.
    let (mut cs, mut sn) = (0.0f64, 0.0f64);
    let w = 2.0 * std::f64::consts::PI / t as f64;
    for i in 1..n.min((64.0 * t) as usize) {
        if (smooth[i - 1] > 0.0) != (smooth[i] > 0.0) {
            let c = (i - 1) as f64 + (smooth[i - 1] / (smooth[i - 1] - smooth[i])) as f64;
            cs += (w * c).cos();
            sn += (w * c).sin();
        }
    }
    let ph = sn.atan2(cs) / w;
    let b0 = (ph.rem_euclid(t as f64)) as f32;
    let mut next = b0 + t;
    let mut acc = 0.0f32;
    let mut i = b0.ceil() as usize;
    while i < n {
        if i > 0 && (smooth[i - 1] > 0.0) != (smooth[i] > 0.0) {
            let c = (i - 1) as f32 + smooth[i - 1] / (smooth[i - 1] - smooth[i]);
            let e = if next - c < 0.5 * t { c - next } else { c - (next - t) };
            if e.abs() < 0.45 * t {
                next += 0.2 * e;
            }
        }
        acc += raw[i];
        cnt += 1;
        if (i + 1) as f32 >= next {
            bits.push(acc / cnt.max(1) as f32);
            acc = 0.0;
            cnt = 0;
            next += t;
        }
        i += 1;
    }
    bits
}

fn fsk_bits(a: &mut Analysis, fq: &[f32], fs: &[f32], packets: &[(bool, usize)], mid: f32, us: f64) {
    // Packets, trimmed by 2 samples at each end.
    let mut segs: Vec<(usize, usize)> = Vec::new();
    let mut pos = 0;
    for &(s, len) in packets {
        if s && len >= 16 {
            segs.push((pos + 2, pos + len - 2));
        }
        pos += len;
    }
    let raw: Vec<f32> = fq.iter().map(|&x| x - mid).collect();
    let runs_of = |soft: &[f32]| {
        let mut all: Vec<f32> = Vec::new();
        for &(s, e) in &segs {
            let r = sign_runs(&soft[s..e]);
            if r.len() > 2 {
                all.extend_from_slice(&r[..r.len() - 1]);
            }
        }
        all
    };
    let mut soft: Vec<f32> = fs.iter().map(|&x| x - mid).collect();
    let mut all_runs = runs_of(&soft);
    let Some(mut t) = symbol_period(&all_runs) else {
        a.code = LineCode::Unknown;
        return;
    };
    // With several samples per symbol, smooth over a third of a symbol and estimate again.
    if t >= 6.0 {
        let s2: Vec<f32> = movavg(&raw, (t / 3.0).round() as usize);
        let r2 = runs_of(&s2);
        if let Some(t2) = symbol_period(&r2) {
            if t2 >= 0.8 * t {
                (soft, all_runs, t) = (s2, r2, t2);
            }
        }
    }
    a.symbol_us = (t as f64 * us) as f32;
    a.code = LineCode::Nrz;
    let short = all_runs.iter().filter(|&&x| {
        let k = (x / t).round();
        k == 1.0 || k == 2.0
    });
    let manchester_like = all_runs.len() >= 16 && short.count() as f32 >= 0.95 * all_runs.len() as f32;
    let mut any_m = false;
    // Tones from the symbols inside runs of three or more (away from the transitions).
    let (mut hi, mut nh, mut lo, mut nl) = (0.0f64, 0u32, 0.0f64, 0u32);
    for &(s, e) in &segs {
        let sym = dpll_symbols(&raw[s..e], &soft[s..e], t);
        for w in sym.windows(3) {
            if (w[0] > 0.0) == (w[1] > 0.0) && (w[1] > 0.0) == (w[2] > 0.0) {
                if w[1] > 0.0 {
                    hi += w[1] as f64;
                    nh += 1;
                } else {
                    lo += w[1] as f64;
                    nl += 1;
                }
            }
        }
    }
    if nh >= 4 && nl >= 4 {
        let (h, l) = (hi / nh as f64, lo / nl as f64);
        a.deviation_hz = (0.5 * (h - l)) as f32;
        a.offset_hz += 0.5 * (h + l);
    }
    for &(s, e) in &segs {
        let bits = dpll_bits(&raw[s..e], &soft[s..e], t);
        if bits.len() < 4 {
            continue;
        }
        let pre = preamble_len(&bits);
        let nrz = Bits::from_bits(&bits);
        let mut row = Row { bits: nrz.clone(), raw: None, preamble: pre };
        if manchester_like {
            if let Some(m) = manchester(&bits[pre.saturating_sub(pre % 2)..]) {
                if m.len() >= 16 {
                    any_m = true;
                    row = Row { bits: Bits::from_bits(&m), raw: Some(nrz), preamble: pre };
                }
            }
        }
        a.rows.push(row);
    }
    if any_m {
        a.code = LineCode::Manchester;
    }
}

/// Manchester decode of a half-bit stream (high-low = 1): the longest run
/// of valid pairs (either phase), so that a sync pattern breaking the code
/// does not hide the data after it. None if fewer than 8 bits.
pub fn manchester(h: &[u8]) -> Option<Vec<u8>> {
    let mut best = (0usize, 0usize); // (start, pairs)
    for ph in 0..2 {
        let mut start = ph;
        let mut i = ph;
        while i + 1 < h.len() {
            if h[i] == h[i + 1] {
                if (i - start) / 2 > best.1 {
                    best = (start, (i - start) / 2);
                }
                start = i + 2;
            }
            i += 2;
        }
        if (i - start) / 2 > best.1 {
            best = (start, (i - start) / 2);
        }
    }
    let out: Vec<u8> = (0..best.1).map(|k| h[best.0 + 2 * k]).collect();
    (out.len() >= 8).then_some(out)
}

/// Differential Manchester decode (no mid-bit transition = 1): requires a
/// transition at every bit boundary.
pub fn diff_manchester(h: &[u8]) -> Option<Vec<u8>> {
    let mut best: Vec<u8> = Vec::new();
    for ph in 0..2 {
        let mut out = Vec::new();
        let mut i = ph;
        while i + 1 < h.len() {
            if i >= 1 && h[i] == h[i - 1] && i > ph {
                break;
            }
            out.push((h[i] == h[i + 1]) as u8);
            i += 2;
        }
        if out.len() > best.len() {
            best = out;
        }
    }
    (best.len() >= 8).then_some(best)
}

fn ook_bits(a: &mut Analysis, r: &[(bool, usize)], us: f64, f0: usize, f1: usize) {
    // Timeline from the first to the last "on" sample.
    let mut pos = 0;
    let mut tl: Vec<i32> = Vec::new();
    for &(s, len) in r {
        let end = pos + len;
        if end > f0 && pos <= f1 {
            let d = (len as f64 * us).round() as i32;
            tl.push(if s { d } else { -d });
        }
        pos = end;
    }
    a.timeline = tl.clone();
    let pul: Vec<f32> = tl.iter().filter(|&&x| x > 0).map(|&x| x as f32).collect();
    let gap: Vec<f32> = tl.iter().filter(|&&x| x < 0).map(|&x| -x as f32).collect();
    a.pulses = cluster(&pul);
    let gc = cluster(&gap);
    // Separators: the gap clusters above a jump of >= 2.5x, the gaps below holding at least half.
    let mut sep_from = f32::INFINITY;
    if gc.len() >= 2 {
        let total: u32 = gc.iter().map(|c| c.count).sum();
        let mut below = 0u32;
        for w in 0..gc.len() - 1 {
            below += gc[w].count;
            if gc[w + 1].us >= 2.5 * gc[w].us && below * 2 >= total && gc[w].count as f32 >= 0.06 * total as f32 {
                sep_from = (gc[w].us * gc[w + 1].us).sqrt();
                break;
            }
        }
    }
    a.gaps = gc.iter().cloned().filter(|c| c.us < sep_from).collect();
    a.separators = gc.iter().cloned().filter(|c| c.us >= sep_from).collect();
    let mut rows: Vec<Vec<i32>> = vec![Vec::new()];
    for &d in &tl {
        if d < 0 && (-d as f32) >= sep_from {
            rows.push(Vec::new());
        } else {
            rows.last_mut().expect("row").push(d);
        }
    }
    rows.retain(|r| r.iter().filter(|&&x| x > 0).count() >= 2);
    let mut best = (0usize, LineCode::Unknown);
    for r in &rows {
        let (code, row, t) = ook_row(r);
        if row.bits.len() > best.0 {
            best = (row.bits.len(), code);
            if t > 0.0 {
                a.symbol_us = t;
            }
        }
        if code != LineCode::Unknown {
            a.rows.push(row);
        }
    }
    a.code = best.1;
}

/// Line code and bits of one OOK row (pulse/gap durations in us, + = pulse).
fn ook_row(r: &[i32]) -> (LineCode, Row, f32) {
    let pul: Vec<f32> = r.iter().filter(|&&x| x > 0).map(|&x| x as f32).collect();
    let gap: Vec<f32> = r.iter().filter(|&&x| x < 0).map(|&x| -x as f32).collect();
    let sp = significant(&cluster(&pul), pul.len() as u32);
    let sg = significant(&cluster(&gap), gap.len() as u32);
    let periods: Vec<f32> = r.windows(2).filter(|w| w[0] > 0 && w[1] < 0).map(|w| (w[0] - w[1]) as f32).collect();
    let pcs = significant(&cluster(&periods), periods.len() as u32);
    let none = (LineCode::Unknown, Row::default(), 0.0);
    // Pulse width: two pulse widths with either a constant period or a constant gap.
    if sp.len() == 2 && sp[1].us >= 1.4 * sp[0].us && (pcs.len() == 1 || sg.len() == 1) {
        let mid = (sp[0].us * sp[1].us).sqrt();
        let bits: Vec<u8> = pul.iter().map(|&x| (x < mid) as u8).collect();
        return (LineCode::Pwm, Row { bits: Bits::from_bits(&bits), raw: None, preamble: 0 }, 0.0);
    }
    if sp.len() == 1 && sg.len() == 2 && sg[1].us >= 1.4 * sg[0].us {
        let mid = (sg[0].us * sg[1].us).sqrt();
        let bits: Vec<u8> = gap.iter().map(|&x| (x > mid) as u8).collect();
        return (LineCode::Ppm, Row { bits: Bits::from_bits(&bits), raw: None, preamble: 0 }, 0.0);
    }
    // Pulses come out longer (or shorter) than the symbols by a constant set by
    // the slicing threshold: a first estimate from the shortest pulse and gap
    // (both one symbol in level codes), refined below before rounding.
    let mut widen = match (sp.first(), sg.first()) {
        (Some(p), Some(g)) if (p.us - g.us).abs() < 0.8 * p.us.min(g.us) => 0.5 * (p.us - g.us),
        _ => 0.0,
    };
    let all: Vec<f32> = pul.iter().map(|&x| x - widen).chain(gap.iter().map(|&x| x + widen)).collect();
    let Some(mut t) = symbol_period(&all) else {
        return none;
    };
    for _ in 0..2 {
        let res: Vec<f32> = pul.iter().map(|&x| x - widen - ((x - widen) / t).round().max(1.0) * t).collect();
        widen += mean(&res);
        let adj: Vec<f32> = pul.iter().map(|&x| x - widen).chain(gap.iter().map(|&x| x + widen)).collect();
        match symbol_period(&adj) {
            Some(t2) => t = t2,
            None => return none,
        }
    }
    // (A pulse loses `widen`, a gap gains it: both are d - widen in signed form.)
    let r: Vec<i32> = r.iter().map(|&d| d - widen.round() as i32).collect();
    let r = &r[..];
    let all: Vec<f32> = r.iter().map(|&d| d.unsigned_abs() as f32).collect();
    let mut hist = [0usize; 17];
    let mut bad = 0;
    for &x in &all {
        let k = (x / t).round();
        if (1.0..=16.0).contains(&k) && (x / t - k).abs() < 0.3 {
            hist[k as usize] += 1;
        } else {
            bad += 1;
        }
    }
    if bad as f32 > 0.1 * all.len() as f32 {
        return none;
    }
    let mut h: Vec<u8> = Vec::new();
    for &d in r {
        let k = ((d.unsigned_abs() as f32) / t).round().max(1.0) as usize;
        h.extend(std::iter::repeat_n((d > 0) as u8, k));
    }
    let raw = Bits::from_bits(&h);
    let n = all.len() as f32;
    let only12 = (hist[1] + hist[2]) as f32 >= 0.95 * n && hist[2] as f32 >= 0.05 * n;
    if only12 {
        if let Some(m) = manchester(&h) {
            return (LineCode::Manchester, Row { bits: Bits::from_bits(&m), raw: Some(raw), preamble: 0 }, t);
        }
    }
    let pre = preamble_len(&h);
    (LineCode::Nrz, Row { bits: raw, raw: None, preamble: pre }, t)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dpll_reads_ideal_levels() {
        let bits: Vec<u8> = (0..88u32).map(|i| ((0x002D_D4C0_FFEE_1234u64.rotate_left(i) >> 7) & 1) as u8 ^ (i % 3 == 0) as u8).collect();
        let t = 12.5f32;
        let n = (bits.len() as f32 * t) as usize;
        let v: Vec<f32> = (0..n).map(|i| if bits[(i as f32 / t) as usize] != 0 { 1.0 } else { -1.0 }).collect();
        let got = dpll_bits(&v, &movavg(&v, 3), t);
        assert!(got.len() >= bits.len() - 1, "{}", got.len());
        assert!((0..2).any(|o| got[..bits.len() - 1] == bits[o..o + bits.len() - 1]), "{:?}", got);
    }
}
