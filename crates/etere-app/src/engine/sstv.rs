//! SSTV pictures on the tuned frequency: the digital worker's side and what
//! the window shows ([`etere_dsp::sstv`] does the decoding).
//!
//! Where it runs ([`active`]): with Decoding on Automatic in USB (not on the
//! FT8 frequencies, where FT8 alone runs), LSB and NFM (not in the small
//! devices' and the radiosondes' bands); the setting "SSTV" forces it alone
//! in any mode. Input: in USB / LSB the listening side of the channel
//! decimated to at least 12 kS/s (the decoder mixes the SSTV band down itself),
//! in NFM the channel's own discriminator at about 16 kS/s (also with the
//! squelch closed). The audio the user hears is never touched.
//!
//! A retune of [`KEEP_RETUNE_HZ`] or less keeps the pictures and the
//! reception (the mixer follows the dial so the tones stay put); a larger
//! one, or a mode change, clears them. The last [`KEEP`] finished pictures
//! are kept, never written to disk by themselves.

use std::collections::VecDeque;
use std::io::Write as _;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, OnceLock};
use std::time::Instant;

use etere_dsp::sstv::{Event, Mode as SstvMode, PictureInfo, SstvDecoder, Start};
use etere_dsp::{Complex32, Mode};

use super::digital::{DigitalEvent, DigitalSetting, DigitalShared, EVENTS_KEEP};

/// Finished pictures kept for the panel.
pub const KEEP: usize = 8;
/// A retune up to this keeps pictures and reception, Hz.
pub const KEEP_RETUNE_HZ: f64 = 500.0;
/// SSTV keeps the panel this long after a picture ended while another
/// decoder writes, s.
pub const HOLD_S: f64 = 30.0;
/// The picture in progress is copied for the window at most this often, s.
pub const PUBLISH_S: f64 = 0.25;
/// The channel is handed to the decoder in batches of this much, s.
const BATCH_S: f64 = 0.1;
/// Decimation of the channel: SSB to at least `SSB_RATE` keeping
/// `SSB_KEEP_HZ` around the dial (the SSTV audio, the tuning error and a
/// kept retune; the decoder filters again), NFM to at least `FM_RATE`
/// keeping `FM_KEEP_HZ` (the FM signal before the discriminator).
pub(super) const SSB_RATE: f64 = 12_000.0;
pub(super) const SSB_KEEP_HZ: f64 = 3_100.0;
pub(super) const FM_RATE: f64 = 16_000.0;
pub(super) const FM_KEEP_HZ: f64 = 6_500.0;
const THIN_ATTEN_DB: f64 = 50.0;
/// Gate on the thinned channel in NFM, per half batch: mean |z|² /
/// (mean |z|)². An FM carrier gives about 1, noise alone 4/π = 1.27; with
/// both halves above this the batch is not decoded (no picture in
/// progress). A carrier at 0 dB S/N in the thinned band gives 1.22, at
/// +3 dB 1.16, at +10 dB 1.05 (measured on simulated noise). Two halves:
/// a carrier that comes up inside a batch opens the gate at once (the
/// header has only about 120 ms to spare).
///
/// USB / LSB have no gate: two steady signals in the thinned band beat,
/// and their envelope is as uneven as noise (two equal tones: 1.23). With
/// the gate on that band a carrier as strong as the picture, 2.5 kHz
/// below or 4.5 kHz above the dial, kept every picture out (measured at
/// review); without it the same files decode and eight real recordings
/// give no false start. The cost: 0.36 % of a core while waiting, against
/// 0.10 % gated.
const GATE_SPREAD: f64 = 1.22;

/// See [`GATE_SPREAD`]. The receiver's DC spike is a steady carrier too:
/// its component (at `dc_cycles` per sample) is taken off first.
fn envelope_spread(x: &[Complex32], dc_cycles: f64) -> f64 {
    if x.is_empty() {
        return f64::INFINITY;
    }
    let w = -2.0 * std::f64::consts::PI * dc_cycles;
    let turn = |n: usize| {
        let a = w * n as f64;
        Complex32::new(a.cos() as f32, a.sin() as f32)
    };
    // e^{-jwn} by steps, renormalised now and then.
    let step = turn(1);
    let mut r = Complex32::new(1.0, 0.0);
    let mut c = Complex32::new(0.0, 0.0);
    for (i, z) in x.iter().enumerate() {
        c += z * r;
        r *= step;
        if i % 256 == 255 {
            r /= r.norm();
        }
    }
    c /= x.len() as f32;
    let (mut m1, mut m2) = (0.0f64, 0.0f64);
    let mut r = Complex32::new(1.0, 0.0);
    for (i, z) in x.iter().enumerate() {
        let p = (z - c * r.conj()).norm_sqr() as f64;
        r *= step;
        if i % 256 == 255 {
            r /= r.norm();
        }
        m2 += p;
        m1 += p.sqrt();
    }
    if m1 <= 0.0 {
        return f64::INFINITY;
    }
    let n = x.len() as f64;
    (m2 / n) / ((m1 / n) * (m1 / n))
}

/// Decimating low-pass that keeps only `keep_hz` around 0 Hz clean: what
/// aliases onto the rest of the output band is filtered later, so the
/// transition runs from `keep_hz` to the output rate minus `keep_hz`
/// (about a third of the taps of a filter clean to the output's Nyquist).
pub(super) struct Thin {
    d: usize,
    rate_out: f64,
    taps: Vec<f32>,
    /// History written twice (see `etere_dsp::sstv::front`).
    re: Vec<f32>,
    im: Vec<f32>,
    pos: usize,
    phase: usize,
}

impl Thin {
    pub fn new(rate: f64, target: f64, keep_hz: f64) -> Thin {
        let d = ((rate / target).floor() as usize).max(1);
        let rate_out = rate / d as f64;
        let stop = (rate_out - keep_hz).max(keep_hz + 0.05 * rate_out).min(rate / 2.0);
        let n = etere_dsp::fir::kaiser_taps(THIN_ATTEN_DB, (stop - keep_hz) / rate) | 1;
        let taps = etere_dsp::fir::lowpass((keep_hz + stop) / 2.0 / rate, n, THIN_ATTEN_DB);
        Thin { d, rate_out, re: vec![0.0; 2 * n], im: vec![0.0; 2 * n], taps, pos: 0, phase: 0 }
    }

    pub fn rate_out(&self) -> f64 {
        self.rate_out
    }

    pub fn heap_bytes(&self) -> usize {
        (self.taps.capacity() + self.re.capacity() + self.im.capacity()) * 4
    }

    pub fn process(&mut self, x: &[Complex32], out: &mut Vec<Complex32>) {
        let n = self.taps.len();
        for &s in x {
            self.re[self.pos] = s.re;
            self.re[self.pos + n] = s.re;
            self.im[self.pos] = s.im;
            self.im[self.pos + n] = s.im;
            self.pos += 1;
            if self.pos == n {
                self.pos = 0;
            }
            self.phase += 1;
            if self.phase < self.d {
                continue;
            }
            self.phase = 0;
            let (re, im) = etere_dsp::sstv::front::dot2(&self.taps, &self.re[self.pos..self.pos + n], &self.im[self.pos..self.pos + n]);
            out.push(Complex32::new(re, im));
        }
    }
}

/// SSTV runs on the channel (see the module documentation).
pub fn active(setting: DigitalSetting, mode: Mode, tuned_hz: f64) -> bool {
    match setting {
        DigitalSetting::Sstv => mode != Mode::Wfm,
        DigitalSetting::Auto => match mode {
            Mode::Usb => !super::hfdigi::mode_dial(tuned_hz) && !super::fax::dial(tuned_hz) && !super::hfdl::dial(tuned_hz) && !super::dsc::dial(tuned_hz),
            Mode::Lsb => true,
            Mode::Nfm => !etere_dsp::ism::tuned::in_band(tuned_hz) && !super::sonde::in_band(tuned_hz),
            _ => false,
        },
        _ => false,
    }
}

/// A finished picture as kept.
#[derive(Clone, Debug)]
pub struct KeptPicture {
    /// Increasing number (textures follow it).
    pub id: u64,
    pub info: PictureInfo,
    pub rgb: Arc<Vec<u8>>,
    /// Local time of the start, "10:34:05", and for file names
    /// "2026-12-19_103405".
    pub started: String,
    pub stamp: String,
}

/// The picture in progress as the window sees it.
#[derive(Clone, Debug)]
pub struct LivePicture {
    pub mode: &'static SstvMode,
    pub start: Start,
    pub rgb: Vec<u8>,
    pub rows: usize,
    pub lines: usize,
    pub tuning_hz: f64,
    pub clock_ppm: f64,
    pub weak: bool,
    pub started: String,
    pub stamp: String,
}

/// Pictures of the tuned frequency (shared by the worker and the window).
#[derive(Debug, Default)]
pub struct SstvLog {
    /// Bumped on every change.
    pub seq: u64,
    /// Bumped by "Clear" in the window.
    pub cleared: u64,
    pub live: Option<LivePicture>,
    /// Newest last.
    pub done: VecDeque<KeptPicture>,
}

impl SstvLog {
    pub fn clear(&mut self) {
        self.live = None;
        self.done.clear();
        self.seq += 1;
    }

    /// Heap of the pictures held, bytes.
    pub fn heap_bytes(&self) -> usize {
        self.live.as_ref().map_or(0, |l| l.rgb.capacity()) + self.done.iter().map(|d| d.rgb.capacity()).sum::<usize>()
    }
}

/// Costs (test output).
#[derive(Debug, Default)]
pub struct SstvStats {
    /// Worker time of SSTV (front end and decoder), ns.
    pub ns: AtomicU64,
    /// Of which in the decoder (the rest: thinning, discriminator), ns.
    pub ns_dec: AtomicU64,
    /// Channel and decoder input rates, S/s.
    pub rates: std::sync::Mutex<(f64, f64)>,
    /// Largest heap of the decoder with its front end, and of the pictures
    /// kept, bytes.
    pub mem_decoder: AtomicU64,
    pub mem_pictures: AtomicU64,
    /// Pictures finished (numbering of the test files).
    pub pictures: AtomicU64,
    /// Pictures started (some end without a line: test output), and the
    /// channel time spent receiving, ms.
    pub starts: AtomicU64,
    pub receiving_ms: AtomicU64,
    /// Channel time the gate kept from the decoder, ms.
    pub skipped_ms: AtomicU64,
}

/// The header values (part of the digital report).
#[derive(Clone, Debug, Default, PartialEq)]
pub struct SstvView {
    /// SSTV runs on the channel now.
    pub running: bool,
    /// The panel is SSTV's (a picture in progress, or pictures kept and
    /// no other decoder writing for [`HOLD_S`]).
    pub holds: bool,
    pub receiving: bool,
    /// Pictures finished on this frequency.
    pub pictures: u64,
}

/// Test runs (command line): `--sstv-out`, `--sstv-show`, `--sstv-save`.
static TEST_OUT: OnceLock<PathBuf> = OnceLock::new();
static TEST_SHOW: OnceLock<usize> = OnceLock::new();
static TEST_SAVE: AtomicBool = AtomicBool::new(false);

pub fn set_test_out(p: PathBuf) {
    let _ = TEST_OUT.set(p);
}
pub fn test_out() -> Option<PathBuf> {
    TEST_OUT.get().cloned()
}
pub fn set_test_show(n: usize) {
    let _ = TEST_SHOW.set(n);
}
pub fn test_show() -> Option<usize> {
    TEST_SHOW.get().copied()
}
pub fn set_test_save() {
    TEST_SAVE.store(true, Ordering::Relaxed);
}
/// `--sstv-save`, once.
pub fn take_test_save() -> bool {
    TEST_SAVE.swap(false, Ordering::Relaxed)
}

/// `--listen-test`: the SSTV line of the summary.
pub fn summary(d: &DigitalShared, secs: f64) {
    let st = &d.sstv_stats;
    let rates = *st.rates.lock().unwrap_or_else(|p| p.into_inner());
    let log = d.sstv.lock().unwrap_or_else(|p| p.into_inner());
    println!(
        "digital: sstv: pictures {} (started {}, receiving {:.1} s, gate closed {:.1} s), kept {}{}; SSTV {:.2} % of a core (decoder {:.2} %; channel {:.0} S/s, decoder input {:.0} S/s), memory decoder {:.2} MB, pictures kept at most {:.2} MB",
        st.pictures.load(Ordering::Relaxed),
        st.starts.load(Ordering::Relaxed),
        st.receiving_ms.load(Ordering::Relaxed) as f64 / 1000.0,
        st.skipped_ms.load(Ordering::Relaxed) as f64 / 1000.0,
        log.done.len(),
        if log.live.is_some() { ", one in progress" } else { "" },
        st.ns.load(Ordering::Relaxed) as f64 / 1e9 / secs.max(1e-9) * 100.0,
        st.ns_dec.load(Ordering::Relaxed) as f64 / 1e9 / secs.max(1e-9) * 100.0,
        rates.0,
        rates.1,
        st.mem_decoder.load(Ordering::Relaxed) as f64 / 1048576.0,
        st.mem_pictures.load(Ordering::Relaxed) as f64 / 1048576.0
    );
}

/// "+35 Hz", "−12 Hz" (typographic minus).
pub fn signed_hz(v: f64) -> String {
    let r = v.round();
    if r < 0.0 {
        format!("\u{2212}{} Hz", -r)
    } else {
        format!("+{r} Hz")
    }
}

/// The command-line line of a finished picture (`--sstv-test`,
/// `--listen-test --sstv-out`).
pub fn picture_line(n: u64, i: &PictureInfo, file: &str) -> String {
    format!(
        "sstv picture {n}: code={} vis={} start={} size={}x{} lines={}..{} of {} complete={} tuning_error_hz={:+.1} clock_error_ppm={:+.0} signal={} file={file}",
        i.mode.code,
        i.vis.map_or("-".to_string(), |v| v.to_string()),
        i.start.word(),
        i.mode.width,
        i.mode.height,
        i.first_line,
        i.last_line,
        i.mode.height,
        if i.complete { "yes" } else { "no" },
        i.tuning_hz,
        i.clock_ppm,
        if i.weak { "weak" } else { "good" }
    )
}

/// Binary PPM (P6).
pub fn write_ppm(path: &Path, w: usize, h: usize, rgb: &[u8]) -> std::io::Result<()> {
    let mut f = std::io::BufWriter::new(std::fs::File::create(path)?);
    write!(f, "P6\n{w} {h}\n255\n")?;
    f.write_all(rgb)?;
    f.flush()
}

/// PNG, 8-bit RGB.
pub fn write_png(path: &Path, w: usize, h: usize, rgb: &[u8]) -> Result<(), String> {
    let file = std::io::BufWriter::new(std::fs::File::create(path).map_err(|e| e.to_string())?);
    let mut enc = png::Encoder::new(file, w as u32, h as u32);
    enc.set_color(png::ColorType::Rgb);
    enc.set_depth(png::BitDepth::Eight);
    let mut wr = enc.write_header().map_err(|e| e.to_string())?;
    wr.write_image_data(rgb).map_err(|e| e.to_string())?;
    wr.finish().map_err(|e| e.to_string())
}

/// Test runs: picture `n` as `<prefix>_<n>.ppm` and `.png`; the line.
pub fn write_test_files(prefix: &Path, n: u64, i: &PictureInfo, rgb: &[u8]) -> String {
    let base = prefix.as_os_str().to_string_lossy().to_string();
    let ppm = PathBuf::from(format!("{base}_{n}.ppm"));
    let png = PathBuf::from(format!("{base}_{n}.png"));
    let mut line = picture_line(n, i, &ppm.display().to_string());
    if let Err(e) = write_ppm(&ppm, i.mode.width, i.mode.height, rgb) {
        line.push_str(&format!(" (PPM not written: {e})"));
    }
    if let Err(e) = write_png(&png, i.mode.width, i.mode.height, rgb) {
        line.push_str(&format!(" (PNG not written: {e})"));
    }
    line
}

/// "14,2300" (MHz, decimal comma) for the Italian log line.
fn mhz_it(hz: f64) -> String {
    format!("{:.4}", hz / 1e6).replace('.', ",")
}

/// "2026-12-19_103405" and "10:34:05" of the local time now.
pub(super) fn stamps() -> (String, String) {
    let (y, mo, d, h, mi, s) = crate::recorder::local_time();
    (format!("{y:04}-{mo:02}-{d:02}_{h:02}{mi:02}{s:02}"), format!("{h:02}:{mi:02}:{s:02}"))
}

/// SSTV stops or starts again on another frequency: pictures and view go.
pub(super) fn clear_shared(shared: &DigitalShared) {
    shared.sstv.lock().unwrap_or_else(|p| p.into_inner()).clear();
    let mut r = shared.lock();
    r.sstv = SstvView::default();
    r.seq += 1;
}

/// How the channel becomes the decoder's input.
enum Input {
    /// USB / LSB: decimated channel (LSB conjugated), mixed by the decoder.
    Ssb { decim: Thin, lsb: bool, buf: Vec<Complex32> },
    /// NFM: decimated channel, discriminator, real audio.
    Fm { decim: Thin, buf: Vec<Complex32>, prev: Complex32, audio: Vec<f32> },
}

/// SSTV on one channel (worker side).
pub(super) struct SstvPart {
    chan_rate: f64,
    mode: Mode,
    /// The dial when the part started, Hz.
    tuned0: f64,
    input: Input,
    dec: SstvDecoder,
    ev: Vec<Event>,
    /// Channel time, s.
    t: f64,
    published_t: f64,
    dirty: Option<(usize, usize)>,
    /// Channel time of the last picture's end.
    ended_t: Option<f64>,
    cleared: u64,
    /// Pictures per mode (the right-hand tab's lines).
    per_mode: Vec<(&'static str, u64)>,
    live_stamp: (String, String),
    view: SstvView,
}

impl SstvPart {
    pub fn new(chan_rate: f64, mode: Mode, tuned_hz: f64, shared: &DigitalShared) -> SstvPart {
        let (input, dec) = match mode {
            Mode::Usb | Mode::Lsb | Mode::Am => {
                let decim = Thin::new(chan_rate, SSB_RATE, SSB_KEEP_HZ);
                let r = decim.rate_out;
                (Input::Ssb { decim, lsb: mode == Mode::Lsb, buf: Vec::with_capacity(2048) }, SstvDecoder::new_iq(r, etere_dsp::sstv::front::CENTRE_HZ))
            }
            _ => {
                let decim = Thin::new(chan_rate, FM_RATE, FM_KEEP_HZ);
                let r = decim.rate_out;
                (Input::Fm { decim, buf: Vec::with_capacity(4096), prev: Complex32::new(0.0, 0.0), audio: Vec::with_capacity(4096) }, SstvDecoder::new(r))
            }
        };
        let r = match &input {
            Input::Ssb { decim, .. } | Input::Fm { decim, .. } => decim.rate_out,
        };
        *shared.sstv_stats.rates.lock().unwrap_or_else(|p| p.into_inner()) = (chan_rate, r);
        let cleared = shared.sstv.lock().unwrap_or_else(|p| p.into_inner()).cleared;
        SstvPart {
            chan_rate,
            mode,
            tuned0: tuned_hz,
            input,
            dec,
            ev: Vec::with_capacity(64),
            t: 0.0,
            published_t: f64::NEG_INFINITY,
            dirty: None,
            ended_t: None,
            cleared,
            per_mode: Vec::new(),
            live_stamp: (String::new(), String::new()),
            view: SstvView { running: true, ..SstvView::default() },
        }
    }

    /// The part cannot go on for this channel: rate, mode, or a retune of
    /// more than [`KEEP_RETUNE_HZ`] (then the pictures go too: `clears`).
    pub fn stale(&self, chan_rate: f64, mode: Mode, tuned_hz: f64) -> (bool, bool) {
        let clears = mode != self.mode || (tuned_hz - self.tuned0).abs() > KEEP_RETUNE_HZ;
        (clears || chan_rate != self.chan_rate, clears)
    }

    pub fn receiving(&self) -> bool {
        self.dec.receiving()
    }

    /// One channel block; `other_shown`: FT8 / CW / RTTY shows something.
    pub fn block(&mut self, buf_in: &[Complex32], tuned_hz: f64, dc_hz: f64, other_shown: bool, shared: &DigitalShared) {
        let dur = buf_in.len() as f64 / self.chan_rate;
        self.t += dur;
        let mut changed = false;
        // "Clear" in the window: the counts start again.
        let cleared = shared.sstv.lock().unwrap_or_else(|p| p.into_inner()).cleared;
        if cleared != self.cleared {
            self.cleared = cleared;
            self.per_mode.clear();
            self.view.pictures = 0;
            self.ended_t = None;
            changed = true;
        }
        // The channel is thinned every block; the decoder gets batches.
        let t0 = Instant::now();
        let delta = self.tuned0 - tuned_hz;
        let batch = match &mut self.input {
            Input::Ssb { decim, buf, .. } | Input::Fm { decim, buf, .. } => {
                decim.process(buf_in, buf);
                buf.len() as f64 >= BATCH_S * decim.rate_out
            }
        };
        // Gate (NFM only, see `GATE_SPREAD`): no carrier and no picture in
        // progress: the decoder only moves its clock on.
        let skip = batch
            && !self.dec.receiving()
            && match &self.input {
                Input::Ssb { .. } => false,
                Input::Fm { buf, decim, .. } => {
                    let (a, b) = buf.split_at(buf.len() / 2);
                    let dc = dc_hz / decim.rate_out;
                    envelope_spread(a, dc) > GATE_SPREAD && envelope_spread(b, dc) > GATE_SPREAD
                }
            };
        if skip {
            shared.sstv_stats.skipped_ms.fetch_add((BATCH_S * 1000.0) as u64, Ordering::Relaxed);
            match &mut self.input {
                Input::Ssb { buf, .. } => {
                    self.dec.skip(buf.len());
                    buf.clear();
                }
                Input::Fm { buf, prev, .. } => {
                    self.dec.skip(buf.len());
                    if let Some(&z) = buf.last() {
                        *prev = z;
                    }
                    buf.clear();
                }
            }
        } else if batch {
            match &mut self.input {
                Input::Ssb { lsb, buf, .. } => {
                    // The tones stay where they were when the part started.
                    if *lsb {
                        for c in buf.iter_mut() {
                            *c = c.conj();
                        }
                        self.dec.set_shift(etere_dsp::sstv::front::CENTRE_HZ - delta);
                    } else {
                        self.dec.set_shift(etere_dsp::sstv::front::CENTRE_HZ + delta);
                    }
                    let td = Instant::now();
                    self.dec.process_iq(buf, &mut self.ev);
                    shared.sstv_stats.ns_dec.fetch_add(td.elapsed().as_nanos() as u64, Ordering::Relaxed);
                    buf.clear();
                }
                Input::Fm { buf, prev, audio, .. } => {
                    audio.clear();
                    for &z in buf.iter() {
                        let d = z * prev.conj();
                        *prev = z;
                        audio.push(d.im.atan2(d.re) / std::f32::consts::PI);
                    }
                    buf.clear();
                    let td = Instant::now();
                    self.dec.process(audio, &mut self.ev);
                    shared.sstv_stats.ns_dec.fetch_add(td.elapsed().as_nanos() as u64, Ordering::Relaxed);
                }
            }
        }
        let st = &shared.sstv_stats;
        st.ns.fetch_add(t0.elapsed().as_nanos() as u64, Ordering::Relaxed);
        if batch {
            let fe = match &self.input {
                Input::Ssb { buf, decim, .. } => buf.capacity() * 8 + decim.heap_bytes(),
                Input::Fm { buf, audio, decim, .. } => buf.capacity() * 8 + audio.capacity() * 4 + decim.heap_bytes(),
            };
            st.mem_decoder.fetch_max((self.dec.peak_heap_bytes() + fe) as u64, Ordering::Relaxed);
            changed |= self.events(shared);
        }
        // Who holds the panel.
        let recent = self.ended_t.is_some_and(|e| self.t - e <= HOLD_S);
        let holds = self.dec.receiving() || (self.view.pictures > 0 && (recent || !other_shown));
        let receiving = self.dec.receiving();
        if receiving {
            shared.sstv_stats.receiving_ms.fetch_add((dur * 1000.0).round() as u64, Ordering::Relaxed);
        }
        if holds != self.view.holds || receiving != self.view.receiving {
            self.view.holds = holds;
            self.view.receiving = receiving;
            changed = true;
        }
        if changed {
            let mut r = shared.lock();
            r.sstv = self.view.clone();
            r.seq += 1;
        }
    }

    /// The decoder's events: the picture in progress copied for the window
    /// (at most every [`PUBLISH_S`]), finished pictures kept.
    fn events(&mut self, shared: &DigitalShared) -> bool {
        let mut changed = false;
        let mut ev = std::mem::take(&mut self.ev);
        for e in ev.drain(..) {
            match e {
                Event::Started { .. } => {
                    shared.sstv_stats.starts.fetch_add(1, Ordering::Relaxed);
                    self.live_stamp = stamps();
                    self.dirty = None;
                    self.published_t = f64::NEG_INFINITY;
                    changed = true;
                }
                Event::Lines { first, last } => {
                    self.dirty = Some(match self.dirty {
                        Some((a, b)) => (a.min(first), b.max(last)),
                        None => (first, last),
                    });
                }
                Event::Ended(p) => {
                    // The last rows of the picture in progress go with it.
                    self.dirty = None;
                    self.ended_t = Some(self.t);
                    self.view.pictures += 1;
                    changed = true;
                    let n = shared.sstv_stats.pictures.fetch_add(1, Ordering::Relaxed) + 1;
                    let i = &p.info;
                    crate::applog!("SSTV: immagine {} ricevuta a {} MHz (righe {}-{} di {})", i.mode.name, mhz_it(self.tuned0), i.first_line, i.last_line, i.mode.height);
                    if let Some(prefix) = shared.sstv_out.lock().unwrap_or_else(|p| p.into_inner()).as_ref() {
                        let line = write_test_files(prefix, n, i, &p.rgb);
                        if let Some(l) = shared.test_log.lock().unwrap_or_else(|p| p.into_inner()).as_mut() {
                            l.push(line);
                        }
                    }
                    let (stamp, started) = if self.live_stamp.0.is_empty() { stamps() } else { std::mem::take(&mut self.live_stamp) };
                    let kept = KeptPicture { id: n, info: p.info.clone(), rgb: Arc::new(p.rgb), started, stamp };
                    {
                        let mut log = shared.sstv.lock().unwrap_or_else(|p| p.into_inner());
                        log.live = None;
                        if log.done.len() >= KEEP {
                            log.done.pop_front();
                        }
                        log.done.push_back(kept.clone());
                        log.seq += 1;
                        shared.sstv_stats.mem_pictures.fetch_max(log.heap_bytes() as u64, Ordering::Relaxed);
                    }
                    self.event_line(&kept, shared);
                }
            }
        }
        self.ev = ev;
        // The picture in progress for the window.
        if let (Some((a, b)), Some(l)) = (self.dirty, self.dec.live()) {
            if self.t - self.published_t >= PUBLISH_S {
                self.published_t = self.t;
                self.dirty = None;
                let w3 = l.mode.width * 3;
                let mut log = shared.sstv.lock().unwrap_or_else(|p| p.into_inner());
                let fresh = log.live.as_ref().is_none_or(|x| !std::ptr::eq(x.mode, l.mode) || x.start != l.start);
                if fresh {
                    log.live = Some(LivePicture {
                        mode: l.mode,
                        start: l.start,
                        rgb: l.rgb.to_vec(),
                        rows: 0,
                        lines: 0,
                        tuning_hz: 0.0,
                        clock_ppm: 0.0,
                        weak: false,
                        started: self.live_stamp.1.clone(),
                        stamp: self.live_stamp.0.clone(),
                    });
                }
                if let Some(x) = log.live.as_mut() {
                    let (a, b) = (a.min(l.mode.height - 1), b.min(l.mode.height - 1));
                    if !fresh {
                        x.rgb[a * w3..(b + 1) * w3].copy_from_slice(&l.rgb[a * w3..(b + 1) * w3]);
                    }
                    (x.rows, x.lines, x.tuning_hz, x.clock_ppm, x.weak) = (l.rows, l.lines, l.tuning_hz, l.clock_ppm, l.weak);
                }
                log.seq += 1;
            }
        }
        changed
    }

    /// "SSTV, Martin M1: 2 pictures, the last at 10:34:15" (one line per
    /// mode, updated in place).
    fn event_line(&mut self, p: &KeptPicture, shared: &DigitalShared) {
        let name = p.info.mode.name;
        let n = match self.per_mode.iter_mut().find(|m| m.0 == name) {
            Some(m) => {
                m.1 += 1;
                m.1
            }
            None => {
                self.per_mode.push((name, 1));
                1
            }
        };
        let clock = super::digital::clock();
        let key = format!("SSTV, {name}:");
        let text = format!("{key} {n} {}, the last at {clock}", if n == 1 { "picture" } else { "pictures" });
        let mut rep = shared.lock();
        match rep.events.iter_mut().rev().find(|e| e.text.starts_with(&key)).filter(|_| n > 1) {
            Some(e) => {
                e.text = text;
                e.clock = clock;
            }
            None => {
                if rep.events.len() >= EVENTS_KEEP {
                    rep.events.pop_front();
                }
                rep.events.push_back(DigitalEvent { clock, t: self.t, text });
                rep.events_total += 1;
            }
        }
        rep.seq += 1;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn where_it_runs() {
        assert!(active(DigitalSetting::Auto, Mode::Usb, 14.230e6));
        assert!(!active(DigitalSetting::Auto, Mode::Usb, 14.074e6));
        assert!(active(DigitalSetting::Auto, Mode::Lsb, 7.171e6));
        assert!(active(DigitalSetting::Auto, Mode::Nfm, 145.800e6));
        assert!(!active(DigitalSetting::Auto, Mode::Nfm, 433.92e6));
        assert!(!active(DigitalSetting::Auto, Mode::Am, 7.0e6));
        assert!(active(DigitalSetting::Sstv, Mode::Usb, 14.074e6));
        assert!(!active(DigitalSetting::Ft8, Mode::Usb, 14.230e6));
        assert_eq!(signed_hz(35.2), "+35 Hz");
        assert_eq!(signed_hz(-12.0), "\u{2212}12 Hz");
        assert_eq!(mhz_it(14.23e6), "14,2300");
    }

    #[test]
    fn gate_tells_a_tone_from_noise() {
        // Noise: a deterministic Gaussian-like sequence (sum of uniforms).
        let mut s = 12345u64;
        let mut u = || {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            (s >> 11) as f32 / (1u64 << 53) as f32 - 0.5
        };
        let mut g = || (0..12).map(|_| u()).sum::<f32>();
        let noise: Vec<Complex32> = (0..1600).map(|_| Complex32::new(g(), g())).collect();
        let tone: Vec<Complex32> = (0..1600).map(|i| Complex32::from_polar(1.0, i as f32 * 0.7)).collect();
        // The tone 3 dB over the noise (noise power 2: 1 per component).
        let weak: Vec<Complex32> = tone.iter().zip(&noise).map(|(t, n)| t * 2.0 + n).collect();
        assert!(envelope_spread(&noise, 0.0) > GATE_SPREAD, "{}", envelope_spread(&noise, 0.0));
        assert!(envelope_spread(&tone, 0.0) < 1.01);
        assert!(envelope_spread(&weak, 0.0) < GATE_SPREAD, "{}", envelope_spread(&weak, 0.0));
        // Noise on a DC spike: still noise.
        let dc: Vec<Complex32> = noise.iter().map(|n| n + Complex32::new(5.0, -3.0)).collect();
        assert!(envelope_spread(&dc, 0.0) > GATE_SPREAD, "{}", envelope_spread(&dc, 0.0));
        // ... also away from the tuned frequency (0.27 cycles per sample).
        let off: Vec<Complex32> = noise.iter().enumerate().map(|(i, n)| n + Complex32::from_polar(5.0, 2.0 * std::f32::consts::PI * 0.27 * i as f32)).collect();
        assert!(envelope_spread(&off, 0.27) > GATE_SPREAD, "{}", envelope_spread(&off, 0.27));
        // The tone is not taken for the spike when the spike is elsewhere.
        assert!(envelope_spread(&tone, 0.27) < 1.01);
    }
}
