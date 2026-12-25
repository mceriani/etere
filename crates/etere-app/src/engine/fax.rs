//! HF weather fax on the tuned frequency: the digital worker's side and
//! what the window shows ([`etere_dsp::fax`] does the decoding).
//!
//! Where it runs ([`active`]): with Decoding on Automatic in USB on the
//! published weather-fax frequencies ([`DIALS_HZ`]), where SSTV, telegraphy
//! and teleprinter do not; the setting "Weather fax" forces it alone in any
//! mode but WFM. Input as SSTV's: the listening side of the channel in SSB,
//! the channel's own discriminator in FM.
//!
//! The pictures are shown in the SSTV panel. The last [`KEEP`] finished ones
//! are kept (1 byte per point), never written to disk by themselves; a
//! retune of more than [`KEEP_RETUNE_HZ`] or a mode change clears them.

use std::collections::VecDeque;
use std::io::Write as _;
use std::path::Path;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;
use std::time::Instant;

use etere_dsp::fax::{Event, FaxDecoder, FaxInfo, CENTRE_HZ, LINE_S, NAME, WIDTH};
use etere_dsp::{Complex32, Mode};

use super::digital::{DigitalEvent, DigitalSetting, DigitalShared, EVENTS_KEEP};
use super::sstv::{stamps, Thin, FM_KEEP_HZ, FM_RATE, HOLD_S, KEEP_RETUNE_HZ, PUBLISH_S, SSB_KEEP_HZ, SSB_RATE};

/// Finished pictures kept for the panel.
pub const KEEP: usize = 4;
/// Published frequencies (web listing checked 2026-12-21), Hz: Hamburg /
/// Pinneberg 3855, 7880, 13882.5 kHz; Northwood 2618.5, 4610, 8040, 11086.5
/// (one row of the listing says 11886.5); Athens 8106.9.
const PUBLISHED_HZ: [f64; 8] = [2618.5e3, 3855.0e3, 4610.0e3, 7880.0e3, 8040.0e3, 8106.9e3, 11086.5e3, 13882.5e3];
/// Automatic runs it this close to a dial, Hz.
const NEAR_HZ: f64 = 300.0;
/// The channel is handed to the decoder in batches of this much, s.
const BATCH_S: f64 = 0.1;
/// The picture in progress grows by this many lines at a time.
const GROW_LINES: usize = 256;
/// More lines than this are drawn aside, not while the window waits.
const DRAW_ASIDE: usize = 64;

/// The tuned frequency is that of a weather-fax station in USB (the dial is
/// [`CENTRE_HZ`] below the published frequency).
pub fn dial(tuned_hz: f64) -> bool {
    PUBLISHED_HZ.iter().any(|p| (tuned_hz - (p - CENTRE_HZ)).abs() <= NEAR_HZ)
}

/// The fax decoder runs on the channel (see the module documentation).
pub fn active(setting: DigitalSetting, mode: Mode, tuned_hz: f64) -> bool {
    match setting {
        DigitalSetting::Fax => mode != Mode::Wfm,
        DigitalSetting::Auto => mode == Mode::Usb && dial(tuned_hz),
        _ => false,
    }
}

/// A finished picture as kept.
#[derive(Clone, Debug)]
pub struct KeptFax {
    /// Increasing number (textures follow it).
    pub id: u64,
    pub info: FaxInfo,
    pub grey: Arc<Vec<u8>>,
    /// Local time of the start, "10:34:05", and for file names
    /// "2026-12-19_103405".
    pub started: String,
    pub stamp: String,
}

/// The picture in progress as the window sees it.
#[derive(Clone, Debug)]
pub struct LiveFax {
    pub info: FaxInfo,
    /// `info.lines` lines.
    pub grey: Vec<u8>,
    /// Changes when lines already given were drawn again.
    pub redrawn: u64,
    pub started: String,
    pub stamp: String,
}

/// Weather faxes of the tuned frequency (shared by the worker and the
/// window).
#[derive(Debug, Default)]
pub struct FaxLog {
    /// Bumped on every change.
    pub seq: u64,
    /// Bumped by "Clear" in the window.
    pub cleared: u64,
    pub live: Option<LiveFax>,
    /// Newest last.
    pub done: VecDeque<KeptFax>,
}

impl FaxLog {
    pub fn clear(&mut self) {
        self.live = None;
        self.done.clear();
        self.seq += 1;
    }

    /// Heap of the pictures held, bytes.
    fn heap_bytes(&self) -> usize {
        self.live.as_ref().map_or(0, |l| l.grey.capacity()) + self.done.iter().map(|d| d.grey.capacity()).sum::<usize>()
    }
}

/// Costs (test output).
#[derive(Debug, Default)]
pub struct FaxStats {
    /// Channel time given to the fax part, ms (0: it never ran).
    pub ran_ms: AtomicU64,
    /// Worker time, ns, and the most in half a second (one line).
    pub ns: AtomicU64,
    pub worst_ns: AtomicU64,
    /// Largest heap of the decoder with its front end, and of the pictures,
    /// bytes.
    pub mem_decoder: AtomicU64,
    pub mem_pictures: AtomicU64,
    /// Pictures finished (numbering).
    pub pictures: AtomicU64,
}

/// The header values (part of the digital report).
#[derive(Clone, Debug, Default, PartialEq)]
pub struct FaxView {
    /// The fax decoder runs on the channel now.
    pub running: bool,
    /// The panel is the fax's (a picture in progress, or pictures kept).
    pub holds: bool,
    pub receiving: bool,
    /// Pictures finished on this frequency.
    pub pictures: u64,
}

/// The cost line at the end of `--fax-test` and `--listen-test`.
pub fn cost_line(pictures: u64, cpu_s: f64, worst_s: f64, signal_s: f64, decoder: usize, kept: usize) -> String {
    let signal = signal_s.max(1e-9);
    format!(
        "fax: decoder {:.2} % of a core ({:.2} ms per line, worst {:.1} ms), memory {:.2} MB, pictures at most {:.2} MB; {} finished in {:.1} s of signal",
        100.0 * cpu_s / signal,
        1000.0 * cpu_s * LINE_S / signal,
        1000.0 * worst_s,
        decoder as f64 / 1048576.0,
        kept as f64 / 1048576.0,
        if pictures == 1 { "1 picture".to_string() } else { format!("{pictures} pictures") },
        signal_s
    )
}

/// `--listen-test`: the fax line of the summary, when the decoder ran.
pub fn summary(d: &DigitalShared) {
    let st = &d.fax_stats;
    let get = |a: &AtomicU64| a.load(Ordering::Relaxed);
    if get(&st.ran_ms) > 0 {
        println!("{}", cost_line(get(&st.pictures), get(&st.ns) as f64 / 1e9, get(&st.worst_ns) as f64 / 1e9, get(&st.ran_ms) as f64 / 1e3, get(&st.mem_decoder) as usize, get(&st.mem_pictures) as usize));
    }
}

/// Test runs: picture `n` as `<folder>/fax_<n>.pgm`; its line.
pub fn write_test_file(folder: &Path, n: u64, i: &FaxInfo, grey: &[u8]) -> String {
    let file = folder.join(format!("fax_{n}.pgm"));
    let r = std::fs::create_dir_all(folder).and_then(|_| {
        let mut f = std::io::BufWriter::new(std::fs::File::create(&file)?);
        write!(f, "P5\n{WIDTH} {}\n255\n", i.lines)?;
        f.write_all(grey)?;
        f.flush()
    });
    let yes = |b: bool| if b { "yes" } else { "no" };
    let line = format!(
        "fax picture {n}: start={} lines={} aligned={} complete={} tuning_error_hz={:+.1} clock_error_ppm={:+.1} signal={} file={}",
        i.start.word(),
        i.lines,
        yes(i.aligned),
        yes(i.complete),
        i.tuning_hz,
        i.clock_ppm,
        if i.weak { "weak" } else { "good" },
        file.display()
    );
    match r {
        Ok(()) => line,
        Err(e) => format!("{line} (not written: {e})"),
    }
}

/// PNG, 8-bit grey.
pub fn write_png(path: &Path, lines: usize, grey: &[u8]) -> Result<(), String> {
    let file = std::io::BufWriter::new(std::fs::File::create(path).map_err(|e| e.to_string())?);
    let mut enc = png::Encoder::new(file, WIDTH as u32, lines as u32);
    enc.set_color(png::ColorType::Grayscale);
    enc.set_depth(png::BitDepth::Eight);
    let mut wr = enc.write_header().map_err(|e| e.to_string())?;
    wr.write_image_data(grey).map_err(|e| e.to_string())?;
    wr.finish().map_err(|e| e.to_string())
}

/// The fax stops or starts again on another frequency: pictures and view go.
pub(super) fn clear_shared(shared: &DigitalShared) {
    shared.fax.lock().unwrap_or_else(|p| p.into_inner()).clear();
    let mut r = shared.lock();
    r.fax = FaxView::default();
    r.seq += 1;
}

/// The weather fax on one channel (worker side).
pub(super) struct FaxPart {
    chan_rate: f64,
    mode: Mode,
    /// The dial when the part started, Hz.
    tuned0: f64,
    thin: Thin,
    buf: Vec<Complex32>,
    /// FM: the sample before, and the discriminator's audio.
    prev: Complex32,
    audio: Vec<f32>,
    dec: FaxDecoder,
    ev: Vec<Event>,
    /// Channel time, s.
    t: f64,
    published_t: f64,
    /// Lines to be given to the window.
    dirty: Option<(usize, usize)>,
    ended_t: Option<f64>,
    cleared: u64,
    live_stamp: (String, String),
    /// Worker time of the line being received: its number, ns.
    line_ns: (u64, u64),
    view: FaxView,
}

impl FaxPart {
    pub fn new(chan_rate: f64, mode: Mode, tuned_hz: f64, shared: &DigitalShared) -> FaxPart {
        let ssb = is_ssb(mode);
        let thin = if ssb { Thin::new(chan_rate, SSB_RATE, SSB_KEEP_HZ) } else { Thin::new(chan_rate, FM_RATE, FM_KEEP_HZ) };
        let r = thin.rate_out();
        FaxPart {
            chan_rate,
            mode,
            tuned0: tuned_hz,
            thin,
            buf: Vec::with_capacity(2048),
            prev: Complex32::new(0.0, 0.0),
            audio: Vec::new(),
            dec: if ssb { FaxDecoder::new_iq(r, CENTRE_HZ) } else { FaxDecoder::new(r) },
            ev: Vec::new(),
            t: 0.0,
            published_t: f64::NEG_INFINITY,
            dirty: None,
            ended_t: None,
            cleared: shared.fax.lock().unwrap_or_else(|p| p.into_inner()).cleared,
            live_stamp: Default::default(),
            line_ns: (0, 0),
            view: FaxView { running: true, ..FaxView::default() },
        }
    }

    /// The part cannot go on for this channel: rate, mode, or a retune of
    /// more than [`KEEP_RETUNE_HZ`] (then the pictures go too: `clears`).
    pub fn stale(&self, chan_rate: f64, mode: Mode, tuned_hz: f64) -> (bool, bool) {
        let clears = mode != self.mode || (tuned_hz - self.tuned0).abs() > KEEP_RETUNE_HZ;
        (clears || chan_rate != self.chan_rate, clears)
    }

    /// One channel block; `other_shown`: another decoder shows something.
    pub fn block(&mut self, buf_in: &[Complex32], tuned_hz: f64, other_shown: bool, shared: &DigitalShared) {
        let t0 = Instant::now();
        let dur = buf_in.len() as f64 / self.chan_rate;
        self.t += dur;
        let mut changed = !self.view.running || self.t <= dur;
        // "Clear" in the window: the count starts again.
        let cleared = shared.fax.lock().unwrap_or_else(|p| p.into_inner()).cleared;
        if cleared != self.cleared {
            self.cleared = cleared;
            self.view.pictures = 0;
            self.ended_t = None;
            changed = true;
        }
        self.thin.process(buf_in, &mut self.buf);
        if self.buf.len() as f64 >= BATCH_S * self.thin.rate_out() {
            if is_ssb(self.mode) {
                // The tone stays where it was when the part started.
                let delta = self.tuned0 - tuned_hz;
                if self.mode == Mode::Lsb {
                    for c in self.buf.iter_mut() {
                        *c = c.conj();
                    }
                    self.dec.set_shift(CENTRE_HZ - delta);
                } else {
                    self.dec.set_shift(CENTRE_HZ + delta);
                }
                self.dec.process_iq(&self.buf, &mut self.ev);
            } else {
                self.audio.clear();
                for &z in &self.buf {
                    let d = z * self.prev.conj();
                    self.prev = z;
                    self.audio.push(d.im.atan2(d.re) / std::f32::consts::PI);
                }
                self.dec.process(&self.audio, &mut self.ev);
            }
            self.buf.clear();
            changed |= self.events(shared);
            let fe = self.buf.capacity() * 8 + self.audio.capacity() * 4 + self.thin.heap_bytes();
            shared.fax_stats.mem_decoder.fetch_max((self.dec.peak_heap_bytes() + fe) as u64, Ordering::Relaxed);
        }
        let receiving = self.dec.live().is_some();
        let recent = self.ended_t.is_some_and(|e| self.t - e <= HOLD_S);
        let holds = receiving || (self.view.pictures > 0 && (recent || !other_shown));
        if changed || holds != self.view.holds || receiving != self.view.receiving {
            self.view.holds = holds;
            self.view.receiving = receiving;
            let mut r = shared.lock();
            r.fax = self.view.clone();
            r.seq += 1;
        }
        let st = &shared.fax_stats;
        let ns = t0.elapsed().as_nanos() as u64;
        let line = (self.t / LINE_S) as u64;
        if line != self.line_ns.0 {
            self.line_ns = (line, 0);
        }
        self.line_ns.1 += ns;
        st.ns.fetch_add(ns, Ordering::Relaxed);
        st.worst_ns.fetch_max(self.line_ns.1, Ordering::Relaxed);
        st.ran_ms.store((self.t * 1000.0) as u64, Ordering::Relaxed);
    }

    /// The decoder's events: the picture in progress for the window (at most
    /// every [`PUBLISH_S`]), finished pictures kept.
    fn events(&mut self, shared: &DigitalShared) -> bool {
        let mut changed = false;
        let mut ev = std::mem::take(&mut self.ev);
        for e in ev.drain(..) {
            match e {
                Event::Started(_) => {
                    self.live_stamp = stamps();
                    self.dirty = None;
                    self.published_t = f64::NEG_INFINITY;
                    changed = true;
                }
                Event::Lines { first, last } => {
                    self.dirty = Some(self.dirty.map_or((first, last), |(a, b)| (a.min(first), b.max(last))));
                }
                Event::Dropped => {
                    self.dirty = None;
                    let mut log = shared.fax.lock().unwrap_or_else(|p| p.into_inner());
                    log.live = None;
                    log.seq += 1;
                }
                Event::Ended(p) => {
                    self.dirty = None;
                    self.ended_t = Some(self.t);
                    self.view.pictures += 1;
                    changed = true;
                    let n = shared.fax_stats.pictures.fetch_add(1, Ordering::Relaxed) + 1;
                    if let Some(folder) = shared.sstv_out.lock().unwrap_or_else(|p| p.into_inner()).as_ref() {
                        let line = write_test_file(folder, n, &p.info, &p.grey);
                        if let Some(l) = shared.test_log.lock().unwrap_or_else(|p| p.into_inner()).as_mut() {
                            l.push(line);
                        }
                    }
                    let (stamp, started) = std::mem::take(&mut self.live_stamp);
                    {
                        let mut log = shared.fax.lock().unwrap_or_else(|p| p.into_inner());
                        log.live = None;
                        if log.done.len() >= KEEP {
                            log.done.pop_front();
                        }
                        log.done.push_back(KeptFax { id: n, info: p.info, grey: Arc::new(p.grey), started, stamp });
                        log.seq += 1;
                        shared.fax_stats.mem_pictures.fetch_max(log.heap_bytes() as u64, Ordering::Relaxed);
                    }
                    self.event_line(shared);
                }
            }
        }
        self.ev = ev;
        if let (Some((a, b)), Some(info)) = (self.dirty, self.dec.live()) {
            if self.t - self.published_t >= PUBLISH_S {
                self.published_t = self.t;
                self.dirty = None;
                self.publish(a, b, info, shared);
            }
        }
        changed
    }

    /// Lines `a..b` of the picture in progress to the window's copy.
    fn publish(&self, a: usize, b: usize, info: FaxInfo, shared: &DigitalShared) {
        let mut lines = Vec::new();
        if b - a > DRAW_ASIDE {
            lines = vec![0u8; (b - a) * WIDTH];
            self.dec.draw(a, b, &mut lines);
        }
        let mut log = shared.fax.lock().unwrap_or_else(|p| p.into_inner());
        let live = log.live.get_or_insert_with(|| LiveFax { info: info.clone(), grey: Vec::new(), redrawn: 0, started: self.live_stamp.1.clone(), stamp: self.live_stamp.0.clone() });
        let had = live.grey.len() / WIDTH;
        // A new measure of the clock may move the last line past the end.
        live.grey.truncate(b * WIDTH);
        if b * WIDTH > live.grey.capacity() {
            live.grey.reserve_exact((b + GROW_LINES) * WIDTH - live.grey.len());
        }
        live.grey.resize(b * WIDTH, 0);
        let out = &mut live.grey[a * WIDTH..b * WIDTH];
        if lines.is_empty() {
            self.dec.draw(a, b, out);
        } else {
            out.copy_from_slice(&lines);
        }
        if a < had {
            live.redrawn += 1;
        }
        live.info = info;
        log.seq += 1;
        shared.fax_stats.mem_pictures.fetch_max(log.heap_bytes() as u64, Ordering::Relaxed);
    }

    /// "Weather fax 120: 2 pictures, the last at 10:34:15" (one line,
    /// updated in place).
    fn event_line(&self, shared: &DigitalShared) {
        let n = self.view.pictures;
        let clock = super::digital::clock();
        let key = format!("{NAME}:");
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

/// The tone is in the channel itself (also in AM, as for SSTV).
fn is_ssb(mode: Mode) -> bool {
    matches!(mode, Mode::Usb | Mode::Lsb | Mode::Am)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn where_it_runs() {
        for khz in [2616.6, 3853.1, 4608.1, 7878.1, 8038.1, 8105.0, 11084.6, 13880.6] {
            let hz = khz * 1e3;
            assert!(active(DigitalSetting::Auto, Mode::Usb, hz), "{khz}");
            assert!(!active(DigitalSetting::Auto, Mode::Lsb, hz));
            // Alone there.
            assert!(!super::super::sstv::active(DigitalSetting::Auto, Mode::Usb, hz));
            assert!(!super::super::hfdigi::active(DigitalSetting::Auto, Mode::Usb, hz).any());
        }
        assert!(active(DigitalSetting::Auto, Mode::Usb, 7.8784e6) && !active(DigitalSetting::Auto, Mode::Usb, 7.8785e6));
        assert!(!active(DigitalSetting::Auto, Mode::Usb, 7.880e6));
        assert!(active(DigitalSetting::Fax, Mode::Usb, 5.0e6) && active(DigitalSetting::Fax, Mode::Nfm, 145.0e6));
        assert!(!active(DigitalSetting::Fax, Mode::Wfm, 100.0e6) && !active(DigitalSetting::Sstv, Mode::Usb, 7.8781e6));
    }
}
