//! Playback of IQ recordings made with `--capture-iq` (raw interleaved i8 I/Q
//! in `<name>.iq`, metadata in `<name>.meta`), paced in real time like the
//! simulator.
//!
//! A set of recordings (one file, or every `.iq` with a `.meta` in a folder)
//! is indexed by (centre, sample rate): a retune or rate change selects the
//! recording with that rate whose centre is nearest. Files are read block by
//! block through a buffered reader (never loaded whole); at the end of a file
//! reading wraps to its start. A newly selected recording starts at the time
//! elapsed since the source was opened, modulo its duration, so successive
//! visits of the same tuning see different moments.
//!
//! Gains, amplifier and filter commands are accepted and ignored.

use std::fs::File;
use std::io::{BufReader, ErrorKind, Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};
use std::sync::OnceLock;
use std::time::{Duration, Instant};

use super::{block_bytes, SourceError, SCAN_BLOCK};

/// If replay falls behind real time by more than this, the clock restarts
/// (nothing is skipped: a recording has no queue that could overflow).
const MAX_LAG: Duration = Duration::from_millis(150);
/// A centre this close to the requested one is an exact match.
const EXACT_HZ: u64 = 1_000;
/// Read buffer.
const READ_BUF: usize = 1 << 20;

/// One recording: `<name>.iq` and its metadata.
#[derive(Clone, Debug)]
pub struct Recording {
    pub path: PathBuf,
    pub centre_hz: u64,
    pub rate: u32,
    /// Frequency listened to during the capture, if it was given.
    pub vfo_hz: Option<u64>,
    /// Usable length in bytes (whole I/Q pairs).
    pub bytes: u64,
    /// UTC time of the first sample (unix s), from the metadata: FT8 slots.
    pub start_unix: Option<f64>,
}

impl Recording {
    /// VFO for a mode that does not choose one: the recorded VFO, else the
    /// usual offset from the centre.
    pub fn default_vfo(&self) -> u64 {
        self.vfo_hz.unwrap_or(self.centre_hz + crate::tuning::LO_SHIFT_HZ as u64)
    }

    fn file_name(&self) -> String {
        self.path.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default()
    }
}

/// The recordings given with `--iq-file`.
#[derive(Debug)]
pub struct Catalog {
    /// File or folder name (for the UI).
    pub name: String,
    pub path: PathBuf,
    /// Sorted by file name.
    pub list: Vec<Recording>,
    /// Sample rates available, ascending.
    pub rates: Vec<u32>,
}

static CATALOG: OnceLock<Catalog> = OnceLock::new();
/// `--iq-start`: playback starts this far into the recording, s.
static START_OFFSET_S: OnceLock<f64> = OnceLock::new();

/// Sets the playback start offset (once per process).
pub fn set_start_offset(s: f64) {
    let _ = START_OFFSET_S.set(s.max(0.0));
}

/// Indexes the recordings at `path` (once per process).
pub fn configure(path: &Path) -> Result<&'static Catalog, String> {
    if let Some(c) = CATALOG.get() {
        return Ok(c);
    }
    let c = Catalog::scan(path)?;
    Ok(CATALOG.get_or_init(|| c))
}

/// The recordings, if `--iq-file` was given.
pub fn catalog() -> Option<&'static Catalog> {
    CATALOG.get()
}

/// Parses a `.meta` file: centre, rate, recorded VFO.
fn parse_meta(text: &str) -> Option<(u64, u32, Option<u64>)> {
    let (mut centre, mut rate, mut vfo) = (None, None, None);
    for line in text.lines() {
        let Some((k, v)) = line.split_once('=') else { continue };
        let v = v.trim();
        match k.trim() {
            "centre_hz" => centre = v.parse::<u64>().ok(),
            "rate" => rate = v.parse::<u32>().ok(),
            "vfo_hz" => vfo = v.parse::<f64>().ok().filter(|f| *f > 0.0).map(|f| f.round() as u64),
            _ => {}
        }
    }
    Some((centre?, rate.filter(|r| *r > 0)?, vfo))
}

/// UTC time of a recording's first sample (unix s): `start_unix_ms=` if
/// the capture wrote it, otherwise `unix_time=` (the end, truncated to the
/// second) minus the duration (`seconds=`, or the length).
fn start_unix(text: &str, bytes: u64, rate: u32) -> Option<f64> {
    let v = |key: &str| text.lines().find_map(|l| l.split_once('=').filter(|(k, _)| k.trim() == key).and_then(|(_, v)| v.trim().parse::<f64>().ok()));
    if let Some(ms) = v("start_unix_ms") {
        return Some(ms / 1000.0);
    }
    let end = v("unix_time")?;
    Some(end - v("seconds").unwrap_or(bytes as f64 / 2.0 / rate as f64))
}

pub fn load(iq: &Path) -> Result<Recording, String> {
    let meta_path = iq.with_extension("meta");
    let text = std::fs::read_to_string(&meta_path).map_err(|e| format!("{}: {e}", meta_path.display()))?;
    let (centre_hz, rate, vfo_hz) = parse_meta(&text).ok_or_else(|| format!("{}: incomplete metadata", meta_path.display()))?;
    let len = std::fs::metadata(iq).map_err(|e| format!("{}: {e}", iq.display()))?.len();
    let bytes = len & !1;
    if bytes < 2 {
        return Err(format!("{}: empty file", iq.display()));
    }
    Ok(Recording { path: iq.to_path_buf(), centre_hz, rate, vfo_hz, bytes, start_unix: start_unix(&text, bytes, rate) })
}

impl Catalog {
    pub fn scan(path: &Path) -> Result<Catalog, String> {
        let name = path.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_else(|| path.display().to_string());
        let mut list = Vec::new();
        if path.is_dir() {
            let rd = std::fs::read_dir(path).map_err(|e| format!("{}: {e}", path.display()))?;
            let mut files: Vec<PathBuf> = rd
                .filter_map(|e| e.ok().map(|e| e.path()))
                .filter(|p| p.extension().is_some_and(|x| x.eq_ignore_ascii_case("iq")) && p.with_extension("meta").is_file())
                .collect();
            files.sort();
            for f in files {
                // A folder may hold a capture still being written or a broken
                // one: skip it, keep the others.
                if let Ok(r) = load(&f) {
                    list.push(r);
                }
            }
            if list.is_empty() {
                return Err(format!("no recording (.iq with .meta) in {}", path.display()));
            }
        } else {
            list.push(load(path)?);
        }
        let mut rates: Vec<u32> = list.iter().map(|r| r.rate).collect();
        rates.sort_unstable();
        rates.dedup();
        Ok(Catalog { name, path: path.to_path_buf(), list, rates })
    }

    /// The recording a mode uses when it does not choose one: the nearest
    /// to `near` (any rate) if given, else the first.
    pub fn pick(&self, near: Option<f64>) -> &Recording {
        match near {
            Some(hz) => self.list.iter().min_by(|a, b| (a.centre_hz as f64 - hz).abs().total_cmp(&(b.centre_hz as f64 - hz).abs())).unwrap_or(&self.list[0]),
            None => &self.list[0],
        }
    }

    /// Index of the recording at `rate` whose centre is nearest to `hz`.
    pub fn at_rate(&self, rate: u32, hz: u64) -> Option<usize> {
        self.list.iter().enumerate().filter(|(_, r)| r.rate == rate).min_by_key(|(_, r)| r.centre_hz.abs_diff(hz)).map(|(i, _)| i)
    }

    pub fn has_rate(&self, rate: u32) -> bool {
        self.rates.contains(&rate)
    }

    /// Recorded centres at `rate`.
    pub fn centres_at(&self, rate: u32) -> Vec<f64> {
        self.list.iter().filter(|r| r.rate == rate).map(|r| r.centre_hz as f64).collect()
    }

    fn no_rate(&self, rate: u32) -> String {
        let ms = format!("{}", rate as f64 / 1e6);
        format!("no recording at {ms} MS/s in {}", self.path.display())
    }
}

pub struct FileSource {
    cat: &'static Catalog,
    want_rate: u32,
    want_centre: u64,
    /// The wanted tuning changed: select again before the next block.
    dirty: bool,
    cur: Option<usize>,
    reader: Option<BufReader<File>>,
    /// Byte position in the current file.
    pos: u64,
    buf: Vec<u8>,
    block: usize,
    small_blocks: bool,
    /// Time base of the start positions.
    opened: Instant,
    /// Real-time pacing.
    start: Instant,
    sent: u64,
    /// Accepted and remembered, never applied.
    gains: (u8, u8, bool),
    filter: u32,
    forced_stall: Option<Instant>,
    /// Byte position in the file of the block last returned.
    last_start: u64,
}

impl FileSource {
    pub fn open(p: &super::SourceParams) -> Result<(FileSource, String), String> {
        let cat = catalog().ok_or("no recording given (--iq-file)")?;
        if !cat.has_rate(p.rate) {
            return Err(cat.no_rate(p.rate));
        }
        let now = Instant::now();
        let mut s = FileSource {
            cat,
            want_rate: p.rate,
            want_centre: p.center_hz,
            dirty: true,
            cur: None,
            reader: None,
            pos: 0,
            buf: Vec::with_capacity(262_144),
            block: block_bytes(p.rate),
            small_blocks: false,
            opened: now,
            start: now,
            sent: 0,
            gains: (p.lna_db, p.vga_db, p.amp),
            filter: p.bb_filter_hz,
            forced_stall: None,
            last_start: 0,
        };
        s.select()?;
        Ok((s, format!("Recording: {}", cat.name)))
    }

    /// Serves the recording for the wanted (rate, centre).
    fn select(&mut self) -> Result<(), String> {
        self.dirty = false;
        let idx = self.cat.at_rate(self.want_rate, self.want_centre).ok_or_else(|| self.cat.no_rate(self.want_rate))?;
        if self.cur == Some(idx) && self.reader.is_some() {
            return Ok(());
        }
        let r = &self.cat.list[idx];
        let file = File::open(&r.path).map_err(|e| format!("{}: {e}", r.path.display()))?;
        let mut reader = BufReader::with_capacity(READ_BUF, file);
        let pairs = r.bytes / 2;
        let wall = if super::deterministic() { 0.0 } else { self.opened.elapsed().as_secs_f64() };
        let t = wall + START_OFFSET_S.get().copied().unwrap_or(0.0);
        let at = ((t * r.rate as f64) as u64 % pairs) * 2;
        reader.seek(SeekFrom::Start(at)).map_err(|e| format!("{}: {e}", r.path.display()))?;
        if r.centre_hz.abs_diff(self.want_centre) > EXACT_HZ {
            crate::applog!(
                "registrazione: chiesto il centro {:.6} MHz, nessuna registrazione lì: servo {:.6} MHz ({})",
                self.want_centre as f64 / 1e6,
                r.centre_hz as f64 / 1e6,
                r.file_name()
            );
        }
        self.reader = Some(reader);
        self.cur = Some(idx);
        self.pos = at;
        Ok(())
    }

    pub fn set_sample_rate(&mut self, rate: u32) -> Result<(), String> {
        if !self.cat.has_rate(rate) {
            return Err(self.cat.no_rate(rate));
        }
        self.want_rate = rate;
        self.block = if self.small_blocks { SCAN_BLOCK } else { block_bytes(rate) };
        self.dirty = true;
        self.start = Instant::now();
        self.sent = 0;
        Ok(())
    }

    /// The next block comes from the recording nearest to `hz`.
    pub fn set_frequency(&mut self, hz: u64) {
        if hz != self.want_centre {
            self.want_centre = hz;
            self.dirty = true;
        }
    }

    pub fn set_small_blocks(&mut self, on: bool) {
        self.small_blocks = on;
        self.block = if on { SCAN_BLOCK } else { block_bytes(self.want_rate) };
    }

    pub fn set_lna(&mut self, db: u8) {
        self.gains.0 = db;
    }

    pub fn set_vga(&mut self, db: u8) {
        self.gains.1 = db;
    }

    pub fn set_amp(&mut self, on: bool) {
        self.gains.2 = on;
    }

    pub fn set_baseband_filter(&mut self, hz: u32) {
        self.filter = hz;
    }

    pub fn block_bytes(&self) -> usize {
        self.block
    }

    /// Position in the recording of the block last returned, s from the
    /// start of the file.
    pub fn position_s(&self) -> f64 {
        let rate = self.cur.map_or(self.want_rate, |i| self.cat.list[i].rate);
        self.last_start as f64 / 2.0 / rate as f64
    }

    /// UTC time of the first sample of the block last returned (unix s), if
    /// the recording's metadata gives its start.
    pub fn position_unix(&self) -> Option<f64> {
        let r = &self.cat.list[self.cur?];
        Some(r.start_unix? + self.position_s())
    }

    /// Test hook: the next recv() after the given delay reports a stall (once).
    pub fn force_stall(&mut self, after: Duration) {
        self.forced_stall = Some(Instant::now() + after);
    }

    fn due(&self) -> Instant {
        self.start + Duration::from_secs_f64(self.sent as f64 / self.want_rate as f64)
    }

    /// Fills `buf` with `len` bytes from the current file, wrapping at its end.
    fn read_block(&mut self, len: usize) -> Result<(), String> {
        let Some(idx) = self.cur else { return Err("no recording selected".into()) };
        let r = &self.cat.list[idx];
        let reader = self.reader.as_mut().ok_or("recording not open")?;
        self.buf.resize(len, 0);
        let mut filled = 0;
        while filled < len {
            if self.pos >= r.bytes {
                reader.seek(SeekFrom::Start(0)).map_err(|e| format!("{}: {e}", r.path.display()))?;
                self.pos = 0;
            }
            let room = ((r.bytes - self.pos) as usize).min(len - filled);
            match reader.read(&mut self.buf[filled..filled + room]) {
                Ok(0) => self.pos = r.bytes,
                Ok(n) => {
                    filled += n;
                    self.pos += n as u64;
                }
                Err(e) if e.kind() == ErrorKind::Interrupted => {}
                Err(e) => return Err(format!("{}: {e}", r.path.display())),
            }
        }
        Ok(())
    }

    pub fn recv(&mut self, timeout: Duration) -> Result<&[i8], SourceError> {
        let now = Instant::now();
        if self.forced_stall.is_some_and(|t| now >= t) {
            self.forced_stall = None;
            return Err(SourceError::Stalled);
        }
        if self.dirty {
            self.select().map_err(SourceError::Lost)?;
        }
        let due = self.due();
        if due > now {
            let wait = due - now;
            if wait > timeout {
                std::thread::sleep(timeout);
                return Err(SourceError::Timeout);
            }
            std::thread::sleep(wait);
        } else if now - due > MAX_LAG {
            self.start = now;
            self.sent = 0;
        }
        let len = self.block;
        self.last_start = self.pos;
        self.read_block(len).map_err(SourceError::Lost)?;
        self.sent += (len / 2) as u64;
        // SAFETY: i8 and u8 have the same size, alignment and validity.
        Ok(unsafe { std::slice::from_raw_parts(self.buf.as_ptr() as *const i8, self.buf.len()) })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn meta_parsing() {
        let m = "centre_hz=442384177\nrate=2000000\nlna=32\nvga=22\namp=0\nvfo_hz=442634177\nseconds=100.000\n";
        assert_eq!(parse_meta(m), Some((442_384_177, 2_000_000, Some(442_634_177))));
        let m = "centre_hz=448750000\nrate=20000000\nvfo_hz=\n";
        assert_eq!(parse_meta(m), Some((448_750_000, 20_000_000, None)));
        assert_eq!(parse_meta("rate=2000000\n"), None);
        assert_eq!(start_unix("rate=2000000\nseconds=120.000\nunix_time=1797157902\n", 480_000_000, 2_000_000), Some(1_797_157_782.0));
        assert_eq!(start_unix("start_unix_ms=1797157782250\nunix_time=1797157902\n", 0, 2_000_000), Some(1_797_157_782.25));
        assert_eq!(start_unix("unix_time=1000\n", 400, 2), Some(900.0));
        assert_eq!(start_unix("rate=2\n", 400, 2), None);
    }

    #[test]
    fn plays_and_wraps() {
        let dir = std::env::temp_dir().join(format!("etere-file-test-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        // 2 MS/s, 0.1 s; a second file at another centre.
        let n = 400_000usize;
        let data: Vec<u8> = (0..n).map(|i| (i % 251) as u8).collect();
        std::fs::write(dir.join("a.iq"), &data).unwrap();
        std::fs::write(dir.join("a.meta"), "centre_hz=100000000\nrate=2000000\nvfo_hz=100250000\n").unwrap();
        std::fs::write(dir.join("b.iq"), &data[..n / 2]).unwrap();
        std::fs::write(dir.join("b.meta"), "centre_hz=120000000\nrate=2000000\n").unwrap();
        std::fs::write(dir.join("c.iq"), &data[..10]).unwrap(); // no .meta: ignored
        let cat = Box::leak(Box::new(Catalog::scan(&dir).unwrap()));
        assert_eq!(cat.list.len(), 2);
        assert_eq!(cat.rates, vec![2_000_000]);
        assert_eq!(cat.pick(Some(119e6)).centre_hz, 120_000_000);
        assert_eq!(cat.list[0].default_vfo(), 100_250_000);
        assert_eq!(cat.list[1].default_vfo(), 120_250_000);
        let now = Instant::now();
        let mut s = FileSource {
            cat,
            want_rate: 2_000_000,
            want_centre: 100_000_000,
            dirty: true,
            cur: None,
            reader: None,
            pos: 0,
            buf: Vec::new(),
            block: block_bytes(2_000_000),
            small_blocks: false,
            opened: now,
            start: now,
            sent: 0,
            gains: (16, 20, false),
            filter: 0,
            forced_stall: None,
            last_start: 0,
        };
        s.select().unwrap();
        let first = s.pos as usize;
        assert_eq!(first % 2, 0);
        let mut total = 0usize;
        for _ in 0..8 {
            let b = s.recv(Duration::from_secs(1)).unwrap();
            assert_eq!(b.len(), 65_536);
            total += b.len();
        }
        // 8 blocks of 64 KiB > 400 kB: the file wrapped.
        assert!(total > n);
        assert_eq!(s.pos as usize, (first + total) % n);
        assert!(s.set_sample_rate(8_000_000).is_err());
        s.set_frequency(119_000_000);
        s.recv(Duration::from_secs(1)).unwrap();
        assert_eq!(s.cur, Some(1));
        assert_eq!(s.pos % 2, 0);
        let _ = std::fs::remove_dir_all(&dir);
    }
}
