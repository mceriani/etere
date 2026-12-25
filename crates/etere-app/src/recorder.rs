//! Recording of the audio the user hears, and playback of recordings through
//! the program's audio output.
//!
//! * Recording: the DSP thread hands each block of demodulated audio (after
//!   squelch and noise reduction, before the volume) to [`tap`], which copies
//!   it into a bounded lock-free ring when the squelch is open; if the ring
//!   is full the block is dropped and counted (the DSP thread never waits).
//!   A writer thread drains the ring every 100 ms into a mono 16-bit WAV at
//!   the audio rate and rewrites the header lengths every second, so the file
//!   stays readable if the program is killed.
//! * Playback: a reader thread decodes the WAV into a second ring; while it
//!   plays, [`tap`] replaces the live audio block with the recording (the
//!   receiver keeps running, the volume still applies).
//! * With neither active, [`tap`] is two relaxed atomic loads.

use std::fs::File;
use std::io::{Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, MutexGuard};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

use etere_dsp::Mode;
use rtrb::{Consumer, Producer, RingBuffer};

use crate::audio::AUDIO_RATE;

/// Recording ring: 2 s of audio.
const REC_RING: usize = 2 * AUDIO_RATE as usize;
/// Playback ring: 1 s of audio.
const PLAY_RING: usize = AUDIO_RATE as usize;
const WRITER_PERIOD: Duration = Duration::from_millis(100);
/// The header lengths are rewritten at least this often.
const HEADER_EVERY: Duration = Duration::from_secs(1);
const HEADER_LEN: u64 = 44;

static REC_ON: AtomicBool = AtomicBool::new(false);
static PLAYING: AtomicBool = AtomicBool::new(false);
static REC: Mutex<Option<RecTap>> = Mutex::new(None);
static PLAY: Mutex<Option<Consumer<f32>>> = Mutex::new(None);

struct RecTap {
    prod: Producer<f32>,
    dropped: Arc<AtomicU64>,
}

fn lock<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    m.lock().unwrap_or_else(|p| p.into_inner())
}

/// Called by the DSP thread for every block of audio about to be played
/// (`squelch_open`: the squelch lets it through). Records it, and/or
/// replaces it with the recording being played.
pub fn tap(buf: &mut [f32], squelch_open: bool) {
    #[cfg(test)]
    if lock(&TEST_TAP_OWNER).is_some_and(|id| id != std::thread::current().id()) {
        return;
    }
    if REC_ON.load(Ordering::Relaxed) && squelch_open && !buf.is_empty() {
        if let Some(t) = lock(&REC).as_mut() {
            if t.prod.push_entire_slice(buf).is_err() {
                t.dropped.fetch_add(1, Ordering::Relaxed);
            }
        }
    }
    if PLAYING.load(Ordering::Relaxed) {
        let mut g = lock(&PLAY);
        let ended = match g.as_mut() {
            Some(c) => {
                let (_, rest) = c.pop_partial_slice(buf);
                rest.fill(0.0);
                c.is_abandoned() && c.is_empty()
            }
            None => true,
        };
        if ended {
            *g = None;
            PLAYING.store(false, Ordering::Relaxed);
        }
    }
}

// ---------------------------------------------------------------- recording

/// A recording in progress. Dropping it without [`Recording::stop`] also
/// stops it (the writer finishes the file on its own).
pub struct Recording {
    path: PathBuf,
    started: Instant,
    dropped: Arc<AtomicU64>,
    writer: Option<JoinHandle<std::io::Result<u64>>>,
}

/// Outcome of a finished recording.
#[derive(Clone, Debug)]
pub struct Finished {
    pub path: PathBuf,
    /// Audio samples written.
    pub samples: u64,
    /// Blocks dropped because the writer fell behind.
    pub dropped: u64,
    /// False when nothing was written (squelch always closed): the empty
    /// file is then removed.
    pub kept: bool,
    pub error: Option<String>,
}

impl Finished {
    pub fn seconds(&self) -> f64 {
        self.samples as f64 / AUDIO_RATE as f64
    }
}

/// Local date and time as (year, month, day, hour, minute, second).
#[cfg(windows)]
pub(crate) fn local_time() -> (u16, u16, u16, u16, u16, u16) {
    use windows_sys::Win32::Foundation::SYSTEMTIME;
    use windows_sys::Win32::System::SystemInformation::GetLocalTime;
    let mut t = SYSTEMTIME { wYear: 0, wMonth: 0, wDayOfWeek: 0, wDay: 0, wHour: 0, wMinute: 0, wSecond: 0, wMilliseconds: 0 };
    // SAFETY: GetLocalTime only writes the SYSTEMTIME it is given.
    unsafe { GetLocalTime(&mut t) };
    (t.wYear, t.wMonth, t.wDay, t.wHour, t.wMinute, t.wSecond)
}

/// Seconds from UTC to the local time of this computer at a given moment
/// (unix s): summer time as it was then. `None` where the zone is not known.
#[cfg(windows)]
pub(crate) fn local_offset_at(unix: f64) -> Option<i64> {
    use windows_sys::Win32::Foundation::{FILETIME, SYSTEMTIME};
    use windows_sys::Win32::System::Time::{FileTimeToSystemTime, SystemTimeToFileTime, SystemTimeToTzSpecificLocalTimeEx};
    // 100 ns from 1601, whole minutes.
    let t = ((unix / 60.0).floor() as i64 * 60 + 11_644_473_600).checked_mul(10_000_000).filter(|t| *t > 0)?;
    let utc = FILETIME { dwLowDateTime: t as u32, dwHighDateTime: (t >> 32) as u32 };
    let z = SYSTEMTIME { wYear: 0, wMonth: 0, wDayOfWeek: 0, wDay: 0, wHour: 0, wMinute: 0, wSecond: 0, wMilliseconds: 0 };
    let (mut st, mut local, mut back) = (z, z, FILETIME { dwLowDateTime: 0, dwHighDateTime: 0 });
    // SAFETY: valid pointers to local structures; a null zone is this
    // computer's own.
    let ok = unsafe {
        FileTimeToSystemTime(&utc, &mut st) != 0
            && SystemTimeToTzSpecificLocalTimeEx(std::ptr::null(), &st, &mut local) != 0
            && SystemTimeToFileTime(&local, &mut back) != 0
    };
    ok.then(|| (((back.dwHighDateTime as i64) << 32 | back.dwLowDateTime as i64) - t) / 10_000_000)
}

#[cfg(not(windows))]
pub(crate) fn local_offset_at(_unix: f64) -> Option<i64> {
    None
}

#[cfg(not(windows))]
pub(crate) fn local_time() -> (u16, u16, u16, u16, u16, u16) {
    // UTC civil time (no time-zone database without extra crates).
    let secs = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap_or_default().as_secs();
    let (days, rem) = ((secs / 86_400) as i64, secs % 86_400);
    let z = days + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z - era * 146_097;
    let yoe = (doe - doe / 1_460 + doe / 36_524 - doe / 146_096) / 365;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    let y = yoe + era * 400 + i64::from(m <= 2);
    (y as u16, m as u16, d as u16, (rem / 3600) as u16, (rem / 60 % 60) as u16, (rem % 60) as u16)
}

/// `YYYY-MM-DD_HHMMSS_<MHz, 4 decimals>_<mode>.wav`.
pub fn file_name(t: (u16, u16, u16, u16, u16, u16), freq_hz: f64, mode: Mode) -> String {
    format!(
        "{:04}-{:02}-{:02}_{:02}{:02}{:02}_{:.4}_{}.wav",
        t.0,
        t.1,
        t.2,
        t.3,
        t.4,
        t.5,
        freq_hz / 1e6,
        crate::config::mode_name(mode)
    )
}

/// Starts recording into `dir` (created if missing). Only one recording at
/// a time.
pub fn start(dir: &Path, freq_hz: f64, mode: Mode) -> Result<Recording, String> {
    let mut g = lock(&REC);
    if g.is_some() {
        return Err("recording already running".into());
    }
    std::fs::create_dir_all(dir).map_err(|e| format!("folder {} not usable: {e}", dir.display()))?;
    let name = file_name(local_time(), freq_hz, mode);
    let mut path = dir.join(&name);
    let mut n = 2;
    while path.exists() {
        path = dir.join(format!("{}_{n}.wav", name.trim_end_matches(".wav")));
        n += 1;
    }
    let mut file = File::create(&path).map_err(|e| format!("cannot create {}: {e}", path.display()))?;
    file.write_all(&crate::listen::wav_bytes(&[], AUDIO_RATE)).map_err(|e| format!("cannot write {}: {e}", path.display()))?;
    let (prod, cons) = RingBuffer::new(REC_RING);
    let p2 = path.clone();
    let writer = std::thread::Builder::new()
        .name("etere-rec".into())
        .spawn(move || write_loop(file, cons, &p2))
        .map_err(|e| format!("cannot start the recording: {e}"))?;
    let dropped = Arc::new(AtomicU64::new(0));
    *g = Some(RecTap { prod, dropped: dropped.clone() });
    REC_ON.store(true, Ordering::Relaxed);
    crate::applog!("registrazione avviata: {}", path.display());
    Ok(Recording { path, started: Instant::now(), dropped, writer: Some(writer) })
}

impl Recording {
    pub fn path(&self) -> &Path {
        &self.path
    }

    pub fn elapsed(&self) -> Duration {
        self.started.elapsed()
    }

    pub fn dropped(&self) -> u64 {
        self.dropped.load(Ordering::Relaxed)
    }

    /// Stops: the DSP thread's end of the ring is closed, the writer drains
    /// it, fixes the header and ends (at most ~100 ms).
    pub fn stop(mut self) -> Finished {
        let (samples, error) = self.finish();
        let kept = samples > 0;
        crate::applog!(
            "registrazione fermata: {} ({:.1} s, blocchi persi {}){}",
            self.path.display(),
            samples as f64 / AUDIO_RATE as f64,
            self.dropped(),
            if kept { "" } else { ": nessun audio, file rimosso" }
        );
        Finished { path: self.path.clone(), samples, dropped: self.dropped(), kept, error }
    }

    fn finish(&mut self) -> (u64, Option<String>) {
        REC_ON.store(false, Ordering::Relaxed);
        // Dropping the producer tells the writer to finish.
        *lock(&REC) = None;
        match self.writer.take().map(|w| w.join()) {
            Some(Ok(Ok(n))) => (n, None),
            Some(Ok(Err(e))) => (0, Some(e.to_string())),
            Some(Err(_)) => (0, Some("internal recording error".into())),
            None => (0, None),
        }
    }
}

impl Drop for Recording {
    fn drop(&mut self) {
        if self.writer.is_some() {
            self.finish();
        }
    }
}

fn patch_header(f: &mut File, samples: u64) -> std::io::Result<()> {
    let data = (samples * 2).min(u32::MAX as u64 - 36) as u32;
    f.seek(SeekFrom::Start(4))?;
    f.write_all(&(36 + data).to_le_bytes())?;
    f.seek(SeekFrom::Start(40))?;
    f.write_all(&data.to_le_bytes())?;
    f.seek(SeekFrom::End(0))?;
    f.flush()
}

/// Writer thread: drains the ring, writes 16-bit samples, keeps the header
/// current. Returns the samples written; removes the file if none.
fn write_loop(mut f: File, mut cons: Consumer<f32>, path: &Path) -> std::io::Result<u64> {
    let mut bytes: Vec<u8> = Vec::with_capacity(REC_RING * 2);
    let mut samples: u64 = 0;
    let mut header_at = Instant::now();
    let mut header_samples = 0u64;
    let r = (|| -> std::io::Result<()> {
        loop {
            let done = cons.is_abandoned();
            let n = cons.slots();
            if n > 0 {
                bytes.clear();
                if let Ok(chunk) = cons.read_chunk(n) {
                    let (a, b) = chunk.as_slices();
                    for &s in a.iter().chain(b) {
                        bytes.extend_from_slice(&((s.clamp(-1.0, 1.0) * 32767.0).round() as i16).to_le_bytes());
                    }
                    chunk.commit_all();
                }
                f.write_all(&bytes)?;
                samples += n as u64;
            }
            if done {
                return patch_header(&mut f, samples);
            }
            if samples != header_samples && header_at.elapsed() >= HEADER_EVERY {
                patch_header(&mut f, samples)?;
                header_samples = samples;
                header_at = Instant::now();
            }
            std::thread::sleep(WRITER_PERIOD);
        }
    })();
    drop(f);
    if samples == 0 {
        let _ = std::fs::remove_file(path);
    }
    r.map(|_| samples)
}

// ----------------------------------------------------------------- playback

/// What a WAV file holds (PCM 16-bit only).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct WavInfo {
    pub rate: u32,
    pub channels: u16,
    /// Offset and length of the sample data, bytes.
    pub data_at: u64,
    pub data_len: u64,
}

impl WavInfo {
    pub fn seconds(&self) -> f64 {
        self.data_len as f64 / (2.0 * self.channels.max(1) as f64 * self.rate.max(1) as f64)
    }
}

/// Reads the header. A data length of 0 or past the end of the file (a
/// recording cut short) means "to the end of the file".
pub fn read_wav_info(f: &mut File) -> Result<WavInfo, String> {
    let size = f.metadata().map_err(|e| e.to_string())?.len();
    let mut h = [0u8; 12];
    f.seek(SeekFrom::Start(0)).map_err(|e| e.to_string())?;
    f.read_exact(&mut h).map_err(|_| "file too short".to_string())?;
    if &h[0..4] != b"RIFF" || &h[8..12] != b"WAVE" {
        return Err("not a WAV file".into());
    }
    let mut pos = 12u64;
    let mut fmt: Option<(u16, u16, u32, u16)> = None;
    loop {
        let mut c = [0u8; 8];
        f.seek(SeekFrom::Start(pos)).map_err(|e| e.to_string())?;
        if f.read_exact(&mut c).is_err() {
            return Err("audio data not found".into());
        }
        let len = u32::from_le_bytes([c[4], c[5], c[6], c[7]]) as u64;
        match &c[0..4] {
            b"fmt " => {
                let mut b = [0u8; 16];
                f.read_exact(&mut b).map_err(|_| "format not readable".to_string())?;
                fmt = Some((
                    u16::from_le_bytes([b[0], b[1]]),
                    u16::from_le_bytes([b[2], b[3]]),
                    u32::from_le_bytes([b[4], b[5], b[6], b[7]]),
                    u16::from_le_bytes([b[14], b[15]]),
                ));
            }
            b"data" => {
                let (format, channels, rate, bits) = fmt.ok_or("format missing")?;
                if format != 1 || bits != 16 || channels == 0 || rate == 0 {
                    return Err("format not supported (16-bit PCM needed)".into());
                }
                let at = pos + 8;
                let rest = size.saturating_sub(at);
                let data_len = if len == 0 || len > rest { rest } else { len };
                let frame = 2 * channels as u64;
                return Ok(WavInfo { rate, channels, data_at: at, data_len: data_len / frame * frame });
            }
            _ => {}
        }
        pos += 8 + len + (len & 1);
    }
}

/// Duration of a WAV from its size alone (16-bit mono at the audio rate, as
/// recorded here): no file is opened.
pub fn seconds_from_size(bytes: u64) -> f64 {
    bytes.saturating_sub(HEADER_LEN) as f64 / (2.0 * AUDIO_RATE as f64)
}

/// Streaming linear-interpolation resampler (playback of WAVs at another rate).
pub struct Linear {
    /// Input samples per output sample.
    step: f64,
    /// Position of the next output between `prev` (0) and the next input (1).
    t: f64,
    prev: Option<f32>,
}

impl Linear {
    pub fn new(in_rate: u32, out_rate: u32) -> Linear {
        Linear { step: in_rate as f64 / out_rate as f64, t: 0.0, prev: None }
    }

    pub fn process(&mut self, input: &[f32], out: &mut Vec<f32>) {
        for &x in input {
            let Some(p) = self.prev else {
                self.prev = Some(x);
                continue;
            };
            while self.t < 1.0 {
                out.push(p + (x - p) * self.t as f32);
                self.t += self.step;
            }
            self.t -= 1.0;
            self.prev = Some(x);
        }
    }
}

/// Starts playing a WAV (stopping any other playback).
pub fn play(path: &Path) -> Result<(), String> {
    stop_playback();
    let mut f = File::open(path).map_err(|e| format!("cannot open {}: {e}", path.display()))?;
    let info = read_wav_info(&mut f)?;
    f.seek(SeekFrom::Start(info.data_at)).map_err(|e| e.to_string())?;
    let (prod, cons) = RingBuffer::new(PLAY_RING);
    std::thread::Builder::new()
        .name("etere-play".into())
        .spawn(move || read_loop(f, info, prod))
        .map_err(|e| format!("cannot start playback: {e}"))?;
    *lock(&PLAY) = Some(cons);
    PLAYING.store(true, Ordering::Relaxed);
    crate::applog!("riproduzione: {} ({:.1} s)", path.display(), info.seconds());
    Ok(())
}

/// Stops the playback (the live audio comes back on the next block).
pub fn stop_playback() {
    PLAYING.store(false, Ordering::Relaxed);
    // Dropping the consumer tells the reader thread to end.
    *lock(&PLAY) = None;
}

pub fn playing() -> bool {
    PLAYING.load(Ordering::Relaxed)
}

/// Reader thread: decodes the data into the ring until the end of the data
/// or until the playback is stopped. Dropping the producer marks the end.
fn read_loop(f: File, info: WavInfo, mut prod: Producer<f32>) {
    const FRAMES: usize = 4096;
    let ch = info.channels as usize;
    let mut r = std::io::BufReader::new(f).take(info.data_len);
    let mut raw = vec![0u8; FRAMES * 2 * ch];
    let mut mono: Vec<f32> = Vec::with_capacity(FRAMES);
    let mut out: Vec<f32> = Vec::with_capacity(FRAMES * 2 + 16);
    let mut rs = (info.rate != AUDIO_RATE).then(|| Linear::new(info.rate, AUDIO_RATE));
    loop {
        let mut got = 0;
        while got < raw.len() {
            match r.read(&mut raw[got..]) {
                Ok(0) | Err(_) => break,
                Ok(n) => got += n,
            }
        }
        let frames = got / (2 * ch);
        if frames == 0 {
            return;
        }
        mono.clear();
        for fr in raw[..frames * 2 * ch].chunks_exact(2 * ch) {
            let sum: f32 = fr.as_chunks::<2>().0.iter().map(|b| i16::from_le_bytes(*b) as f32 / 32767.0).sum();
            mono.push(sum / ch as f32);
        }
        let data: &[f32] = match rs.as_mut() {
            Some(l) => {
                out.clear();
                l.process(&mono, &mut out);
                &out
            }
            None => &mono,
        };
        let mut rest = data;
        while !rest.is_empty() {
            if prod.is_abandoned() {
                return;
            }
            let (_, r2) = prod.push_partial_slice(rest);
            rest = r2;
            if !rest.is_empty() {
                std::thread::sleep(Duration::from_millis(20));
            }
        }
    }
}

/// Serialises the tests that use the global taps.
#[cfg(test)]
pub static TEST_LOCK: Mutex<()> = Mutex::new(());

/// Tests: the taps are global, and other tests run whole receive chains in
/// parallel, whose audio would enter a recording under test (seen: 24773
/// samples recorded for 24000 sent) or eat a playback. While a thread is
/// named here, audio from any other thread is ignored.
#[cfg(test)]
pub static TEST_TAP_OWNER: Mutex<Option<std::thread::ThreadId>> = Mutex::new(None);

#[cfg(test)]
mod tests {
    use super::*;

    /// Names the calling thread as the only source of audio until dropped.
    struct OwnTaps;
    fn own_taps() -> OwnTaps {
        *lock(&TEST_TAP_OWNER) = Some(std::thread::current().id());
        OwnTaps
    }
    impl Drop for OwnTaps {
        fn drop(&mut self) {
            *lock(&TEST_TAP_OWNER) = None;
        }
    }

    fn tmp_dir(name: &str) -> PathBuf {
        let d = std::env::temp_dir().join(format!("etere-rec-test-{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        d
    }

    /// Plays to the end through `tap`, one 1000-sample block at a time, as
    /// the DSP thread does, but never faster than the reader thread fills
    /// the ring: each block is taken only once it is complete (or the data
    /// has ended), so no underrun zeros enter the output, whatever the load
    /// of the machine. Only the final block may be padded with zeros.
    fn collect_playback() -> Vec<f32> {
        const BLOCK: usize = 1000;
        let t = Instant::now();
        let mut got = Vec::new();
        while playing() {
            loop {
                let ready = lock(&PLAY).as_ref().is_none_or(|c| c.slots() >= BLOCK || c.is_abandoned());
                if ready {
                    break;
                }
                assert!(t.elapsed() < Duration::from_secs(60), "reader thread stalled");
                std::thread::sleep(Duration::from_millis(1));
            }
            let mut b = vec![9.0f32; BLOCK];
            tap(&mut b, true);
            got.extend_from_slice(&b);
        }
        got
    }

    #[test]
    fn names() {
        let n = file_name((2026, 12, 7, 3, 15, 2), 145_500_000.0, Mode::Nfm);
        assert_eq!(n, "2026-12-07_031502_145.5000_NFM.wav");
        assert_eq!(seconds_from_size(44 + 96_000), 1.0);
    }

    /// Records through the tap and the writer thread, then plays the file
    /// back through the playback path: the same samples (16-bit) come out.
    #[test]
    fn record_then_play_back_gives_the_same_samples() {
        let _g = lock(&TEST_LOCK);
        let _o = own_taps();
        let dir = tmp_dir("rt");
        let rec = start(&dir, 145_500_000.0, Mode::Nfm).unwrap();
        let mut sent = Vec::new();
        let mut k = 0usize;
        for blk in 0..40 {
            let mut b: Vec<f32> = (0..800)
                .map(|_| {
                    k += 1;
                    0.5 * (k as f32 * 0.0731).sin() + 0.2 * (k as f32 * 0.391).sin()
                })
                .collect();
            // Every 4th block arrives with the squelch closed: not recorded.
            let open = blk % 4 != 3;
            tap(&mut b, open);
            if open {
                sent.extend_from_slice(&b);
            }
            std::thread::sleep(Duration::from_millis(2));
        }
        let fin = rec.stop();
        assert!(fin.kept && fin.error.is_none(), "{fin:?}");
        assert_eq!(fin.samples as usize, sent.len());
        assert_eq!(fin.dropped, 0);
        let mut f = File::open(&fin.path).unwrap();
        let info = read_wav_info(&mut f).unwrap();
        assert_eq!((info.rate, info.channels, info.data_len), (AUDIO_RATE, 1, 2 * sent.len() as u64));
        assert_eq!(seconds_from_size(std::fs::metadata(&fin.path).unwrap().len()), info.seconds());

        play(&fin.path).unwrap();
        let got = collect_playback();
        assert!(got.len() >= sent.len() && got[sent.len()..].iter().all(|&v| v == 0.0), "{} vs {}", got.len(), sent.len());
        let q = |v: f32| (v.clamp(-1.0, 1.0) * 32767.0).round() / 32767.0;
        for (i, (&a, &b)) in sent.iter().zip(&got).enumerate() {
            assert!((q(a) - b).abs() < 1e-6, "sample {i}: {a} vs {b}");
        }
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn squelch_always_closed_leaves_no_file() {
        let _g = lock(&TEST_LOCK);
        let _o = own_taps();
        let dir = tmp_dir("closed");
        let rec = start(&dir, 99_800_000.0, Mode::Nfm).unwrap();
        let mut b = vec![0.3f32; 960];
        for _ in 0..10 {
            tap(&mut b, false);
        }
        let fin = rec.stop();
        assert!(!fin.kept);
        assert_eq!(fin.samples, 0);
        assert!(!fin.path.exists());
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// A WAV at another rate is resampled to the audio rate: length within
    /// 1 %, correlation with the ideal signal above 0.99.
    #[test]
    fn playback_resamples_other_rates() {
        let _g = lock(&TEST_LOCK);
        let _o = own_taps();
        let dir = tmp_dir("rs");
        std::fs::create_dir_all(&dir).unwrap();
        let in_rate = 22_050u32;
        let secs = 0.5;
        let f0 = 440.0f64;
        let n = (in_rate as f64 * secs) as usize;
        let x: Vec<f32> = (0..n).map(|i| (0.6 * (std::f64::consts::TAU * f0 * i as f64 / in_rate as f64).sin()) as f32).collect();
        let p = dir.join("t.wav");
        std::fs::write(&p, crate::listen::wav_bytes(&x, in_rate)).unwrap();
        play(&p).unwrap();
        let got = collect_playback();
        // No underrun is possible (see `collect_playback`): the output starts
        // with the recording (sin 0 = 0 included); only the last block is padded.
        let end = got.iter().rposition(|&v| v != 0.0).unwrap() + 1;
        let y = &got[..end];
        let want = (secs * AUDIO_RATE as f64) as usize;
        assert!((y.len() as f64 - want as f64).abs() < 0.01 * want as f64, "{} vs {want}", y.len());
        let ideal: Vec<f64> = (0..y.len()).map(|i| (std::f64::consts::TAU * f0 * i as f64 / AUDIO_RATE as f64).sin()).collect();
        let dot: f64 = y.iter().zip(&ideal).map(|(&a, &b)| a as f64 * b).sum();
        let ea: f64 = y.iter().map(|&a| a as f64 * a as f64).sum();
        let eb: f64 = ideal.iter().map(|b| b * b).sum();
        let corr = dot / (ea * eb).sqrt();
        assert!(corr > 0.99, "correlation {corr}");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn header_of_a_cut_recording_reads_to_the_end() {
        let dir = tmp_dir("cut");
        std::fs::create_dir_all(&dir).unwrap();
        let p = dir.join("c.wav");
        let mut bytes = crate::listen::wav_bytes(&[], AUDIO_RATE);
        bytes.extend(std::iter::repeat_n(0u8, 4800 * 2));
        std::fs::write(&p, &bytes).unwrap();
        let info = read_wav_info(&mut File::open(&p).unwrap()).unwrap();
        assert_eq!(info.data_len, 9600);
        let _ = std::fs::remove_dir_all(&dir);
    }
}
