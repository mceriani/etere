//! Audio output: lock-free SPSC ring from the DSP thread to the sound card
//! callback (cpal), clock-drift control, and a paced null sink for the
//! self-test.

use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

use cpal::traits::{DeviceTrait, HostTrait, StreamTrait};
use rtrb::{Consumer, RingBuffer};

pub const AUDIO_RATE: u32 = 48_000;
/// Ring capacity: 0.5 s.
pub const RING_CAP: usize = 24_000;
/// Fill level the drift controller aims at: 80 ms.
pub const TARGET_FILL: usize = 3_840;

pub fn ring() -> (rtrb::Producer<f32>, Consumer<f32>) {
    RingBuffer::new(RING_CAP)
}

/// Counters shared between the DSP thread, the audio callback and the UI.
#[derive(Default)]
pub struct AudioShared {
    /// Volume as f32 bits (linear gain).
    pub volume: AtomicU32,
    pub underruns: AtomicU64,
}

impl AudioShared {
    pub fn new(volume: f32) -> AudioShared {
        let s = AudioShared::default();
        s.set_volume(volume);
        s
    }

    pub fn set_volume(&self, v: f32) {
        self.volume.store(v.to_bits(), Ordering::Relaxed);
    }

    fn volume(&self) -> f32 {
        f32::from_bits(self.volume.load(Ordering::Relaxed))
    }
}

/// State owned by the output callback. Never allocates or locks.
struct Feeder {
    cons: Consumer<f32>,
    shared: Arc<AudioShared>,
    channels: usize,
    primed: bool,
}

impl Feeder {
    fn fill(&mut self, data: &mut [f32]) {
        let ch = self.channels.max(1);
        let frames = data.len() / ch;
        let avail = self.cons.slots();
        if !self.primed {
            // After start or an underrun, wait until the ring holds the target
            // amount: one clean gap instead of a train of crackles.
            if avail < TARGET_FILL {
                data.fill(0.0);
                return;
            }
            self.primed = true;
        }
        let n = avail.min(frames);
        let vol = self.shared.volume();
        if let Ok(chunk) = self.cons.read_chunk(n) {
            let (a, b) = chunk.as_slices();
            for (frame, &s) in data.chunks_exact_mut(ch).zip(a.iter().chain(b.iter())) {
                frame.fill(s * vol);
            }
            chunk.commit_all();
        }
        if n < frames {
            data[n * ch..].fill(0.0);
            self.shared.underruns.fetch_add(1, Ordering::Relaxed);
            self.primed = false;
        }
    }
}

/// Where the audio ring is drained.
pub enum AudioSink {
    /// The default sound card.
    Device,
    /// A thread consuming at exactly 48 kHz of wall-clock time, keeping the
    /// last second of audio for analysis (self-test).
    Null(Arc<Mutex<Capture>>),
}

/// Keeps the sink alive; dropping it stops the sound.
pub enum AudioOutput {
    Device(#[allow(dead_code)] cpal::Stream),
    Null(#[allow(dead_code)] NullSink),
    None,
}

/// Opens the sink. Errors are returned as an Italian message; the receiver
/// keeps running without sound in that case.
pub fn open(sink: AudioSink, cons: Consumer<f32>, shared: Arc<AudioShared>) -> Result<AudioOutput, String> {
    match sink {
        AudioSink::Device => open_device(cons, shared).map(AudioOutput::Device),
        AudioSink::Null(cap) => Ok(AudioOutput::Null(NullSink::spawn(cons, cap))),
    }
}

fn open_device(cons: Consumer<f32>, shared: Arc<AudioShared>) -> Result<cpal::Stream, String> {
    let host = cpal::default_host();
    let device = host.default_output_device().ok_or("no audio output device")?;
    let def = device
        .default_output_config()
        .map_err(|e| format!("audio device not usable: {e}"))?;
    let channels = def.channels();
    // WASAPI converts 48 kHz f32 to the mixer format (AUTOCONVERTPCM).
    let config = cpal::StreamConfig {
        channels,
        sample_rate: AUDIO_RATE,
        buffer_size: cpal::BufferSize::Default,
    };
    let mut feeder = Feeder { cons, shared, channels: channels as usize, primed: false };
    let stream = device
        .build_output_stream(
            config,
            move |data: &mut [f32], _: &cpal::OutputCallbackInfo| feeder.fill(data),
            |_err| {},
            None,
        )
        .map_err(|e| format!("cannot open the audio output: {e}"))?;
    stream.play().map_err(|e| format!("cannot start the audio: {e}"))?;
    Ok(stream)
}

/// Last second of audio seen by the null sink.
pub struct Capture {
    pub buf: Vec<f32>,
    pub pos: usize,
    pub total: u64,
    /// Whole recording (listening test), when enabled.
    pub record: Option<Vec<f32>>,
}

impl Capture {
    pub fn new() -> Capture {
        Capture { buf: vec![0.0; AUDIO_RATE as usize], pos: 0, total: 0, record: None }
    }

    /// Also keeps every sample (capacity for seconds reserved up front).
    pub fn recording(seconds: f64) -> Capture {
        let mut c = Capture::new();
        c.record = Some(Vec::with_capacity((seconds * AUDIO_RATE as f64) as usize + AUDIO_RATE as usize));
        c
    }

    /// The captured samples in time order.
    pub fn ordered(&self) -> Vec<f32> {
        let n = self.buf.len();
        if self.total < n as u64 {
            return self.buf[..self.pos].to_vec();
        }
        let mut v = Vec::with_capacity(n);
        v.extend_from_slice(&self.buf[self.pos..]);
        v.extend_from_slice(&self.buf[..self.pos]);
        v
    }
}

pub struct NullSink {
    stop: Arc<AtomicBool>,
    thread: Option<JoinHandle<()>>,
}

impl NullSink {
    fn spawn(mut cons: Consumer<f32>, cap: Arc<Mutex<Capture>>) -> NullSink {
        let stop = Arc::new(AtomicBool::new(false));
        let stop2 = stop.clone();
        let thread = std::thread::Builder::new()
            .name("etere-null-audio".into())
            .spawn(move || {
                const PERIOD: usize = 480; // 10 ms
                let mut tmp = vec![0f32; PERIOD];
                let start = Instant::now();
                let mut ticks: u64 = 0;
                let mut primed = false;
                while !stop2.load(Ordering::Relaxed) {
                    ticks += 1;
                    let due = start + Duration::from_millis(10 * ticks);
                    let now = Instant::now();
                    if due > now {
                        std::thread::sleep(due - now);
                    }
                    if !primed {
                        if cons.slots() < TARGET_FILL {
                            continue;
                        }
                        primed = true;
                    }
                    let n = cons.slots().min(PERIOD);
                    let (a, b) = cons.pop_partial_slice(&mut tmp[..n]);
                    debug_assert!(a.len() == n && b.is_empty());
                    let mut c = cap.lock().unwrap_or_else(|p| p.into_inner());
                    let len = c.buf.len();
                    for &s in &tmp[..n] {
                        let p = c.pos;
                        c.buf[p] = s;
                        c.pos = (p + 1) % len;
                    }
                    c.total += n as u64;
                    if let Some(r) = c.record.as_mut() {
                        r.extend_from_slice(&tmp[..n]);
                    }
                    if n < PERIOD {
                        primed = false;
                    }
                }
            })
            .expect("cannot spawn audio thread");
        NullSink { stop, thread: Some(thread) }
    }
}

impl Drop for NullSink {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::Relaxed);
        if let Some(t) = self.thread.take() {
            let _ = t.join();
        }
    }
}

/// Keeps the ring near [`TARGET_FILL`] by trimming the resampler ratio: the
/// HackRF (or simulator) clock and the sound card clock never agree exactly.
pub struct DriftControl {
    avg_fill: f64,
    integ: f64,
    trim: f64,
}

impl DriftControl {
    pub fn new() -> DriftControl {
        DriftControl { avg_fill: TARGET_FILL as f64, integ: 0.0, trim: 1.0 }
    }

    pub fn avg_fill(&self) -> f64 {
        self.avg_fill
    }

    /// `fill`: samples currently in the ring; `dt`: seconds since the last
    /// call. Returns the resampler trim (output rate = 48 kHz * trim).
    pub fn update(&mut self, fill: usize, dt: f64) -> f64 {
        let a = (dt / 0.5).min(1.0);
        self.avg_fill += (fill as f64 - self.avg_fill) * a;
        // Error in seconds of audio. Critically damped PI loop (~10 s).
        let err = (TARGET_FILL as f64 - self.avg_fill) / AUDIO_RATE as f64;
        self.integ = (self.integ + err * dt).clamp(-0.5, 0.5);
        self.trim = (1.0 + 0.2 * err + 0.01 * self.integ).clamp(0.99, 1.01);
        self.trim
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Simulated drifting sound card: the loop settles near the target.
    #[test]
    fn drift_control_converges() {
        let mut dc = DriftControl::new();
        let card_ratio = 1.0 + 300e-6; // the card consumes 300 ppm faster
        let mut fill = TARGET_FILL as f64;
        let dt = 0.01;
        let mut trim = 1.0;
        for _ in 0..(120.0 / dt) as usize {
            fill += AUDIO_RATE as f64 * dt * (trim - card_ratio);
            trim = dc.update(fill.max(0.0) as usize, dt);
        }
        assert!((fill - TARGET_FILL as f64).abs() < 200.0, "fill {fill}");
        assert!((trim - card_ratio).abs() < 50e-6, "trim {trim}");
    }

    #[test]
    fn feeder_underrun_is_silence() {
        let (mut p, c) = ring();
        let shared = Arc::new(AudioShared::new(1.0));
        let mut f = Feeder { cons: c, shared: shared.clone(), channels: 2, primed: false };
        for _ in 0..TARGET_FILL {
            p.push(0.5).unwrap();
        }
        let mut out = vec![9.0f32; 2 * (TARGET_FILL + 10)];
        f.fill(&mut out);
        assert!(out[..2 * TARGET_FILL].iter().all(|&v| v == 0.5));
        assert!(out[2 * TARGET_FILL..].iter().all(|&v| v == 0.0));
        assert_eq!(shared.underruns.load(Ordering::Relaxed), 1);
    }
}
