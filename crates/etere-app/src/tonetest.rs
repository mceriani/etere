//! `--tone-test`: selective tones (CTCSS, DCS, DTMF, 5-tone, 1750 Hz) on the
//! FM voice channels of an IQ recording, in Italian.
//!
//! `etere --tone-test --iq-file <file.iq> --vfo <MHz> [--start s] [--seconds N] [--analyse]`
//! (one channel: transmissions and, with `--analyse`, the measurements of
//! each one)
//! `etere --tone-test --iq-file <file.iq> --survey [--seconds N] [--min-db dB] [--threads N]`
//! (search of the channels with transmissions, energy per 12.5 kHz window,
//! then the same measurements on every channel found)
//! `etere --tone-test --iq-file <file.iq> --detect --vfo <MHz,MHz,...> [--start s] [--seconds N] [--threads N]`
//! (the streaming detectors of `etere_dsp::tones` on each channel: events)
//! `etere --tone-test --synth [--trials N] [--threads N] [--seed N]`
//! (synthetic table: detection rate and wrong identities per row)
//! `etere --tone-test --cpu` (CPU of the detectors without the DDC, 3 runs)
//!
//! The survey and `--vfo` measurements are batch analyses of the stored
//! sub-audible branch and of the tonal frames of the voice branch (phase 1);
//! `--detect`, `--synth` and `--cpu` use the streaming detectors (phase 2).

use etere_dsp::spectrum::{Spectrum, Window};
use etere_dsp::speech::{SpeechEvidence, SpeechMeter, SpeechStats};
use etere_dsp::tones::analysis::{dcs_soft_bits, goertzel_amp, line_in_band, Line, SymbolLines, ToneFrame, ToneFrames};
use etere_dsp::nx::synth::Rng;
use etere_dsp::tones::dcs::{DcsCode, DcsTable, BIT_RATE};
use etere_dsp::tones::dcsdet::DcsDetector;
use etere_dsp::tones::detector::{ToneDetector, ToneEvent};
use etere_dsp::tones::synth::{transmit, Part};
use etere_dsp::tones::tables::{nearest_ctcss, SelcallStandard, CTCSS, DCS_CODES, DCS_STANDARD, DTMF_COLS, DTMF_KEYS, DTMF_ROWS, TONE_BURST_HZ};
use etere_dsp::tones::voice::VoiceEvent;
use etere_dsp::tones::{ToneFrontEnd, ToneSamples, POWER_BLOCK_S};
use etere_dsp::{Complex32, Ddc};
use std::collections::BTreeMap;
use std::io::{Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::sync::mpsc::sync_channel;
use std::sync::Arc;
use std::time::Instant;

struct Opts {
    iq: Option<PathBuf>,
    vfo_hz: Option<f64>,
    start: f64,
    seconds: Option<f64>,
    analyse: bool,
    survey: bool,
    min_db: f64,
    threads: usize,
    vfos: Vec<f64>,
    detect: bool,
    synth: bool,
    cpu: bool,
    trials: usize,
    seed: u64,
}

fn parse(args: &[String]) -> Result<Opts, String> {
    let mut o = Opts { iq: None, vfo_hz: None, start: 0.0, seconds: None, analyse: false, survey: false, min_db: 8.0, threads: 4, vfos: Vec::new(), detect: false, synth: false, cpu: false, trials: 200, seed: 1 };
    let mut it = args.iter();
    while let Some(a) = it.next() {
        let mut value = |name: &str| it.next().cloned().ok_or_else(|| format!("{name}: missing value"));
        let num = |v: String, name: &str| v.replace(',', ".").parse::<f64>().map_err(|_| format!("{name}: invalid value"));
        match a.as_str() {
            "--tone-test" | "--no-log" => {}
            "--iq-file" => o.iq = Some(PathBuf::from(value("--iq-file")?)),
            "--vfo" => {
                for v in value("--vfo")?.split([',', ';']).filter(|s| !s.trim().is_empty()) {
                    let hz = v.trim().parse::<f64>().map_err(|_| "--vfo: invalid value".to_string())? * 1e6;
                    o.vfos.push(hz);
                }
                o.vfo_hz = o.vfos.first().copied();
            }
            "--detect" | "--rileva" => o.detect = true,
            "--synth" | "--sintetico" => o.synth = true,
            "--cpu" => o.cpu = true,
            "--trials" => o.trials = (num(value("--trials")?, "--trials")? as usize).max(1),
            "--seed" => o.seed = num(value("--seed")?, "--seed")? as u64,
            "--start" => o.start = num(value("--start")?, "--start")?,
            "--seconds" => o.seconds = Some(num(value("--seconds")?, "--seconds")?),
            "--analyse" | "--analisi" => o.analyse = true,
            "--survey" | "--ricerca" => o.survey = true,
            "--min-db" => o.min_db = num(value("--min-db")?, "--min-db")?,
            "--threads" => o.threads = (num(value("--threads")?, "--threads")? as usize).clamp(1, 8),
            other => return Err(format!("invalid option with --tone-test: {other}")),
        }
    }
    if o.synth || o.cpu {
        return Ok(o);
    }
    if o.iq.is_none() {
        return Err("--tone-test wants --iq-file <file> with --vfo <MHz> or --survey, or --synth or --cpu".into());
    }
    if o.detect {
        if o.vfos.is_empty() || o.survey {
            return Err("--detect wants --vfo <MHz,MHz,...>".into());
        }
        return Ok(o);
    }
    if o.vfos.len() > 1 {
        return Err("--vfo with several channels is valid only with --detect".into());
    }
    if o.vfo_hz.is_some() == o.survey {
        return Err("--tone-test with --iq-file wants one of --vfo <MHz> and --survey".into());
    }
    Ok(o)
}

pub fn run(args: &[String]) -> ExitCode {
    let o = match parse(args) {
        Ok(o) => o,
        Err(e) => {
            eprintln!("etere: {e}");
            return ExitCode::from(2);
        }
    };
    println!("Selective tones on FM channels (CTCSS, DCS, DTMF, 5-tone, 1750 Hz).");
    let res = if o.synth {
        run_synth(&o)
    } else if o.cpu {
        run_cpu(&o)
    } else if o.detect {
        run_detect(&o)
    } else if o.survey {
        run_survey(&o)
    } else {
        run_vfo(&o)
    };
    match res {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            println!("ERROR: {e}");
            ExitCode::from(2)
        }
    }
}

fn meta_value(meta: &str, key: &str) -> Option<f64> {
    meta.lines().find_map(|l| l.strip_prefix(key)?.strip_prefix('=')?.trim().parse().ok())
}

struct Rec {
    path: PathBuf,
    centre: f64,
    rate: f64,
}

fn open_rec(path: &Path) -> Result<Rec, String> {
    let meta_path = path.with_extension("meta");
    let meta = std::fs::read_to_string(&meta_path).map_err(|e| format!("{}: {e}", meta_path.display()))?;
    let centre = meta_value(&meta, "centre_hz").ok_or("metadata without centre_hz")?;
    let rate = meta_value(&meta, "rate").ok_or("metadata without rate")?;
    Ok(Rec { path: path.to_path_buf(), centre, rate })
}

/// Reads the recording from `start` for `seconds` in blocks, calling `f`.
fn read_blocks(rec: &Rec, start: f64, seconds: Option<f64>, block: usize, mut f: impl FnMut(&[i8])) -> Result<u64, String> {
    let mut file = std::fs::File::open(&rec.path).map_err(|e| format!("{}: {e}", rec.path.display()))?;
    file.seek(SeekFrom::Start(((start * rec.rate) as u64) * 2)).map_err(|e| e.to_string())?;
    let limit = seconds.map(|s| (s * rec.rate * 2.0) as u64).unwrap_or(u64::MAX);
    let mut buf = vec![0u8; block & !1];
    let mut done = 0u64;
    while done < limit {
        let want = ((limit - done) as usize).min(buf.len()) & !1;
        let mut got = 0;
        while got < want {
            let n = file.read(&mut buf[got..want]).map_err(|e| e.to_string())?;
            if n == 0 {
                break;
            }
            got += n;
        }
        if got == 0 {
            break;
        }
        done += got as u64;
        // SAFETY-free reinterpretation: copy as i8.
        let ib: Vec<i8> = buf[..got].iter().map(|&v| v as i8).collect();
        f(&ib);
        if got < want {
            break;
        }
    }
    Ok(done)
}

// ------------------------------------------------------------------ channel chain

/// Hop of the tonal frames, seconds.
const FRAME_HOP_S: f64 = 0.010;
/// Target rate of the DDC (the receiver's NFM channel rate).
const NFM_TARGET_RATE: f64 = 48_000.0;

struct Chan {
    offset: f64,
    ddc: Ddc,
    fe: ToneFrontEnd,
    frames: ToneFrames,
    x: Vec<Complex32>,
    s: ToneSamples,
    power: Vec<f32>,
    sub: Vec<f32>,
    tf: Vec<ToneFrame>,
    t_ddc: f64,
    t_fe: f64,
    t_frames: f64,
    sym: SymbolLines,
    /// Voice branch kept while the channel power is above `gate` (linear),
    /// one segment per transmission, at most [`SPEECH_MAX_S`] each:
    /// (first power block, samples).
    gate: f32,
    vseg: Vec<(usize, Vec<f32>)>,
    open: bool,
    low: usize,
}

/// Voice kept per transmission for the speech evidence, seconds.
const SPEECH_MAX_S: f64 = 20.0;

impl Chan {
    fn new(rate: f64, offset: f64, gate_db: f32) -> Self {
        let ddc = Ddc::new(rate, NFM_TARGET_RATE, offset);
        let fe = ToneFrontEnd::new(ddc.output_rate());
        let frames = ToneFrames::new(fe.voice_rate(), FRAME_HOP_S);
        let sym = SymbolLines::new(fe.discriminator_rate());
        Chan {
            offset,
            ddc,
            fe,
            frames,
            x: Vec::new(),
            s: ToneSamples::default(),
            power: Vec::new(),
            sub: Vec::new(),
            tf: Vec::new(),
            t_ddc: 0.0,
            t_fe: 0.0,
            t_frames: 0.0,
            sym,
            gate: 10f32.powf(gate_db / 10.0),
            vseg: Vec::new(),
            open: false,
            low: 0,
        }
    }

    fn feed(&mut self, iq: &[i8]) {
        let t0 = Instant::now();
        self.x.clear();
        self.ddc.process(iq, &mut self.x);
        let t1 = Instant::now();
        self.s.clear();
        self.fe.process(&self.x, &mut self.s);
        let t2 = Instant::now();
        self.frames.push(&self.s.voice, &mut self.tf);
        let t3 = Instant::now();
        self.sym.push(self.fe.last_discriminator());
        // Gated voice for the speech evidence.
        let per_block = (self.fe.voice_rate() * POWER_BLOCK_S).round() as usize;
        let cap = (SPEECH_MAX_S * self.fe.voice_rate()) as usize;
        let nb = self.s.power.len();
        for (i, &v) in self.s.voice.iter().enumerate() {
            if i % per_block == 0 {
                let blk = (i / per_block).min(nb.saturating_sub(1));
                let on = self.s.power.get(blk).is_some_and(|&p| p > self.gate);
                if on {
                    self.low = 0;
                    if !self.open {
                        self.open = true;
                        self.vseg.push((self.power.len() + blk, Vec::new()));
                    }
                } else if self.open {
                    self.low += 1;
                    if self.low >= TX_OFF_BLOCKS {
                        self.open = false;
                    }
                }
            }
            if self.open && self.low == 0 {
                if let Some(seg) = self.vseg.last_mut() {
                    if seg.1.len() < cap {
                        seg.1.push(v);
                    }
                }
            }
        }
        self.power.extend_from_slice(&self.s.power);
        self.sub.extend_from_slice(&self.s.sub);
        self.t_ddc += (t1 - t0).as_secs_f64();
        self.t_fe += (t2 - t1).as_secs_f64();
        self.t_frames += (t3 - t2).as_secs_f64();
    }
}

/// Runs the chains over the recording with up to `threads` worker threads
/// (one reader, blocks shared). `gate_db`: chain power above which the
/// voice is kept for the speech evidence.
fn run_chains(rec: &Rec, start: f64, seconds: Option<f64>, offsets: &[f64], threads: usize, gate_db: f32) -> Result<(Vec<Chan>, f64, f64), String> {
    let nt = threads.min(offsets.len()).max(1);
    let mut groups: Vec<Vec<Chan>> = (0..nt).map(|_| Vec::new()).collect();
    for (i, &off) in offsets.iter().enumerate() {
        groups[i % nt].push(Chan::new(rec.rate, off, gate_db));
    }
    let mut senders = Vec::new();
    let mut handles = Vec::new();
    for mut g in groups {
        let (tx, rx) = sync_channel::<Arc<Vec<i8>>>(4);
        senders.push(tx);
        handles.push(std::thread::spawn(move || {
            let c0 = thread_cpu_s();
            while let Ok(b) = rx.recv() {
                for c in g.iter_mut() {
                    c.feed(&b);
                }
            }
            (g, thread_cpu_s() - c0)
        }));
    }
    let done = read_blocks(rec, start, seconds, 1 << 21, |b| {
        let a = Arc::new(b.to_vec());
        for s in &senders {
            let _ = s.send(a.clone());
        }
    })?;
    drop(senders);
    let mut chans = Vec::new();
    let mut cpu = 0.0;
    for h in handles {
        let (g, c) = h.join().map_err(|_| "thread failed".to_string())?;
        cpu += c;
        chans.extend(g);
    }
    chans.sort_by(|a, b| a.offset.total_cmp(&b.offset));
    Ok((chans, done as f64 / 2.0 / rec.rate, cpu))
}

// ------------------------------------------------------------------ analysis

/// Transmission start: power above floor + this for 3 blocks (30 ms).
const TX_ON_DB: f32 = 10.0;
/// Transmission end: power below floor + this for 30 blocks (300 ms).
const TX_OFF_DB: f32 = 6.0;
const TX_OFF_BLOCKS: usize = 30;
const TX_MIN_S: f64 = 0.3;

struct Tx {
    b0: usize,
    b1: usize,
    level_db: f32,
}

fn percentile(v: &[f32], p: f64) -> f32 {
    if v.is_empty() {
        return f32::NAN;
    }
    let mut s = v.to_vec();
    s.sort_by(|a, b| a.total_cmp(b));
    s[((s.len() - 1) as f64 * p).round() as usize]
}

fn segment(pdb: &[f32], floor: f32) -> Vec<Tx> {
    let mut out = Vec::new();
    let mut i = 0;
    while i + 3 <= pdb.len() {
        if pdb[i..i + 3].iter().all(|&p| p > floor + TX_ON_DB) {
            let b0 = i;
            let mut j = i + 3;
            let mut low = 0;
            while j < pdb.len() {
                if pdb[j] < floor + TX_OFF_DB {
                    low += 1;
                    if low >= TX_OFF_BLOCKS {
                        break;
                    }
                } else {
                    low = 0;
                }
                j += 1;
            }
            let b1 = j - low;
            if (b1 - b0) as f64 * POWER_BLOCK_S >= TX_MIN_S {
                let level_db = percentile(&pdb[b0..b1], 0.5) - floor;
                out.push(Tx { b0, b1, level_db });
            }
            i = j.max(i + 1);
        } else {
            i += 1;
        }
    }
    out
}

#[derive(Default)]
struct TxReport {
    t0: f64,
    dur: f64,
    level_db: f32,
    offset_hz: f64,
    ctcss: Option<Line>,
    ctcss_seg: Vec<f64>,
    /// Second strongest line 60-260 Hz (more than 3 Hz from the first).
    ctcss_second: Option<Line>,
    onset_ms: Option<f64>,
    tail_ms: Option<f64>,
    phase_jump: Option<(f64, f64)>,
    dcs: Vec<(DcsCode, usize, usize)>,
    dcs_words: f64,
    dcs_rate: f64,
    voice_rms: f32,
    voice_cv: f32,
    power_cv: f32,
    /// Strongest line of |d/dt| (Hz, dB over the median).
    sym: Option<(f64, f32)>,
    speech: Option<SpeechStats>,
    tonal: Vec<String>,
}

struct ChanReport {
    freq: f64,
    floor_db: f32,
    own_floor_db: f32,
    txs: Vec<TxReport>,
}

fn db(p: f32) -> f32 {
    10.0 * p.max(1e-20).log10()
}

fn analyse_chan(c: &Chan, vfo: f64, t_start: f64, table: &DcsTable, band_floor: f32) -> ChanReport {
    let pdb: Vec<f32> = c.power.iter().map(|&p| db(p)).collect();
    let own = percentile(&pdb, 0.10);
    let floor = own.min(band_floor);
    let txs = segment(&pdb, floor);
    let sr = c.fe.sub_rate();
    let mut reps = Vec::new();
    for tx in &txs {
        let t0 = tx.b0 as f64 * POWER_BLOCK_S;
        let t1 = tx.b1 as f64 * POWER_BLOCK_S;
        let mut r = TxReport { t0: t0 + t_start, dur: t1 - t0, level_db: tx.level_db, ..Default::default() };
        let idx = |t: f64| ((t * sr).round().max(0.0) as usize).min(c.sub.len());
        let (a, b) = (idx(t0 + 0.1), idx(t1 - 0.05));
        if b > a + 16 {
            let s = &c.sub[a..b];
            r.offset_hz = s.iter().map(|&v| v as f64).sum::<f64>() / s.len() as f64;
        }
        // Voice-band features of the frames inside the transmission.
        let fi = |t: f64| ((t / FRAME_HOP_S).round().max(0.0) as usize).min(c.tf.len());
        let frames = &c.tf[fi(t0 + 0.05)..fi(t1 - 0.05).max(fi(t0 + 0.05))];
        if !frames.is_empty() {
            let m = frames.iter().map(|f| f.rms as f64).sum::<f64>() / frames.len() as f64;
            let sd = (frames.iter().map(|f| (f.rms as f64 - m).powi(2)).sum::<f64>() / frames.len() as f64).sqrt();
            r.voice_rms = m as f32;
            r.voice_cv = (sd / m.max(1e-9)) as f32;
        }
        let pw = &c.power[tx.b0..tx.b1];
        let pm = pw.iter().map(|&p| p as f64).sum::<f64>() / pw.len() as f64;
        let psd = (pw.iter().map(|&p| (p as f64 - pm).powi(2)).sum::<f64>() / pw.len() as f64).sqrt();
        r.power_cv = (psd / pm.max(1e-20)) as f32;
        let cs = c.sym.chunk_s();
        r.sym = c.sym.strongest((t0 / cs).ceil() as usize, (t1 / cs).floor() as usize);
        if let Some(seg) = c.vseg.iter().find(|v| v.0 + 50 >= tx.b0 && v.0 < tx.b1) {
            let mut m = SpeechMeter::new(c.fe.voice_rate());
            let mut ev = SpeechEvidence::default();
            m.analyse(&seg.1, &mut ev);
            r.speech = Some(ev.stats());
        }
        r.tonal = tonal_segments(frames, t0 + 0.05 + t_start);
        // CTCSS: strongest line 60-260 Hz from 200 ms after key-up.
        let (a, b) = (idx(t0 + 0.2), idx(t1 - 0.1));
        if b > a + (0.3 * sr) as usize {
            let s = &c.sub[a..b];
            if let Some(l) = line_in_band(s, sr, 60.0, 260.0) {
                r.ctcss = Some(l);
                let lo = line_in_band(s, sr, 60.0, l.hz - 3.0);
                let hi = line_in_band(s, sr, l.hz + 3.0, 260.0);
                r.ctcss_second = match (lo, hi) {
                    (Some(a), Some(b)) => Some(if a.amp >= b.amp { a } else { b }),
                    (a, b) => a.or(b),
                };
                if l.snr_db >= 20.0 {
                    let seg = sr as usize;
                    for k in 0..s.len() / seg {
                        if let Some(q) = line_in_band(&s[k * seg..(k + 1) * seg], sr, l.hz - 5.0, l.hz + 5.0) {
                            r.ctcss_seg.push(q.hz);
                        }
                    }
                    tone_edges(&c.sub, sr, t0, t1, l, &mut r);
                }
            }
            // DCS.
            let (bits, rate) = dcs_soft_bits(&c.sub[idx(t0 + 0.1)..b], sr, BIT_RATE);
            r.dcs_rate = rate;
            r.dcs_words = bits.len() as f64 / 23.0;
            let mut counts: BTreeMap<DcsCode, (usize, usize)> = BTreeMap::new();
            let mut w = 0u32;
            for (i, &v) in bits.iter().enumerate() {
                w = (w >> 1) | (((v > 0.0) as u32) << 22);
                if i < 22 {
                    continue;
                }
                if let Some(code) = table.exact(w) {
                    counts.entry(code).or_default().0 += 1;
                } else if let Some((code, _)) = table.nearest(w, 2) {
                    counts.entry(code).or_default().1 += 1;
                }
            }
            let mut v: Vec<(DcsCode, usize, usize)> = counts.into_iter().map(|(k, (e, n))| (k, e, n)).collect();
            v.sort_by_key(|x| std::cmp::Reverse(x.1 * 4 + x.2));
            v.truncate(4);
            r.dcs = v;
        }
        reps.push(r);
    }
    ChanReport { freq: vfo, floor_db: floor, own_floor_db: own, txs: reps }
}

/// Onset and end of the tone (200 ms Goertzel windows, step 20 ms) and a
/// phase reversal in the last 600 ms (50 ms windows).
fn tone_edges(sub: &[f32], sr: f64, t0: f64, t1: f64, l: Line, r: &mut TxReport) {
    let win = (0.2 * sr) as usize;
    let step = (0.02 * sr) as usize;
    let at = |t: f64| (t * sr).round().max(0.0) as usize;
    let mut k = at((t0 - 0.1).max(0.0));
    let lim = at(t0 + 3.0).min(at(t1));
    while k + win <= lim.min(sub.len()) {
        if goertzel_amp(&sub[k..k + win], sr, l.hz) > 0.5 * l.amp {
            r.onset_ms = Some(((k + win) as f64 / sr - t0) * 1e3);
            break;
        }
        k += step;
    }
    let mut k = at(t1 + 0.3).min(sub.len());
    let lo = at(t1 - 3.0).max(at(t0));
    while k >= lo + win {
        if goertzel_amp(&sub[k - win..k], sr, l.hz) > 0.5 * l.amp {
            r.tail_ms = Some(((k - win / 2) as f64 / sr - t1) * 1e3);
            break;
        }
        k -= step;
    }
    // Phase of 50 ms windows over the last 600 ms, against the tone's own
    // frequency: a jump > 90 degrees between neighbours is a reversal.
    let w = (0.05 * sr) as usize;
    let mut k = at(t1 - 0.6).max(at(t0));
    let mut prev: Option<f64> = None;
    let mut best: Option<(f64, f64)> = None;
    while k + w <= at(t1).min(sub.len()) {
        let x = &sub[k..k + w];
        let m = x.iter().map(|&v| v as f64).sum::<f64>() / w as f64;
        let (mut re, mut im) = (0.0, 0.0);
        for (i, &v) in x.iter().enumerate() {
            let a = 2.0 * std::f64::consts::PI * l.hz * (k + i) as f64 / sr;
            re += (v as f64 - m) * a.cos();
            im -= (v as f64 - m) * a.sin();
        }
        let ph = im.atan2(re);
        if let Some(p) = prev {
            let mut d = (ph - p).to_degrees();
            while d > 180.0 {
                d -= 360.0;
            }
            while d < -180.0 {
                d += 360.0;
            }
            if d.abs() > 90.0 && best.is_none_or(|(bd, _)| d.abs() > bd.abs()) {
                best = Some((d, (k as f64 / sr - t1) * 1e3));
            }
        }
        prev = Some(ph);
        k += w;
    }
    r.phase_jump = best;
}

/// Tonal segments: runs of frames with one dominant line (share >= 0.6) or
/// two (shares >= 0.15 each, together >= 0.75), frequencies stable within
/// 30 Hz, at least 4 frames (~50 ms).
fn tonal_segments(frames: &[ToneFrame], t_first: f64) -> Vec<String> {
    #[derive(PartialEq, Clone, Copy)]
    enum K {
        None,
        One(f32),
        Two(f32, f32),
    }
    let kind = |f: &ToneFrame| -> K {
        if f.s1 >= 0.6 && f.a1 > 50.0 {
            K::One(f.f1)
        } else if f.s2 >= 0.15 && f.s1 + f.s2 >= 0.75 && f.a2 > 30.0 {
            K::Two(f.f1.min(f.f2), f.f1.max(f.f2))
        } else {
            K::None
        }
    };
    let same = |a: K, b: K| match (a, b) {
        (K::One(x), K::One(y)) => (x - y).abs() < 30.0,
        (K::Two(x1, x2), K::Two(y1, y2)) => (x1 - y1).abs() < 30.0 && (x2 - y2).abs() < 30.0,
        _ => false,
    };
    let mut out = Vec::new();
    let mut i = 0;
    let mut last_end: Option<f64> = None;
    while i < frames.len() {
        let k = kind(&frames[i]);
        if k == K::None {
            i += 1;
            continue;
        }
        let mut j = i + 1;
        while j < frames.len() && same(k, kind(&frames[j])) {
            j += 1;
        }
        if j - i >= 4 {
            let seg = &frames[i..j];
            let med = |g: &dyn Fn(&ToneFrame) -> f32| -> f32 {
                let mut v: Vec<f32> = seg.iter().map(g).collect();
                v.sort_by(|a, b| a.total_cmp(b));
                v[v.len() / 2]
            };
            let t = t_first + i as f64 * FRAME_HOP_S;
            let dur = ((j - i) as f64 * FRAME_HOP_S + 0.010) * 1e3;
            let gap = last_end.map(|e| format!(" (pause {:.0} ms)", (t - e) * 1e3)).unwrap_or_default();
            let text = match k {
                K::One(_) => {
                    let f = med(&|f| f.f1);
                    let a = med(&|f| f.a1);
                    let lab = if (f - TONE_BURST_HZ).abs() < 25.0 { " = 1750 Hz" } else { "" };
                    format!("{:.2}s tone {:.0} Hz {:.0} ms amplitude {:.0} Hz{lab}{gap}", t, f, dur, a)
                }
                K::Two(..) => {
                    let lo = med(&|f| f.f1.min(f.f2));
                    let hi = med(&|f| f.f1.max(f.f2));
                    let key = dtmf_key(lo, hi).map(|c| format!(" = DTMF '{c}'")).unwrap_or_default();
                    format!("{:.2}s two tones {:.0}+{:.0} Hz {:.0} ms{key}{gap}", t, lo, hi, dur)
                }
                K::None => unreachable!(),
            };
            out.push(text);
            last_end = Some(t + dur / 1e3);
        }
        i = j;
    }
    out
}

fn dtmf_key(lo: f32, hi: f32) -> Option<char> {
    let r = DTMF_ROWS.iter().position(|&f| (lo - f).abs() / f < 0.025)?;
    let c = DTMF_COLS.iter().position(|&f| (hi - f).abs() / f < 0.025)?;
    Some(DTMF_KEYS[r][c])
}

fn print_chan(rep: &ChanReport, detail: bool) {
    let n = rep.txs.len();
    let total: f64 = rep.txs.iter().map(|t| t.dur).sum();
    let mut offs: Vec<f32> = rep.txs.iter().filter(|t| t.dur > 0.5).map(|t| t.offset_hz as f32).collect();
    if offs.is_empty() {
        offs = rep.txs.iter().map(|t| t.offset_hz as f32).collect();
    }
    let off = percentile(&offs, 0.5);
    let f = rep.freq + if off.is_finite() { off as f64 } else { 0.0 };
    println!(
        "\n== channel {:.5} MHz (measured carrier {:.5} MHz, board; about {:.5} MHz removing 7 ppm): {} transmissions, {:.1} s in all, floor {:.1} dBFS (of the channel {:.1})",
        rep.freq / 1e6,
        f / 1e6,
        f * (1.0 - 7e-6) / 1e6,
        n,
        total,
        rep.floor_db,
        rep.own_floor_db
    );
    // Consensus.
    let mut tones: BTreeMap<String, (usize, Vec<f64>, Vec<f64>)> = BTreeMap::new();
    let mut dcs: BTreeMap<String, usize> = BTreeMap::new();
    let mut eligible = 0;
    for t in &rep.txs {
        if t.dur < 0.6 {
            continue;
        }
        eligible += 1;
        if let Some(l) = t.ctcss.filter(|l| l.snr_db >= 20.0) {
            let (c, _) = nearest_ctcss(l.hz as f32);
            let e = tones.entry(format!("{:.1}", c.hz)).or_default();
            e.0 += 1;
            e.1.push(l.hz);
            e.2.push(l.amp);
        }
        if let Some((code, e, nn)) = t.dcs.first() {
            let share = (*e + *nn) as f64 / t.dcs_words.max(1.0);
            if share >= 0.3 {
                *dcs.entry(code.label()).or_default() += 1;
            }
        }
    }
    println!("  transmissions of at least 0.6 s: {eligible}");
    for (k, (cnt, fs, amps)) in &tones {
        let m = fs.iter().sum::<f64>() / fs.len() as f64;
        let (lo, hi) = fs.iter().fold((f64::MAX, f64::MIN), |(a, b), &v| (a.min(v), b.max(v)));
        let am = amps.iter().sum::<f64>() / amps.len() as f64;
        println!("  CTCSS {k} Hz in {cnt} of {eligible}: measured {m:.2} Hz (from {lo:.2} to {hi:.2}), mean amplitude {am:.0} Hz of deviation");
    }
    for (k, cnt) in &dcs {
        println!("  DCS {k} in {cnt} of {eligible} (valid words >= 30%)");
    }
    if tones.is_empty() && dcs.is_empty() {
        println!("  no subaudio tone (CTCSS: no line >= 20 dB; DCS: no code with >= 30% of words)");
    }
    if !detail {
        return;
    }
    for t in &rep.txs {
        let ct = match t.ctcss {
            Some(l) => {
                let (c, d) = nearest_ctcss(l.hz as f32);
                let seg = if t.ctcss_seg.len() >= 2 {
                    let m = t.ctcss_seg.iter().sum::<f64>() / t.ctcss_seg.len() as f64;
                    let sd = (t.ctcss_seg.iter().map(|v| (v - m).powi(2)).sum::<f64>() / t.ctcss_seg.len() as f64).sqrt();
                    format!(", per second {:.2}+-{:.2} Hz over {}", m, sd, t.ctcss_seg.len())
                } else {
                    String::new()
                };
                format!("line {:.2} Hz ({:.1}{:+.2}) {:.0} Hz dev, {:.0} dB{seg}", l.hz, c.hz, d, l.amp, l.snr_db)
            }
            None => "-".into(),
        };
        let edges = format!(
            "{}{}{}",
            t.onset_ms.map(|v| format!(" tone start +{v:.0} ms")).unwrap_or_default(),
            t.tail_ms.map(|v| format!(" tone end {v:+.0} ms")).unwrap_or_default(),
            t.phase_jump.map(|(d, at)| format!(" phase jump {d:+.0} degrees at {at:+.0} ms")).unwrap_or_default()
        );
        let dcs = t
            .dcs
            .iter()
            .map(|(c, e, n)| format!("{} {}+{}", c.label(), e, n))
            .collect::<Vec<_>>()
            .join(", ");
        println!(
            "  {:8.2}s {:6.2}s {:5.1}dB off {:+6.0}Hz voice rms {:4.0}Hz cv {:.2} pow cv {:.2} symbol line {} | speech {} | CTCSS {ct}{edges} | DCS over {:.0} words ({:.2} bit/s): {}",
            t.t0,
            t.dur,
            t.level_db,
            t.offset_hz,
            t.voice_rms,
            t.voice_cv,
            t.power_cv,
            t.sym.map(|(f, d)| format!("{f:.0} Hz {d:.0} dB")).unwrap_or("-".into()),
            speech_text(t.speech),
            t.dcs_words,
            t.dcs_rate,
            if dcs.is_empty() { "-".into() } else { dcs }
        );
        println!(
            "#tx;{:.5};{:.2};{:.2};{:.1};{:.0};{:.0};{:.2};{:.2};{:.0};{:.1};{};{};{};{};{};{};{}",
            f / 1e6,
            t.t0,
            t.dur,
            t.level_db,
            t.offset_hz,
            t.voice_rms,
            t.voice_cv,
            t.power_cv,
            t.sym.map(|v| v.0).unwrap_or(0.0),
            t.sym.map(|v| v.1).unwrap_or(0.0),
            t.speech.map(|s| format!("{};{:.2};{:.1};{:.1}", s.speech as u8, s.voiced_fraction, s.pitch_sd_hz, s.energy_spread_db)).unwrap_or(";;;".into()),
            t.ctcss.map(|l| format!("{:.2};{:.0};{:.0}", l.hz, l.amp, l.snr_db)).unwrap_or(";;".into()),
            t.dcs.first().map(|(c, e, n)| format!("{};{:.2}", c.label(), (*e + *n) as f64 / t.dcs_words.max(1.0))).unwrap_or(";".into()),
            t.ctcss_second.map(|l| format!("{:.2};{:.0}", l.hz, l.amp)).unwrap_or(";".into()),
            t.onset_ms.map(|v| format!("{v:.0}")).unwrap_or_default(),
            t.tail_ms.map(|v| format!("{v:.0}")).unwrap_or_default(),
            t.phase_jump.map(|(d, at)| format!("{d:.0}@{at:.0}")).unwrap_or_default()
        );
        for s in &t.tonal {
            println!("             {s}");
        }
    }
}

fn speech_text(s: Option<SpeechStats>) -> String {
    match s {
        Some(s) => format!(
            "{} ({:.1} s, voiced {:.0}%, pitch sd {:.0} Hz, dynamics {:.0} dB)",
            if s.speech { "si" } else { "no" },
            s.seconds,
            s.voiced_fraction * 100.0,
            s.pitch_sd_hz,
            s.energy_spread_db
        ),
        None => "-".into(),
    }
}

fn run_vfo(o: &Opts) -> Result<(), String> {
    let rec = open_rec(o.iq.as_ref().expect("checked"))?;
    let vfo = o.vfo_hz.expect("checked");
    if (vfo - rec.centre).abs() > 0.45 * rec.rate {
        return Err(format!("{:.4} MHz is outside the recording", vfo / 1e6));
    }
    println!("from {}: {:.5} MHz (centre {:.4} MHz, {:.1} MS/s)", rec.path.display(), vfo / 1e6, rec.centre / 1e6, rec.rate / 1e6);
    let gfloor = spectrum_pass(&rec, o)?.global_floor(&rec);
    let t0 = Instant::now();
    let (chans, seconds, cpu) = run_chains(&rec, o.start, o.seconds, &[vfo - rec.centre], 1, gfloor + CHAIN_FLOOR_FROM_WINDOW_DB + TX_ON_DB)?;
    let wall = t0.elapsed().as_secs_f64();
    let c = &chans[0];
    println!(
        "channel at {:.0} Hz, discriminator at {:.0} Hz, voice branch {:.1} Hz, subaudio branch {:.2} Hz",
        c.ddc.output_rate(),
        c.fe.discriminator_rate(),
        c.fe.voice_rate(),
        c.fe.sub_rate()
    );
    let table = DcsTable::new();
    let ta = Instant::now();
    let rep = analyse_chan(c, vfo, o.start, &table, gfloor + CHAIN_FLOOR_FROM_WINDOW_DB);
    print_chan(&rep, o.analyse);
    println!(
        "\ntime: {:.1} s of signal in {:.1} s; thread CPU {:.2} s; DDC {:.3}% of a core, discriminator and branches {:.3}%, tone frames {:.3}%, analysis afterwards {:.2} s",
        seconds,
        wall,
        cpu,
        100.0 * c.t_ddc / seconds,
        100.0 * c.t_fe / seconds,
        100.0 * c.t_frames / seconds,
        ta.elapsed().as_secs_f64()
    );
    Ok(())
}

// ------------------------------------------------------------------ survey

const SLOT_HZ: f64 = 3_125.0;
const WINDOW_SLOTS: usize = 4;
const FRAME_S: f64 = 0.05;

/// Pass 1: power per 3.125 kHz slot every 50 ms (dB, 4 FFTs averaged).
struct SlotPower {
    mat: Vec<Vec<f32>>,
    nslots: usize,
}

impl SlotPower {
    fn window_centre(&self, rec: &Rec, j: usize) -> f64 {
        (j as f64 + WINDOW_SLOTS as f64 / 2.0) * SLOT_HZ - rec.rate / 2.0
    }

    /// Power of the 12.5 kHz window starting at slot `j`, per frame, dB.
    fn window(&self, j: usize) -> Vec<f32> {
        self.mat
            .iter()
            .map(|r| {
                let s: f64 = r[j..j + WINDOW_SLOTS].iter().map(|&v| 10f64.powf(v as f64 / 10.0)).sum();
                (10.0 * s.max(1e-30).log10()) as f32
            })
            .collect()
    }

    /// Noise floor of a 12.5 kHz window: the median over all windows of
    /// their 20th percentile in time (most windows are empty most of the
    /// time; a window busy all the time cannot measure its own floor).
    fn global_floor(&self, rec: &Rec) -> f32 {
        let f: Vec<f32> = (0..self.nslots.saturating_sub(WINDOW_SLOTS))
            .filter(|&j| self.window_centre(rec, j).abs() <= 0.44 * rec.rate)
            .map(|j| percentile(&self.window(j), 0.2))
            .collect();
        percentile(&f, 0.5)
    }
}

fn spectrum_pass(rec: &Rec, o: &Opts) -> Result<SlotPower, String> {
    let n = ((rec.rate / 500.0) as usize).next_power_of_two();
    let df = rec.rate / n as f64;
    let mut sp = Spectrum::new(n, Window::BlackmanHarris);
    let nslots = (rec.rate / SLOT_HZ).floor() as usize;
    let mut slots_of_bin = vec![usize::MAX; n];
    for (b, s) in slots_of_bin.iter_mut().enumerate() {
        let f = (b as f64 - (n / 2) as f64) * df;
        if f.abs() <= 0.45 * rec.rate {
            *s = (((f + rec.rate / 2.0) / SLOT_HZ).floor() as usize).min(nslots - 1);
        }
    }
    let frame_bytes = ((FRAME_S * rec.rate) as usize) * 2;
    let mut mat: Vec<Vec<f32>> = Vec::new();
    let mut out = Vec::new();
    let t0 = Instant::now();
    let mut lin = vec![0f64; nslots];
    let mut pending: Vec<i8> = Vec::new();
    read_blocks(rec, o.start, o.seconds, 1 << 21, |b| {
        pending.extend_from_slice(b);
        let mut pos = 0;
        while pos + frame_bytes <= pending.len() {
            let fr = &pending[pos..pos + frame_bytes];
            lin.iter_mut().for_each(|v| *v = 0.0);
            let k = 4.min(fr.len() / (2 * n));
            let stride = fr.len() / (2 * n) / k.max(1);
            for j in 0..k {
                let s = j * stride * 2 * n;
                sp.compute(&fr[s..s + 2 * n], &mut out);
                for (bi, &v) in out.iter().enumerate() {
                    let sl = slots_of_bin[bi];
                    if sl != usize::MAX {
                        lin[sl] += 10f64.powf(v as f64 / 10.0);
                    }
                }
            }
            mat.push(lin.iter().map(|&v| (10.0 * (v / k as f64).max(1e-30).log10()) as f32).collect());
            pos += frame_bytes;
        }
        pending.drain(..pos);
    })?;
    println!("step 1: {} frames of {:.0} ms, FFT {} points, {:.1} s", mat.len(), FRAME_S * 1e3, n, t0.elapsed().as_secs_f64());
    Ok(SlotPower { mat, nslots })
}

/// Chain power floor from the window floor of pass 1: the spectrum sums
/// Blackman-Harris bins (noise reads +3.0 dB, ENBW 2.0 bins) over 12.5 kHz,
/// the channel filter has ~16 kHz of noise bandwidth (+1.1 dB).
const CHAIN_FLOOR_FROM_WINDOW_DB: f32 = -1.9;

fn run_survey(o: &Opts) -> Result<(), String> {
    let rec = open_rec(o.iq.as_ref().expect("checked"))?;
    println!("search for channels in {} (centre {:.4} MHz, {:.1} MS/s)", rec.path.display(), rec.centre / 1e6, rec.rate / 1e6);
    let sp = spectrum_pass(&rec, o)?;
    let nslots = sp.nslots;
    let gfloor = sp.global_floor(&rec);
    println!("floor per 12.5 kHz (median of the windows): {gfloor:.1} dB");
    // 12.5 kHz windows.
    struct Win {
        j: usize,
        active: usize,
        runs: usize,
        score: f64,
        peak: f32,
    }
    let mut wins = Vec::new();
    for j in 0..nslots.saturating_sub(WINDOW_SLOTS) {
        let fc = sp.window_centre(&rec, j);
        if fc.abs() > 0.44 * rec.rate {
            continue;
        }
        let p = sp.window(j);
        let floor = percentile(&p, 0.2).min(gfloor);
        let thr = floor + o.min_db as f32;
        let (mut active, mut runs, mut score, mut peak, mut run) = (0, 0, 0.0, 0f32, 0);
        for &v in &p {
            if v > thr {
                run += 1;
            } else {
                if run >= 3 {
                    runs += 1;
                }
                run = 0;
            }
            if v > thr {
                active += 1;
                score += (v - floor) as f64;
                peak = peak.max(v - floor);
            }
        }
        if run >= 3 {
            runs += 1;
        }
        wins.push(Win { j, active, runs, score, peak });
    }
    // Candidates: >= 0.5 s active in runs, local maxima of the score within +-3 slots.
    let mut cands = Vec::new();
    for w in &wins {
        if w.runs == 0 || (w.active as f64) * FRAME_S < 0.5 {
            continue;
        }
        let better = wins.iter().any(|v| v.j != w.j && v.j.abs_diff(w.j) <= 3 && (v.score > w.score || (v.score == w.score && v.j < w.j)));
        if !better {
            cands.push(w);
        }
    }
    println!("12.5 kHz windows with activity (threshold floor + {:.0} dB): {}", o.min_db, cands.len());
    let mut offsets = Vec::new();
    for w in &cands {
        let fc = (w.j as f64 + WINDOW_SLOTS as f64 / 2.0) * SLOT_HZ - rec.rate / 2.0;
        let mirror = cands.iter().any(|v| {
            let fv = (v.j as f64 + WINDOW_SLOTS as f64 / 2.0) * SLOT_HZ - rec.rate / 2.0;
            (fv + fc).abs() < 4_000.0 && v.score > 10.0 * w.score
        });
        println!(
            "  {:.5} MHz: active {:.1} s in {} stretches, peak {:.1} dB over the floor{}{}",
            (rec.centre + fc) / 1e6,
            w.active as f64 * FRAME_S,
            w.runs,
            w.peak,
            if fc.abs() < 8_000.0 { " (near the centre: DC spike?)" } else { "" },
            if mirror { " (maybe the image of a strong signal)" } else { "" }
        );
        offsets.push(fc);
    }
    if offsets.is_empty() {
        return Ok(());
    }
    let t1 = Instant::now();
    let (chans, seconds, cpu) = run_chains(&rec, o.start, o.seconds, &offsets, o.threads, gfloor + CHAIN_FLOOR_FROM_WINDOW_DB + TX_ON_DB)?;
    println!("step 2: {} channels, {:.1} s of signal in {:.1} s (CPU {:.1} s)", chans.len(), seconds, t1.elapsed().as_secs_f64(), cpu);
    let table = DcsTable::new();
    for c in &chans {
        let rep = analyse_chan(c, rec.centre + c.offset, o.start, &table, gfloor + CHAIN_FLOOR_FROM_WINDOW_DB);
        print_chan(&rep, true);
    }
    Ok(())
}

#[cfg(windows)]
fn thread_cpu_s() -> f64 {
    use windows_sys::Win32::Foundation::FILETIME;
    use windows_sys::Win32::System::Threading::{GetCurrentThread, GetThreadTimes};
    let z = FILETIME { dwLowDateTime: 0, dwHighDateTime: 0 };
    let (mut c, mut e, mut k, mut u) = (z, z, z, z);
    // SAFETY: four valid out pointers to FILETIME; pseudo-handle of this thread.
    let ok = unsafe { GetThreadTimes(GetCurrentThread(), &mut c, &mut e, &mut k, &mut u) };
    if ok == 0 {
        return 0.0;
    }
    let t = |f: FILETIME| ((f.dwHighDateTime as u64) << 32 | f.dwLowDateTime as u64) as f64 * 1e-7;
    t(k) + t(u)
}

#[cfg(not(windows))]
fn thread_cpu_s() -> f64 {
    0.0
}

// ------------------------------------------------------------------ detection (phase 2)

/// Marker of the detectors proven on synthetic signals only.
const SYNTH_ONLY: &str = "not proven on real signals";

struct DetChan {
    offset: f64,
    ddc: Ddc,
    det: ToneDetector,
    x: Vec<Complex32>,
    events: Vec<ToneEvent>,
    power: Vec<f32>,
    t_det: f64,
}

impl DetChan {
    fn new(rate: f64, offset: f64) -> Self {
        let ddc = Ddc::new(rate, NFM_TARGET_RATE, offset);
        let det = ToneDetector::new(ddc.output_rate());
        DetChan { offset, ddc, det, x: Vec::new(), events: Vec::new(), power: Vec::new(), t_det: 0.0 }
    }

    fn feed(&mut self, iq: &[i8]) {
        self.x.clear();
        self.ddc.process(iq, &mut self.x);
        let t0 = thread_cpu_s();
        self.det.process(&self.x, &mut self.events);
        self.t_det += thread_cpu_s() - t0;
        self.power.extend_from_slice(&self.det.last_samples().power);
    }
}

fn run_detectors(rec: &Rec, start: f64, seconds: Option<f64>, offsets: &[f64], threads: usize) -> Result<(Vec<DetChan>, f64), String> {
    let nt = threads.min(offsets.len()).max(1);
    let mut groups: Vec<Vec<DetChan>> = (0..nt).map(|_| Vec::new()).collect();
    for (i, &off) in offsets.iter().enumerate() {
        groups[i % nt].push(DetChan::new(rec.rate, off));
    }
    let mut senders = Vec::new();
    let mut handles = Vec::new();
    for mut g in groups {
        let (tx, rx) = sync_channel::<Arc<Vec<i8>>>(4);
        senders.push(tx);
        handles.push(std::thread::spawn(move || {
            while let Ok(b) = rx.recv() {
                for c in g.iter_mut() {
                    c.feed(&b);
                }
            }
            for c in g.iter_mut() {
                let t0 = thread_cpu_s();
                c.det.finish(&mut c.events);
                c.t_det += thread_cpu_s() - t0;
            }
            g
        }));
    }
    let done = read_blocks(rec, start, seconds, 1 << 21, |b| {
        let a = Arc::new(b.to_vec());
        for s in &senders {
            let _ = s.send(a.clone());
        }
    })?;
    drop(senders);
    let mut chans = Vec::new();
    for h in handles {
        chans.extend(h.join().map_err(|_| "thread failed".to_string())?);
    }
    chans.sort_by(|a, b| a.offset.total_cmp(&b.offset));
    Ok((chans, done as f64 / 2.0 / rec.rate))
}

/// Human line and machine line (`#ev;MHz;tipo;inizio;fine;identità;misura;altro`)
/// of an event; `t0` is added to the times.
pub(crate) fn event_lines(e: &ToneEvent, mhz: f64, t0: f64) -> (String, String) {
    let mark = if e.synthetic_only() { format!(" [{SYNTH_ONLY}]") } else { String::new() };
    match e {
        ToneEvent::Ctcss(c) => {
            let nom = CTCSS[c.tone].hz;
            (
                format!(
                    "CTCSS {:.1} Hz (measured {:.2} Hz, {:.0} Hz of deviation, line {:.0} dB) from {:.2} to {:.2} s, recognised at {:.2} s{}{}",
                    nom,
                    c.measured_hz,
                    c.amp_hz,
                    c.snr_db,
                    c.start_s + t0,
                    c.end_s + t0,
                    c.detected_s + t0,
                    if c.reverse_burst { ", closed by phase reversal" } else { "" },
                    mark
                ),
                format!("#ev;{mhz:.5};CTCSS;{:.3};{:.3};{nom:.1};{:.2};{:.3};{:.0};{}", c.start_s + t0, c.end_s + t0, c.measured_hz, c.detected_s + t0, c.amp_hz, c.reverse_burst as u8),
            )
        }
        ToneEvent::Dcs(d) => (
            format!(
                "DCS {} from {:.2} to {:.2} s ({} words{}){}",
                d.class.label(),
                d.start_s + t0,
                d.end_s + t0,
                d.words,
                if d.turn_off { ", turn-off code 134.4 Hz" } else { "" },
                mark
            ),
            format!("#ev;{mhz:.5};DCS;{:.3};{:.3};{};{};{:.3};{};{}", d.start_s + t0, d.end_s + t0, d.class.label(), d.words, d.detected_s + t0, d.turn_off as u8, d.class.names.iter().map(|c| c.label()).collect::<Vec<_>>().join("/")),
        ),
        ToneEvent::Voice(VoiceEvent::Selcall(s)) => {
            let tones = s.tones_hz.iter().map(|f| format!("{f:.0}")).collect::<Vec<_>>().join(" ");
            (
                format!(
                    "5-tone {} \"{}\" (received {}, tones {} Hz, measured period {:.0} ms, {:.0} Hz of deviation) from {:.3} to {:.3} s{}",
                    s.standard.name(),
                    s.digits,
                    s.raw,
                    tones,
                    s.period_ms,
                    s.amp_hz,
                    s.start_s + t0,
                    s.end_s + t0,
                    mark
                ),
                format!("#ev;{mhz:.5};5TONE;{:.3};{:.3};{}:{};{};{:.1};{}", s.start_s + t0, s.end_s + t0, s.standard.name(), s.digits, tones, s.period_ms, s.raw),
            )
        }
        ToneEvent::Voice(VoiceEvent::Dtmf(d)) => (
            format!("DTMF \"{}\" from {:.3} to {:.3} s{}", d.digits, d.start_s + t0, d.end_s + t0, mark),
            format!("#ev;{mhz:.5};DTMF;{:.3};{:.3};{};;", d.start_s + t0, d.end_s + t0, d.digits),
        ),
        ToneEvent::Voice(VoiceEvent::Burst(b)) => (
            format!("tone 1750 Hz (measured {:.1} Hz, {:.0} Hz of deviation) from {:.3} to {:.3} s{}", b.measured_hz, b.amp_hz, b.start_s + t0, b.end_s + t0, mark),
            format!("#ev;{mhz:.5};1750;{:.3};{:.3};1750;{:.1};{:.0}", b.start_s + t0, b.end_s + t0, b.measured_hz, b.amp_hz),
        ),
    }
}

fn run_detect(o: &Opts) -> Result<(), String> {
    let rec = open_rec(o.iq.as_ref().expect("checked"))?;
    println!("detectors on {} (centre {:.4} MHz, {:.1} MS/s), {} channels", rec.path.display(), rec.centre / 1e6, rec.rate / 1e6, o.vfos.len());
    for &v in &o.vfos {
        if (v - rec.centre).abs() > 0.45 * rec.rate {
            return Err(format!("{:.4} MHz is outside the recording", v / 1e6));
        }
    }
    let offsets: Vec<f64> = o.vfos.iter().map(|v| v - rec.centre).collect();
    let t0 = Instant::now();
    let (chans, seconds) = run_detectors(&rec, o.start, o.seconds, &offsets, o.threads)?;
    let mut tot_det = 0.0;
    for c in &chans {
        let mhz = (rec.centre + c.offset) / 1e6;
        let txs = segment(&c.power.iter().map(|&p| db(p)).collect::<Vec<_>>(), db(percentile(&c.power, 0.1)));
        println!("\n== channel {:.5} MHz: {} events, {} transmissions", mhz, c.events.len(), txs.len());
        for t in &txs {
            println!("#tx;{mhz:.5};{:.2};{:.2}", o.start + t.b0 as f64 * POWER_BLOCK_S, (t.b1 - t.b0) as f64 * POWER_BLOCK_S);
        }
        let mut ev: Vec<&ToneEvent> = c.events.iter().collect();
        ev.sort_by(|a, b| a.start_s().total_cmp(&b.start_s()));
        for e in ev {
            let (h, m) = event_lines(e, mhz, o.start);
            println!("  {h}");
            println!("{m}");
        }
        tot_det += c.t_det;
    }
    println!(
        "\ntime: {:.1} s of signal, {} channels, in {:.1} s; detectors (without DDC) {:.3}% of a core per channel",
        seconds,
        chans.len(),
        t0.elapsed().as_secs_f64(),
        100.0 * tot_det / seconds / chans.len().max(1) as f64
    );
    Ok(())
}

// ------------------------------------------------------------------ synthetic table

/// Channel rate of the synthetic trials (the receiver's NFM channel rate).
const SYNTH_RATE: f64 = 50_000.0;
const SYNTH_SNR_DB: f64 = 12.0;

#[derive(Clone)]
enum Expect {
    Ctcss(usize),
    Dcs(DcsCode),
    Dtmf(String),
    Selcall(SelcallStandard, String),
    Burst,
    Nothing,
}

#[derive(Clone)]
struct Row {
    name: String,
    trials: usize,
    make: Maker,
    arg: RowArg,
}

#[derive(Clone)]
struct RowArg {
    tone: usize,
    code: u16,
    inverted: bool,
    standard: SelcallStandard,
    dur: f64,
}

type Tx_ = etere_dsp::tones::synth::Tx;
/// Builds one synthetic transmission of a row.
type Maker = fn(&RowArg, &mut Rng) -> (Tx_, Vec<Part>, Expect);

fn base_tx(rng: &mut Rng, carrier_s: f64) -> Tx_ {
    let mut t = Tx_::new(SYNTH_RATE, carrier_s);
    t.snr_db = Some(SYNTH_SNR_DB);
    t.offset_hz = (rng.uniform() * 2.0 - 1.0) * 1500.0;
    t.seed = rng.next_u64();
    t
}

fn mk_ctcss(a: &RowArg, rng: &mut Rng) -> (Tx_, Vec<Part>, Expect) {
    let rev = if rng.uniform() < 0.5 { 0.15 } else { 0.0 };
    (base_tx(rng, 2.0), vec![Part::Ctcss { hz: CTCSS[a.tone].hz as f64, dev: 200.0, reverse_s: rev }, Part::Speech { peak_dev: 2500.0 }], Expect::Ctcss(a.tone))
}

fn mk_dcs(a: &RowArg, rng: &mut Rng) -> (Tx_, Vec<Part>, Expect) {
    let off = if rng.uniform() < 0.5 { 0.2 } else { 0.0 };
    (base_tx(rng, 2.5), vec![Part::Dcs { code: a.code, inverted: a.inverted, dev: 600.0, turn_off_s: off }, Part::Speech { peak_dev: 2500.0 }], Expect::Dcs(DcsCode { code: a.code, inverted: a.inverted }))
}

fn mk_dtmf(_: &RowArg, rng: &mut Rng) -> (Tx_, Vec<Part>, Expect) {
    let mut keys: Vec<char> = DTMF_KEYS.iter().flatten().copied().collect();
    for i in (1..keys.len()).rev() {
        let j = (rng.next_u64() % (i as u64 + 1)) as usize;
        keys.swap(i, j);
    }
    let s: String = keys.into_iter().collect();
    (base_tx(rng, 2.0), vec![Part::Dtmf { keys: s.clone(), start_s: 0.2, on_s: 0.05, off_s: 0.05, dev: 1000.0 }], Expect::Dtmf(s))
}

fn mk_selcall(a: &RowArg, rng: &mut Rng) -> (Tx_, Vec<Part>, Expect) {
    // Five random digits with at least one digit repeated in a row.
    let mut d: Vec<u8> = (0..5).map(|_| (rng.next_u64() % 10) as u8).collect();
    let k = 1 + (rng.next_u64() % 4) as usize;
    d[k] = d[k - 1];
    let digits: String = d.iter().map(|&v| (b'0' + v) as char).collect();
    let mut raw = String::new();
    for (i, &v) in d.iter().enumerate() {
        raw.push(if i > 0 && d[i - 1] == v && !raw.ends_with('E') { 'E' } else { (b'0' + v) as char });
    }
    let p = a.standard.period_ms() as f64 / 1000.0;
    (base_tx(rng, 0.5 + 5.0 * p + 0.4), vec![Part::Selcall { standard: a.standard, symbols: raw, start_s: 0.25, period_s: p, dev: 1500.0 }], Expect::Selcall(a.standard, digits))
}

fn mk_burst(a: &RowArg, rng: &mut Rng) -> (Tx_, Vec<Part>, Expect) {
    (base_tx(rng, a.dur + 0.7), vec![Part::Tone { hz: 1750.0, start_s: 0.25, dur_s: a.dur, dev: 2500.0 }], Expect::Burst)
}

fn mk_comb(_: &RowArg, rng: &mut Rng) -> (Tx_, Vec<Part>, Expect) {
    let ks: Vec<u32> = (4..=15).filter(|_| rng.uniform() < 0.6).collect();
    let dev = 80.0 + 150.0 * rng.uniform();
    (base_tx(rng, 3.0), vec![Part::Comb { base: 50.0 / 3.0, ks, dev }], Expect::Nothing)
}

fn mk_noise(_: &RowArg, rng: &mut Rng) -> (Tx_, Vec<Part>, Expect) {
    let mut t = base_tx(rng, 0.0);
    t.lead_s = 120.0;
    t.tail_s = 0.0;
    (t, Vec::new(), Expect::Nothing)
}

/// Result of one row: (right, wrong identity, other events, extra right
/// events beyond the first, turn-off codes seen).
#[derive(Default, Clone, Copy)]
struct Tally {
    right: usize,
    wrong: usize,
    other: usize,
    dup: usize,
    turn_off: usize,
}

fn judge(ev: &[ToneEvent], exp: &Expect, dcs_class: &dyn Fn(DcsCode) -> bool) -> Tally {
    let mut t = Tally::default();
    let mut right = 0usize;
    for e in ev {
        let (same_type, ok) = match (exp, e) {
            (Expect::Ctcss(i), ToneEvent::Ctcss(c)) => (true, c.tone == *i),
            (Expect::Dcs(_), ToneEvent::Dcs(d)) => {
                if d.turn_off {
                    t.turn_off += 1;
                }
                (true, d.class.names.iter().any(|&c| dcs_class(c)))
            }
            (Expect::Dtmf(s), ToneEvent::Voice(VoiceEvent::Dtmf(d))) => {
                // A string with keys missing is a miss, not a wrong identity.
                let mut it = s.chars();
                let sub = d.digits.chars().all(|c| it.any(|x| x == c));
                if d.digits == *s {
                    (true, true)
                } else if sub {
                    (false, false)
                } else {
                    (true, false)
                }
            }
            (Expect::Selcall(st, s), ToneEvent::Voice(VoiceEvent::Selcall(c))) => (true, c.standard == *st && c.digits == *s),
            (Expect::Burst, ToneEvent::Voice(VoiceEvent::Burst(_))) => (true, true),
            _ => (false, false),
        };
        if ok {
            right += 1;
        } else if same_type {
            t.wrong += 1;
        } else if !matches!((exp, e), (Expect::Dtmf(_), ToneEvent::Voice(VoiceEvent::Dtmf(_)))) {
            t.other += 1;
        }
    }
    t.right = (right > 0) as usize;
    t.dup = right.saturating_sub(1);
    t
}

fn synth_rows(trials: usize) -> Vec<Row> {
    let base = RowArg { tone: 0, code: 0, inverted: false, standard: SelcallStandard::Eea, dur: 0.0 };
    let mut rows = Vec::new();
    for (i, t) in CTCSS.iter().enumerate() {
        rows.push(Row { name: format!("CTCSS {:.1}", t.hz), trials, make: mk_ctcss, arg: RowArg { tone: i, ..base.clone() } });
    }
    // 24 codes across the table (every fourth of the 83 standard ones, and
    // a few of the others).
    let mut codes: Vec<u16> = DCS_STANDARD.iter().step_by(4).copied().collect();
    codes.extend(DCS_CODES.iter().filter(|c| !DCS_STANDARD.contains(c)).take(3));
    for &c in &codes {
        for inv in [false, true] {
            rows.push(Row { name: format!("DCS {:03o}{}", c, if inv { "I" } else { "N" }), trials, make: mk_dcs, arg: RowArg { code: c, inverted: inv, ..base.clone() } });
        }
    }
    rows.push(Row { name: "DTMF 16 keys".into(), trials, make: mk_dtmf, arg: base.clone() });
    for s in [SelcallStandard::Eea, SelcallStandard::Ccir1, SelcallStandard::Zvei1] {
        rows.push(Row { name: format!("5-tone {}", s.name()), trials, make: mk_selcall, arg: RowArg { standard: s, ..base.clone() } });
    }
    for d in [0.3, 1.0] {
        rows.push(Row { name: format!("1750 Hz {:.0} ms", d * 1000.0), trials, make: mk_burst, arg: RowArg { dur: d, ..base.clone() } });
    }
    rows.push(Row { name: "DMR comb 16.667 Hz".into(), trials, make: mk_comb, arg: base.clone() });
    rows.push(Row { name: "noise 120 s".into(), trials: 1, make: mk_noise, arg: base });
    rows
}

fn run_synth(o: &Opts) -> Result<(), String> {
    let rows = synth_rows(o.trials);
    println!(
        "synthetic table: {} rows, {} trials per row, RF S/N {:.0} dB in 12.5 kHz, random carrier offset within +-1.5 kHz, channel at {:.0} Hz",
        rows.len(),
        o.trials,
        SYNTH_SNR_DB,
        SYNTH_RATE
    );
    let dcs = DcsDetector::new(ToneFrontEnd::new(SYNTH_RATE).sub_rate());
    let t0 = Instant::now();
    let results: Vec<Tally> = std::thread::scope(|sc| {
        let jobs: Vec<(usize, usize)> = rows.iter().enumerate().flat_map(|(r, row)| (0..row.trials).map(move |k| (r, k))).collect();
        let jobs = Arc::new(jobs);
        let next = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let mut hs = Vec::new();
        for _ in 0..o.threads {
            let (jobs, next, rows, dcs) = (jobs.clone(), next.clone(), &rows, &dcs);
            hs.push(sc.spawn(move || {
                let mut acc = vec![Tally::default(); rows.len()];
                loop {
                    let j = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    if j >= jobs.len() {
                        break;
                    }
                    let (r, k) = jobs[j];
                    let row = &rows[r];
                    let mut rng = Rng(o.seed ^ ((r as u64) << 32 | k as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1);
                    let (tx, parts, exp) = (row.make)(&row.arg, &mut rng);
                    let x = transmit(&tx, &parts);
                    let mut det = ToneDetector::new(SYNTH_RATE);
                    let mut ev = Vec::new();
                    for c in x.chunks(4096) {
                        det.process(c, &mut ev);
                    }
                    det.finish(&mut ev);
                    let cls = |c: DcsCode| match &exp {
                        Expect::Dcs(want) => dcs.class_of(*want).is_some_and(|k| k.contains(c)),
                        _ => false,
                    };
                    let t = judge(&ev, &exp, &cls);
                    let a = &mut acc[r];
                    a.right += t.right;
                    a.wrong += t.wrong;
                    a.other += t.other;
                    a.dup += t.dup;
                    a.turn_off += t.turn_off;
                }
                acc
            }));
        }
        let mut tot = vec![Tally::default(); rows.len()];
        for h in hs {
            for (a, b) in tot.iter_mut().zip(h.join().expect("thread")) {
                a.right += b.right;
                a.wrong += b.wrong;
                a.other += b.other;
                a.dup += b.dup;
                a.turn_off += b.turn_off;
            }
        }
        tot
    });
    let mut all_ok = true;
    println!("row | trials | detected | % | wrong identities | other events | doubles | result");
    for (row, t) in rows.iter().zip(&results) {
        let nothing = matches!((row.make)(&row.arg, &mut Rng(1)).2, Expect::Nothing);
        let pct = 100.0 * t.right as f64 / row.trials as f64;
        let ok = if nothing { t.right + t.wrong + t.other + t.dup == 0 } else { pct >= 95.0 && t.wrong == 0 && t.other == 0 };
        all_ok &= ok;
        let extra = if row.name.starts_with("DCS") { format!(" (turn-off seen {} times)", t.turn_off) } else { String::new() };
        let mark = if row.name.starts_with("DCS") || row.name.starts_with("DTMF") || row.name.starts_with("1750") { format!(" [{SYNTH_ONLY}]") } else { String::new() };
        println!(
            "{} | {} | {} | {:.1} | {} | {} | {} | {}{}{}",
            row.name,
            row.trials,
            if nothing { t.wrong + t.other + t.right } else { t.right },
            if nothing { 0.0 } else { pct },
            t.wrong,
            t.other,
            t.dup,
            if ok { "OK" } else { "NO" },
            extra,
            mark
        );
        println!("#row;{};{};{};{};{};{};{}", row.name, row.trials, t.right, t.wrong, t.other, t.dup, ok as u8);
    }
    println!("\nRESULT synthetic table: {} ({:.0} s)", if all_ok { "OK" } else { "NO" }, t0.elapsed().as_secs_f64());
    Ok(())
}

// ------------------------------------------------------------------ CPU

/// CPU of the front end and all detectors (no DDC) on 60 s of synthetic
/// 50 kHz channel with every kind of tone, measured with the thread time,
/// `repeats` times.
fn run_cpu(o: &Opts) -> Result<(), String> {
    let mut rng = Rng(o.seed | 1);
    let mut x = Vec::new();
    let a = RowArg { tone: 20, code: 0o023, inverted: false, standard: SelcallStandard::Ccir1, dur: 0.5 };
    let makers: [Maker; 5] = [mk_ctcss, mk_dcs, mk_dtmf, mk_selcall, mk_burst];
    let mut k = 0;
    while (x.len() as f64) < 60.0 * SYNTH_RATE {
        let (tx, parts, _) = makers[k % makers.len()](&a, &mut rng);
        x.extend(transmit(&tx, &parts));
        k += 1;
    }
    let secs = x.len() as f64 / SYNTH_RATE;
    println!("CPU of the detectors (front end and all detectors, without DDC) over {secs:.1} s of synthetic channel at {SYNTH_RATE:.0} Hz, blocks of 4096 samples:");
    for r in 0..3 {
        let mut det = ToneDetector::new(SYNTH_RATE);
        let mut ev = Vec::new();
        let c0 = thread_cpu_s();
        let w0 = Instant::now();
        for c in x.chunks(4096) {
            det.process(c, &mut ev);
        }
        det.finish(&mut ev);
        let cpu = thread_cpu_s() - c0;
        println!("  measurement {}: {:.3}% of a core (thread CPU {:.3} s, real time {:.3} s, {} events)", r + 1, 100.0 * cpu / secs, cpu, w0.elapsed().as_secs_f64(), ev.len());
        println!("#cpu;{};{:.4}", r + 1, 100.0 * cpu / secs);
    }
    Ok(())
}
