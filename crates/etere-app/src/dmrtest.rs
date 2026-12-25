//! `--dmr-test`: DMR decoding of a recording (discriminator WAV or IQ file),
//! one event per line, in Italian.
//!
//! `etere --dmr-test --wav <file> [--wav-scale <Hz>] [--frames] [--wav-out <file>]`
//! `etere --dmr-test --iq-file <file.iq> --vfo <MHz> [--seconds N] [--frames] [--wav-out <file>]`

use etere_dsp::digitext::{self, mode_name};
use etere_dsp::dmr::{self, CallSummary, CsbkKind, Dmr, DmrEvent, DmrFrontEnd, Event, Privacy};
use etere_dsp::{Complex32, Ddc};
use std::collections::BTreeSet;
use std::io::Read;
use std::path::PathBuf;
use std::process::ExitCode;
use std::time::Instant;

struct Opts {
    wav: Option<PathBuf>,
    iq: Option<PathBuf>,
    vfo_hz: Option<f64>,
    seconds: Option<f64>,
    wav_out: Option<PathBuf>,
    frames: bool,
    /// Hz of deviation for a full-scale WAV sample.
    wav_scale: f32,
}

fn parse(args: &[String]) -> Result<Opts, String> {
    let mut o = Opts { wav: None, iq: None, vfo_hz: None, seconds: None, wav_out: None, frames: false, wav_scale: 6_000.0 };
    let mut it = args.iter();
    while let Some(a) = it.next() {
        let mut value = |name: &str| it.next().cloned().ok_or_else(|| format!("{name}: missing value"));
        let num = |v: String, name: &str| v.replace(',', ".").parse::<f64>().map_err(|_| format!("{name}: invalid value"));
        match a.as_str() {
            "--dmr-test" | "--no-log" => {}
            "--wav" => o.wav = Some(PathBuf::from(value("--wav")?)),
            "--iq-file" => o.iq = Some(PathBuf::from(value("--iq-file")?)),
            "--vfo" => o.vfo_hz = Some(num(value("--vfo")?, "--vfo")? * 1e6),
            "--seconds" => o.seconds = Some(num(value("--seconds")?, "--seconds")?),
            "--wav-out" => o.wav_out = Some(PathBuf::from(value("--wav-out")?)),
            "--wav-scale" => o.wav_scale = num(value("--wav-scale")?, "--wav-scale")? as f32,
            "--frames" => o.frames = true,
            other => return Err(format!("invalid option with --dmr-test: {other}")),
        }
    }
    match (&o.wav, &o.iq, o.vfo_hz) {
        (Some(_), None, _) => Ok(o),
        (None, Some(_), Some(_)) => Ok(o),
        (None, Some(_), None) => Err("--dmr-test with --iq-file wants --vfo <MHz>".into()),
        _ => Err("--dmr-test wants --wav <file> or --iq-file <file> --vfo <MHz>".into()),
    }
}

pub fn run(args: &[String]) -> ExitCode {
    let o = match parse(args) {
        Ok(o) => o,
        Err(e) => {
            eprintln!("etere: {e}");
            return ExitCode::from(2);
        }
    };
    let t0 = Instant::now();
    let mut p = Printer::new(o.frames, o.wav_out.is_some());
    let res = if let Some(w) = &o.wav { run_wav(w, &o, &mut p) } else { run_iq(o.iq.as_ref().expect("checked"), &o, &mut p) };
    let duration = match res {
        Ok(d) => d,
        Err(e) => {
            println!("ERROR: {e}");
            return ExitCode::from(2);
        }
    };
    p.summary();
    if let Some(out) = &o.wav_out {
        p.write_audio(out);
    }
    println!("time: {:.2} s of signal decoded in {:.2} s", duration, t0.elapsed().as_secs_f64());
    ExitCode::SUCCESS
}

/// Mono 16-bit (or 32-bit float) PCM WAV: samples scaled to +-1 and rate.
pub(crate) fn read_wav(path: &PathBuf) -> Result<(Vec<f32>, f64), String> {
    let b = std::fs::read(path).map_err(|e| format!("{}: {e}", path.display()))?;
    if b.len() < 12 || &b[0..4] != b"RIFF" || &b[8..12] != b"WAVE" {
        return Err("not a WAV file".into());
    }
    let (mut fmt, mut data) = (None, None);
    let mut i = 12;
    while i + 8 <= b.len() {
        let id = &b[i..i + 4];
        let len = u32::from_le_bytes([b[i + 4], b[i + 5], b[i + 6], b[i + 7]]) as usize;
        let body = &b[i + 8..(i + 8 + len).min(b.len())];
        match id {
            b"fmt " => fmt = Some(body),
            b"data" => data = Some(body),
            _ => {}
        }
        i += 8 + len + (len & 1);
    }
    let (fmt, data) = (fmt.ok_or("WAV without format")?, data.ok_or("WAV without data")?);
    if fmt.len() < 16 {
        return Err("invalid WAV format".into());
    }
    let tag = u16::from_le_bytes([fmt[0], fmt[1]]);
    let ch = u16::from_le_bytes([fmt[2], fmt[3]]) as usize;
    let rate = u32::from_le_bytes([fmt[4], fmt[5], fmt[6], fmt[7]]) as f64;
    let bits = u16::from_le_bytes([fmt[14], fmt[15]]);
    let samples: Vec<f32> = match (tag, bits) {
        (1, 16) => data.chunks_exact(2 * ch).map(|c| i16::from_le_bytes([c[0], c[1]]) as f32 / 32768.0).collect(),
        (3, 32) => data.chunks_exact(4 * ch).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect(),
        _ => return Err(format!("WAV not handled (format {tag}, {bits} bit)")),
    };
    Ok((samples, rate))
}

fn run_wav(path: &PathBuf, o: &Opts, p: &mut Printer) -> Result<f64, String> {
    let (mut s, rate) = read_wav(path)?;
    if let Some(sec) = o.seconds {
        s.truncate((sec * rate) as usize);
    }
    println!("DMR from {}: {:.1} s at {} Hz (full scale = {} Hz of deviation)", path.display(), s.len() as f64 / rate, rate, o.wav_scale);
    for v in &mut s {
        *v *= o.wav_scale;
    }
    let mut d = Dmr::new(rate);
    let mut ev = Vec::new();
    for chunk in s.chunks(8192) {
        d.process(chunk, &mut ev);
        p.events(&mut ev);
    }
    d.finish(&mut ev);
    p.events(&mut ev);
    Ok(s.len() as f64 / rate)
}

fn meta_value(meta: &str, key: &str) -> Option<f64> {
    meta.lines().find_map(|l| l.strip_prefix(key)?.strip_prefix('=')?.trim().parse().ok())
}

fn run_iq(path: &PathBuf, o: &Opts, p: &mut Printer) -> Result<f64, String> {
    let meta_path = path.with_extension("meta");
    let meta = std::fs::read_to_string(&meta_path).map_err(|e| format!("{}: {e}", meta_path.display()))?;
    let centre = meta_value(&meta, "centre_hz").ok_or("metadata without centre_hz")?;
    let rate = meta_value(&meta, "rate").ok_or("metadata without rate")?;
    let vfo = o.vfo_hz.expect("checked");
    if (vfo - centre).abs() > 0.45 * rate {
        return Err(format!("{:.4} MHz is outside the recording (centre {:.4} MHz, {:.1} MS/s)", vfo / 1e6, centre / 1e6, rate / 1e6));
    }
    let mut ddc = Ddc::new(rate, 50_000.0, vfo - centre);
    let mut fe = DmrFrontEnd::new(ddc.output_rate());
    let mut d = Dmr::new(fe.rate());
    println!(
        "DMR from {}: {:.4} MHz (centre {:.4} MHz, {:.1} MS/s, channel at {:.0} Hz)",
        path.display(),
        vfo / 1e6,
        centre / 1e6,
        rate / 1e6,
        fe.rate()
    );
    let mut f = std::fs::File::open(path).map_err(|e| format!("{}: {e}", path.display()))?;
    let limit = o.seconds.map(|s| (s * rate * 2.0) as u64).unwrap_or(u64::MAX);
    let mut buf = vec![0u8; 1 << 20];
    let (mut done, mut x, mut fm, mut ev, mut ib) = (0u64, Vec::<Complex32>::new(), Vec::<f32>::new(), Vec::new(), Vec::<i8>::new());
    while done < limit {
        let want = ((limit - done) as usize).min(buf.len()) & !1;
        let n = f.read(&mut buf[..want]).map_err(|e| e.to_string())?;
        if n == 0 {
            break;
        }
        done += n as u64;
        ib.clear();
        ib.extend(buf[..n].iter().map(|&v| v as i8));
        x.clear();
        ddc.process(&ib, &mut x);
        fm.clear();
        fe.process(&x, &mut fm);
        d.process(&fm, &mut ev);
        p.events(&mut ev);
    }
    d.finish(&mut ev);
    p.events(&mut ev);
    Ok(done as f64 / 2.0 / rate)
}

// ------------------------------------------------------------------ printing

struct Printer {
    frames: bool,
    keep_audio: bool,
    recent: crate::engine::digital::RepeatFilter,
    ccs: BTreeSet<(u8, &'static str)>,
    calls: Vec<(String, Vec<u32>)>,
    /// Identities read only from LCs with a non-standard checksum.
    unverified: Vec<(String, Vec<u32>)>,
    csbk: BTreeSet<String>,
    data: u32,
    texts: u32,
    voice_frames: u32,
    voice_clear: u32,
    voice_withheld: u32,
    encrypted_calls: u32,
    audio_frames: Vec<(u8, dmr::AmbeFrame)>,
}

fn note(list: &mut Vec<(String, Vec<u32>)>, kind: String, source: u32) {
    match list.iter_mut().find(|c| c.0 == kind) {
        Some(c) => {
            if !c.1.contains(&source) {
                c.1.push(source);
            }
        }
        None => list.push((kind, vec![source])),
    }
}

fn call_list(list: &[(String, Vec<u32>)]) -> String {
    let c: Vec<String> = list.iter().map(|(k, s)| format!("{k} from {}", s.iter().map(|v| v.to_string()).collect::<Vec<_>>().join(", "))).collect();
    c.join("; ")
}

impl Printer {
    fn new(frames: bool, keep_audio: bool) -> Self {
        Printer {
            frames,
            keep_audio,
            recent: Default::default(),
            ccs: BTreeSet::new(),
            calls: Vec::new(),
            unverified: Vec::new(),
            csbk: BTreeSet::new(),
            data: 0,
            texts: 0,
            voice_frames: 0,
            voice_clear: 0,
            voice_withheld: 0,
            encrypted_calls: 0,
            audio_frames: Vec::new(),
        }
    }

    /// Prints a line unless the same line was printed in the last 2 s
    /// (the log's rule, with the count of the repeats hidden).
    fn line(&mut self, t: f64, s: String) {
        let mut out = Vec::new();
        self.recent.admit(t, &s, &mut out);
        for l in out {
            println!("[{t:7.2}] {l}");
        }
    }

    fn note_call(&mut self, kind: String, source: u32) {
        note(&mut self.calls, kind, source);
    }

    fn events(&mut self, ev: &mut Vec<DmrEvent>) {
        for e in ev.drain(..) {
            self.event(e);
        }
    }

    fn event(&mut self, e: DmrEvent) {
        let t = e.time;
        // Counters for the summary; the line itself is the shared text.
        match &e.event {
            Event::Carrier { colour_code, mode } => {
                self.ccs.insert((*colour_code, mode_name(*mode)));
            }
            Event::Call(c) => {
                if matches!(c.privacy, Privacy::Declared(_)) {
                    self.encrypted_calls += 1;
                }
                if let Some(lc) = c.lc {
                    let kind = digitext::who(c).expect("lc").0;
                    self.note_call(kind, lc.source);
                }
            }
            Event::CallEnd(s) => {
                self.call_end(s);
            }
            Event::UnverifiedCall { lc, .. } => {
                let kind = if lc.is_group() { format!("group {}", lc.target) } else { format!("private to {}", lc.target) };
                note(&mut self.unverified, kind, lc.source);
            }
            Event::Voice(f) => {
                self.voice_clear += 1;
                if self.frames {
                    println!("AMBE {} err {} {}", f.hex(), f.err_c0, f.err_c1);
                }
                if self.keep_audio {
                    self.audio_frames.push((e.slot.unwrap_or(0), *f));
                }
            }
            Event::Csbk(c) => match c.kind() {
                CsbkKind::Preamble { target, source, .. } => {
                    self.csbk.insert(format!("preamble from {source} to {target}"));
                }
                CsbkKind::UnitVoiceRequest { target, source } => {
                    self.csbk.insert(format!("private call request from {source} to {target}"));
                }
                CsbkKind::UnitVoiceAnswer { target, source } => {
                    self.csbk.insert(format!("private call answer from {source} to {target}"));
                }
                _ => {}
            },
            Event::Data { text, .. } => {
                self.data += 1;
                if text.is_some() {
                    self.texts += 1;
                }
            }
            _ => {}
        }
        if let Some(l) = digitext::dmr_event_text(&e) {
            self.line(t, l);
        }
    }

    fn call_end(&mut self, s: &CallSummary) {
        self.voice_frames += s.frames;
        self.voice_withheld += s.withheld;
    }

    fn summary(&mut self) {
        // Repeats still untold at the end of the recording.
        let mut out = Vec::new();
        self.recent.finish(&mut out);
        for l in out {
            println!("[    end] {l}");
        }
        let mut parts = Vec::new();
        if self.ccs.is_empty() {
            println!("summary: no DMR signal decoded");
            return;
        }
        let cc: Vec<String> = self.ccs.iter().map(|(c, m)| format!("{c} ({m})")).collect();
        parts.push(format!("colour code {}", cc.join(", ")));
        if !self.calls.is_empty() {
            parts.push(format!("calls: {}", call_list(&self.calls)));
        }
        if !self.unverified.is_empty() {
            parts.push(format!("not verified: {}", call_list(&self.unverified)));
        }
        if !self.csbk.is_empty() {
            parts.push(format!("CSBK: {}", self.csbk.iter().cloned().collect::<Vec<_>>().join("; ")));
        }
        if self.data > 0 {
            parts.push(format!("data packets: {} (texts {})", self.data, self.texts));
        }
        if self.voice_frames > 0 {
            parts.push(format!("voice: {} frames, {} clear, {} not decoded", self.voice_frames, self.voice_clear, self.voice_withheld));
        }
        if self.encrypted_calls > 0 {
            parts.push(format!("declared encrypted calls: {}", self.encrypted_calls));
        }
        println!("summary: {}", parts.join("; "));
        #[cfg(not(feature = "vocoder"))]
        if self.voice_clear > 0 {
            println!("clear voice: {} frames (audio decoding not included in this version)", self.voice_clear);
        }
    }

    #[cfg(feature = "vocoder")]
    fn write_audio(&self, path: &PathBuf) {
        use blip25_vocoder::vocoder::{FrameStatus, Rate, Vocoder};
        let mut voc: [Option<Vocoder>; 3] = [None, None, None];
        let mut pcm: Vec<f32> = Vec::with_capacity(self.audio_frames.len() * 160);
        for (slot, f) in &self.audio_frames {
            let v = voc[*slot as usize % 3].get_or_insert_with(|| Vocoder::new(Rate::HalfRate3600x2450));
            let info = f.vectors();
            match v.decode_info(&info, FrameStatus::new(f.errors(), false)) {
                Ok(s) => pcm.extend(s.iter().map(|&x| x as f32 / 32768.0)),
                Err(_) => pcm.extend(std::iter::repeat_n(0.0, 160)),
            }
        }
        if pcm.is_empty() {
            println!("WAV not written: no clear voice");
            return;
        }
        let rms = (pcm.iter().map(|v| (*v as f64).powi(2)).sum::<f64>() / pcm.len() as f64).sqrt();
        let clean = self.audio_frames.iter().filter(|(_, f)| f.errors() == 0).count();
        match std::fs::write(path, crate::listen::wav_bytes(&pcm, 8_000)) {
            Ok(()) => println!(
                "WAV written: {} (8000 Hz, {:.2} s, RMS level {:.1} dBFS, frames without errors {:.1}%)",
                path.display(),
                pcm.len() as f64 / 8000.0,
                20.0 * rms.max(1e-9).log10(),
                100.0 * clean as f64 / self.audio_frames.len() as f64
            ),
            Err(e) => println!("WAV not written: {e}"),
        }
    }

    #[cfg(not(feature = "vocoder"))]
    fn write_audio(&self, _path: &PathBuf) {
        println!("WAV not written: this version is built without the AMBE+2 voice decoder (feature \"vocoder\")");
    }
}
