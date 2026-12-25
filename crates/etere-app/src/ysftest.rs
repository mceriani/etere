//! `--ysf-test`: YSF (Yaesu System Fusion, amateur digital voice) of an IQ
//! recording, in Italian: one line per event (start of a transmission,
//! identity, end), machine lines beginning with `#`, counts and CPU. With
//! `--dump-voice` one line per voice frame and the data units in hex; with
//! `--wav-out` the V/D type 2 voice through the vocoder (feature `vocoder`).
//! With a `<file>.ysf` beside the recording (written by `--make-iq`) the
//! transmissions found are compared with the ones sent, and with
//! `<file>.ysfv` the voice bits.
//!
//! `etere --ysf-test --iq-file <f.iq> --vfo <MHz> [--start s] [--seconds N] [--wav-out f.wav] [--dump-voice]`
//! `etere --ysf-test --make-iq <f.iq> [--count N] [--ebn0 dB] [--offset Hz] [--seconds-each s] [--gap s]
//!  [--late] [--mode dn|vd1|vw|dati] [--narrow] [--voice casuale|tono|<f.wav>] [--squelch N] [--first K]
//!  [--seconds s] [--centre MHz] [--vfo MHz] [--voice-ref f.wav]`
//! (synthetic recording, 2 MS/s 8 bit, centre 438.25 MHz, channel 438.5125
//! MHz, invented call signs; `--count 0 --seconds 60` is noise alone)

use etere_dsp::digital::WORK_RATE;
use etere_dsp::nx::synth::Rng;
use etere_dsp::ysf::synth::{self, C4fm, Mode};
use etere_dsp::ysf::{self, bits49_text, Csd, EndReason, Fich, YsfDecoder, YsfEvent};
use etere_dsp::{Complex32, Ddc};
use std::io::{Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::time::Instant;

struct Opts {
    iq: Option<PathBuf>,
    vfo_hz: Option<f64>,
    start: f64,
    seconds: Option<f64>,
    wav_out: Option<PathBuf>,
    dump_voice: bool,
    make_iq: Option<PathBuf>,
    count: u32,
    ebn0: f64,
    offset_hz: f64,
    each_s: f64,
    gap_s: f64,
    late: bool,
    mode: Mode,
    narrow: bool,
    voice: String,
    squelch: Option<u8>,
    first: u32,
    centre_hz: f64,
    voice_ref: Option<PathBuf>,
}

fn parse(args: &[String]) -> Result<Opts, String> {
    let mut o = Opts {
        iq: None,
        vfo_hz: None,
        start: 0.0,
        seconds: None,
        wav_out: None,
        dump_voice: false,
        make_iq: None,
        count: 5,
        ebn0: 30.0,
        offset_hz: 0.0,
        each_s: 3.0,
        gap_s: 0.7,
        late: false,
        mode: Mode::Vd2,
        narrow: false,
        voice: "random".into(),
        squelch: None,
        first: 0,
        centre_hz: 438.25e6,
        voice_ref: None,
    };
    let mut it = args.iter();
    while let Some(a) = it.next() {
        let mut value = |name: &str| it.next().cloned().ok_or_else(|| format!("{name}: missing value"));
        let num = |v: String, name: &str| v.replace(',', ".").parse::<f64>().map_err(|_| format!("{name}: invalid value"));
        match a.as_str() {
            "--ysf-test" | "--no-log" => {}
            "--iq-file" => o.iq = Some(PathBuf::from(value("--iq-file")?)),
            "--vfo" => o.vfo_hz = Some(num(value("--vfo")?, "--vfo")? * 1e6),
            "--start" => o.start = num(value("--start")?, "--start")?,
            "--seconds" => o.seconds = Some(num(value("--seconds")?, "--seconds")?),
            "--wav-out" => o.wav_out = Some(PathBuf::from(value("--wav-out")?)),
            "--dump-voice" => o.dump_voice = true,
            "--make-iq" => o.make_iq = Some(PathBuf::from(value("--make-iq")?)),
            "--count" => o.count = num(value("--count")?, "--count")? as u32,
            "--ebn0" => o.ebn0 = num(value("--ebn0")?, "--ebn0")?,
            "--offset" => o.offset_hz = num(value("--offset")?, "--offset")?,
            "--seconds-each" => o.each_s = num(value("--seconds-each")?, "--seconds-each")?,
            "--gap" => o.gap_s = num(value("--gap")?, "--gap")?,
            "--late" | "--tardi" => o.late = true,
            "--narrow" | "--stretta" => o.narrow = true,
            "--mode" | "--modo" => {
                o.mode = match value("--mode")?.to_ascii_lowercase().as_str() {
                    "dn" | "vd2" => Mode::Vd2,
                    "vd1" => Mode::Vd1,
                    "vw" | "fr" => Mode::VoiceFr,
                    "data" | "dati" => Mode::DataFr,
                    m => return Err(format!("--mode: {m} not valid (dn, vd1, vw, data)")),
                }
            }
            "--voice" | "--voce" => o.voice = value("--voice")?,
            "--squelch" => o.squelch = Some(num(value("--squelch")?, "--squelch")?.clamp(1.0, 126.0) as u8),
            "--first" => o.first = num(value("--first")?, "--first")? as u32,
            "--centre" | "--centro" => o.centre_hz = num(value("--centre")?, "--centre")? * 1e6,
            "--voice-ref" => o.voice_ref = Some(PathBuf::from(value("--voice-ref")?)),
            other => return Err(format!("invalid option with --ysf-test: {other}")),
        }
    }
    if o.iq.is_some() == o.make_iq.is_some() {
        return Err("--ysf-test wants --iq-file <file> --vfo <MHz> or --make-iq <file>".into());
    }
    if o.iq.is_some() && o.vfo_hz.is_none() {
        return Err("--ysf-test with --iq-file wants --vfo <MHz>".into());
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
    let res = if o.make_iq.is_some() { make_iq(&o) } else { run_iq(&o) };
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

fn hex(b: &[u8]) -> String {
    b.iter().map(|v| format!("{v:02x}")).collect()
}

fn bits_hex(bits: &[u8]) -> String {
    hex(&bits.chunks(8).map(|c| c.iter().fold(0u8, |v, &b| v << 1 | b) << (8 - c.len())).collect::<Vec<u8>>())
}

/// What the voice of a mode becomes here.
pub fn voice_state(dt: u8) -> &'static str {
    match dt {
        ysf::DT_VD2 if cfg!(feature = "vocoder") => "voice played",
        ysf::DT_VD2 => "clear voice (vocoder not built in)",
        ysf::DT_VD1 => "voice not played (V/D type 1 mode not supported)",
        ysf::DT_VOICE_FR => "voice not played (VW mode, full-rate codec not supported)",
        _ => "data (content not decoded)",
    }
}

/// Mode and route parts: "DN mode · via repeater QX0RPT ·
/// narrow deviation · squelch code 12".
pub fn mode_parts(f: &Fich, csd: &Csd) -> Vec<String> {
    let mut p = vec![f.mode_text().to_string()];
    if let Some(r) = f.route_text(csd.down().as_deref()) {
        p.push(r);
    }
    if f.dev {
        p.push("narrow deviation".into());
    }
    if let Some(s) = f.squelch_text() {
        p.push(s);
    }
    p
}

/// The identity text of an identity event, also the key that decides
/// whether the event is shown: only when it differs from the last one shown
/// in the transmission (a new field learned), never the same text twice.
pub fn identity_key(csd: &Csd) -> String {
    event_text(&YsfEvent::Identity { time: 0.0, csd: *csd }).unwrap_or_default()
}

/// One event as text (`None`: not listed).
pub fn event_text(e: &YsfEvent) -> Option<String> {
    let who = |c: &Csd| {
        let t = c.call_text();
        if t.is_empty() {
            "identity not received yet".to_string()
        } else {
            t
        }
    };
    Some(match e {
        YsfEvent::Start { fich, header: true, csd, .. } => format!("YSF · transmission start: {} · {}", who(csd), mode_parts(fich, csd).join(" · ")),
        YsfEvent::Start { fich, header: false, csd, .. } => format!("YSF · transmission joined midway: {} · {}", who(csd), mode_parts(fich, csd).join(" · ")),
        YsfEvent::Identity { csd, .. } => {
            let mut s = format!("YSF · identity: {}", who(csd));
            if let (Some(d), Some(u)) = (csd.down(), csd.up()) {
                s.push_str(&format!(" · repeater {d} (input {u})"));
            }
            if let Some(r) = csd.rem_text() {
                s.push_str(&format!(" · {r}"));
            }
            s
        }
        YsfEvent::End { reason, duration, frames, voice, csd, fich, .. } => format!(
            "YSF · transmission end {}: {duration:.1} s, {frames} frames{} · {}",
            who(csd),
            if fich.dt == ysf::DT_VD2 { format!(", {voice} voice frames of 20 ms") } else { format!(" · {}", voice_state(fich.dt)) },
            match reason {
                EndReason::Terminator => "regular end",
                EndReason::SyncLost => "signal lost",
                EndReason::NewHeader => "new header",
                EndReason::EndOfInput => "end of the recording",
            }
        ),
        _ => return None,
    })
}

fn opt(s: Option<String>) -> String {
    s.unwrap_or_default()
}

/// Decoded identities: (time, csd).
type Seen = Vec<(f64, Csd)>;

struct Printer {
    dump: bool,
    /// Identity text last shown in the transmission.
    last_id: String,
    seen: Seen,
    voice: Vec<(f64, u64, bool)>,
    data: u32,
    raw: u32,
    #[cfg(feature = "vocoder")]
    voc: Option<(blip25_vocoder::vocoder::Vocoder, Vec<f32>)>,
}

impl Printer {
    fn event(&mut self, e: &YsfEvent, t_off: f64) {
        let t = e.time() + t_off;
        if let YsfEvent::Identity { csd, .. } = e {
            self.seen.push((t, *csd));
            let key = identity_key(csd);
            if key == self.last_id {
                return;
            }
            self.last_id = key;
        }
        if let Some(text) = event_text(e) {
            println!("{t:9.3} s  {text}");
        }
        match e {
            YsfEvent::Start { fich, header, csd, .. } => {
                self.seen.push((t, *csd));
                self.last_id = identity_key(csd);
                println!("#ysfstart;{t:.3};{};{};{};{};{};{}", *header as u8, fich.dt, opt(csd.dest()), opt(csd.src()), opt(csd.down()), opt(csd.up()));
            }
            YsfEvent::Identity { csd, .. } => {
                println!("#ysfid;{t:.3};{};{};{};{};{};{}", opt(csd.dest()), opt(csd.src()), opt(csd.down()), opt(csd.up()), opt(csd.rem_pair(0)), opt(csd.rem_pair(1)));
            }
            YsfEvent::Voice { bits, disagreements, lost, fich, .. } => {
                let fich_failed = !*fich;
                #[cfg(not(feature = "vocoder"))]
                let _ = disagreements;
                if self.dump {
                    if fich_failed {
                        println!("#ysfvlost;{t:.3}");
                    } else {
                        println!("#ysfv;{t:.3};{}", bits49_text(*bits));
                    }
                }
                if !fich_failed {
                    self.voice.push((t, *bits, *lost));
                }
                #[cfg(feature = "vocoder")]
                if let Some((v, pcm)) = self.voc.as_mut() {
                    use blip25_vocoder::vocoder::FrameStatus;
                    let st = if *lost { FrameStatus::LOST } else { FrameStatus::new(*disagreements, false) };
                    match v.decode_info(&ysf::vd2_vectors(*bits), st) {
                        Ok(s) => pcm.extend(s.iter().map(|&x| x as f32 / 32768.0)),
                        Err(_) => pcm.extend(std::iter::repeat_n(0.0, 160)),
                    }
                }
            }
            YsfEvent::VoiceRaw { dt, bits, .. } => {
                self.raw += 1;
                if self.dump {
                    println!("#ysfraw;{t:.3};{dt};{}", bits_hex(bits));
                }
            }
            YsfEvent::Data { index, bytes, .. } => {
                self.data += 1;
                if self.dump {
                    println!("#ysfdata;{t:.3};DT{index};{}", hex(bytes));
                }
            }
            YsfEvent::End { duration, frames, bad, voice, reason, csd, .. } => {
                self.seen.push((t, *csd));
                println!("#ysfend;{t:.3};{duration:.3};{frames};{bad};{voice};{reason:?}");
            }
            YsfEvent::Frame { .. } => {}
        }
    }
}

fn run_iq(o: &Opts) -> Result<(), String> {
    let path = o.iq.as_ref().ok_or("--iq-file missing")?;
    let meta_path = path.with_extension("meta");
    let meta = std::fs::read_to_string(&meta_path).map_err(|e| format!("{}: {e}", meta_path.display()))?;
    let centre = meta_value(&meta, "centre_hz").ok_or("metadata without centre_hz")?;
    let rate = meta_value(&meta, "rate").ok_or("metadata without rate")?;
    let vfo = o.vfo_hz.ok_or("--vfo missing")?;
    if (vfo - centre).abs() > 0.45 * rate {
        return Err(format!("{:.4} MHz is outside the recording (centre {:.4} MHz, {:.1} MS/s)", vfo / 1e6, centre / 1e6, rate / 1e6));
    }
    if o.wav_out.is_some() && !cfg!(feature = "vocoder") {
        return Err("--wav-out wants the vocoder feature".into());
    }
    let mut ddc = Ddc::new(rate, WORK_RATE, vfo - centre);
    let mut dec = YsfDecoder::new(ddc.output_rate());
    println!("YSF from {}: {:.4} MHz (centre {:.4} MHz, {:.1} MS/s, channel at {:.0} Hz)", path.display(), vfo / 1e6, centre / 1e6, rate / 1e6, ddc.output_rate());
    let mut f = std::fs::File::open(path).map_err(|e| format!("{}: {e}", path.display()))?;
    let skip = ((o.start * rate) as u64) * 2;
    f.seek(SeekFrom::Start(skip)).map_err(|e| e.to_string())?;
    let limit = o.seconds.map(|s| (s * rate * 2.0) as u64).unwrap_or(u64::MAX);
    let mut buf = vec![0u8; 1 << 20];
    let (mut done, mut x, mut ev, mut ib) = (0u64, Vec::<Complex32>::new(), Vec::new(), Vec::<i8>::new());
    let (mut t_ddc, mut t_dec) = (0.0f64, 0.0f64);
    let mut p = Printer {
        dump: o.dump_voice,
        last_id: String::new(),
        seen: Vec::new(),
        voice: Vec::new(),
        data: 0,
        raw: 0,
        #[cfg(feature = "vocoder")]
        voc: o.wav_out.as_ref().map(|_| (blip25_vocoder::vocoder::Vocoder::new(blip25_vocoder::vocoder::Rate::HalfRate3600x2450), Vec::new())),
    };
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
        let t0 = Instant::now();
        ddc.process(&ib, &mut x);
        let t1 = Instant::now();
        dec.process(&x, &mut ev);
        t_dec += t1.elapsed().as_secs_f64();
        t_ddc += (t1 - t0).as_secs_f64();
        for e in ev.drain(..) {
            p.event(&e, o.start);
        }
    }
    dec.finish(&mut ev);
    for e in ev.drain(..) {
        p.event(&e, o.start);
    }
    let secs = done as f64 / 2.0 / rate;
    let st = dec.stats();
    println!(
        "summary: {secs:.1} s; transmissions {} (joined midway {}); candidates {}, valid FICH {}, not valid {}; valid DCH units {}, not valid {}; V/D 2 voice frames {} (lost {}), other voice frames {}, data units {}",
        st.transmissions, st.late, st.candidates, st.fich_ok, st.fich_bad, st.dch_ok, st.dch_bad, st.voice, st.voice_lost, p.raw, st.data
    );
    println!("#ysfstat;{};{};{};{};{};{};{};{};{}", st.transmissions, st.late, st.fich_ok, st.fich_bad, st.dch_ok, st.dch_bad, st.voice, st.voice_lost, st.data);
    println!(
        "CPU (clock, single thread): DDC from {:.1} MS/s to the channel {:.3} % of a core, YSF decoder {:.3} % ({secs:.1} s); decoder memory {} kB",
        rate / 1e6,
        100.0 * t_ddc / secs.max(1e-9),
        100.0 * t_dec / secs.max(1e-9),
        dec.heap_bytes() / 1024
    );
    println!("#cpu;{:.4};{:.4}", 100.0 * t_ddc / secs.max(1e-9), 100.0 * t_dec / secs.max(1e-9));
    #[cfg(feature = "vocoder")]
    if let (Some(w), Some((_, pcm))) = (o.wav_out.as_ref(), p.voc.as_ref()) {
        std::fs::write(w, crate::listen::wav_bytes(pcm, 8_000)).map_err(|e| format!("{}: {e}", w.display()))?;
        println!("voice: {:.2} s at 8 kHz in {}", pcm.len() as f64 / 8000.0, w.display());
    }
    compare(path, &p.seen, &p.voice)
}

/// The transmissions sent (`<file>.ysf`: start;end;late;dt;dest;src;down;up)
/// against the identities found; the voice sent (`<file>.ysfv`: time;hex)
/// against the frames decoded.
fn compare(path: &Path, seen: &Seen, voice: &[(f64, u64, bool)]) -> Result<(), String> {
    let Ok(list) = std::fs::read_to_string(path.with_extension("ysf")) else { return Ok(()) };
    let (mut sent, mut id_ok, mut src2, mut wrong) = (0u32, 0u32, 0u32, 0u32);
    for l in list.lines() {
        let p: Vec<&str> = l.split(';').collect();
        if p.len() < 8 {
            continue;
        }
        let (Ok(ts), Ok(te)) = (p[0].parse::<f64>(), p[1].parse::<f64>()) else { continue };
        sent += 1;
        let (dest, src, down, up) = (p[4], p[5], p[6], p[7]);
        let mut ok = false;
        let mut first_src: Option<f64> = None;
        let mut bad = false;
        for (t, c) in seen.iter().filter(|(t, _)| *t >= ts - 0.3 && *t <= te + 0.5) {
            let chk = |got: Option<String>, want: &str| got.is_none_or(|g| g == want);
            if !(chk(c.dest(), dest) && chk(c.src(), src) && chk(c.down(), down) && chk(c.up(), up)) {
                bad = true;
            }
            if c.src().as_deref() == Some(src) {
                first_src = Some(first_src.map_or(*t, |f: f64| f.min(*t)));
                if c.dest().as_deref() == Some(dest) {
                    ok = true;
                }
            }
        }
        id_ok += ok as u32;
        src2 += first_src.is_some_and(|t| t <= ts + 2.0) as u32;
        wrong += bad as u32;
    }
    println!(
        "synthetic YSF: sent {sent}; source and destination read {id_ok} ({:.1} %); source within 2 s from the start {src2} ({:.1} %); transmissions with a wrong identity {wrong}",
        100.0 * id_ok as f64 / sent.max(1) as f64,
        100.0 * src2 as f64 / sent.max(1) as f64
    );
    println!("#ysfcmp;{sent};{id_ok};{src2};{wrong}");
    let Ok(vlist) = std::fs::read_to_string(path.with_extension("ysfv")) else { return Ok(()) };
    let mut sent_v: Vec<(f64, u64)> = Vec::new();
    for l in vlist.lines() {
        let mut it = l.split(';');
        if let (Some(Ok(t)), Some(Ok(b))) = (it.next().map(str::parse::<f64>), it.next().map(|h| u64::from_str_radix(h, 16))) {
            sent_v.push((t, b));
        }
    }
    let (mut matched, mut errs) = (0u64, 0u64);
    let mut j = 0;
    for (t, b) in &sent_v {
        while j < voice.len() && voice[j].0 < t - 0.008 {
            j += 1;
        }
        if j < voice.len() && (voice[j].0 - t).abs() <= 0.008 {
            matched += 1;
            errs += (voice[j].1 ^ b).count_ones() as u64;
            j += 1;
        }
    }
    println!(
        "V/D 2 voice: sent {} voice frames of 20 ms, decoded with valid FICH {matched} ({:.1} %); wrong bits after the vote {errs} of {} ({:.2e})",
        sent_v.len(),
        100.0 * matched as f64 / sent_v.len().max(1) as f64,
        matched * 49,
        errs as f64 / (matched * 49).max(1) as f64
    );
    println!("#ysfvcmp;{};{matched};{errs}", sent_v.len());
    Ok(())
}

/// The voice frames of a synthetic recording.
enum VoiceSource {
    Random(Rng),
    Tone,
    Frames(Vec<u64>, usize),
}

impl VoiceSource {
    fn next(&mut self) -> u64 {
        match self {
            VoiceSource::Random(r) => r.next_u64() & ((1u64 << 49) - 1),
            VoiceSource::Tone => etere_dsp::nx::synth::TONE_49,
            VoiceSource::Frames(v, i) => {
                let b = v[*i % v.len()];
                *i += 1;
                b
            }
        }
    }
}

/// The 49-bit frames of an 8 kHz mono WAV through the vocoder's encoder.
#[cfg(feature = "vocoder")]
fn encode_wav(path: &Path) -> Result<Vec<u64>, String> {
    use blip25_vocoder::vocoder::{Rate, Vocoder};
    let (s, rate) = crate::dmrtest::read_wav(&path.to_path_buf())?;
    if (rate - 8000.0).abs() > 0.5 {
        return Err(format!("{}: an 8 kHz mono WAV is needed ({rate} Hz)", path.display()));
    }
    let mut v = Vocoder::new(Rate::HalfRate3600x2450);
    let mut out = Vec::new();
    for c in s.chunks(160) {
        let mut pcm = [0i16; 160];
        for (p, x) in pcm.iter_mut().zip(c) {
            *p = (x * 32768.0).round().clamp(-32768.0, 32767.0) as i16;
        }
        let info = v.encode_info(&pcm).map_err(|e| format!("encoding: {e:?}"))?;
        out.push(ysf::vd2_from_vectors(&info));
    }
    if out.is_empty() {
        return Err(format!("{}: empty WAV", path.display()));
    }
    Ok(out)
}

#[cfg(not(feature = "vocoder"))]
fn encode_wav(_path: &Path) -> Result<Vec<u64>, String> {
    Err("--voice <file.wav> wants the vocoder feature".into())
}

/// The reference of the voice played: the frames sent through the decoder
/// of the vocoder with no radio in between, then the digital worker's own
/// chain (8 -> 48 kHz, voice level), at their times.
#[cfg(feature = "vocoder")]
fn voice_ref(path: &Path, frames: &[(f64, u64)]) -> Result<(), String> {
    use blip25_vocoder::vocoder::{FrameStatus, Rate, Vocoder};
    let mut v = Vocoder::new(Rate::HalfRate3600x2450);
    let mut up = etere_dsp::Resampler::new(8_000.0, etere_dsp::AUDIO_RATE, 3_800.0);
    let mut level = crate::engine::voicelevel::VoiceLevel::new();
    let (mut pcm, mut o48, mut all) = (Vec::new(), Vec::new(), Vec::new());
    for (t, b) in frames {
        pcm.clear();
        let s = v.decode_info(&ysf::vd2_vectors(*b), FrameStatus::new(0, false)).map_err(|e| format!("{e:?}"))?;
        pcm.extend(s.iter().map(|&x| x as f32 / 32768.0));
        o48.clear();
        up.process(&pcm, &mut o48);
        level.process(&pcm, &mut o48, *t);
        all.extend_from_slice(&o48);
    }
    std::fs::write(path, crate::listen::wav_bytes(&all, etere_dsp::AUDIO_RATE as u32)).map_err(|e| format!("{}: {e}", path.display()))?;
    println!("voice reference: {} voice frames, {:.2} s at 48 kHz in {}", frames.len(), all.len() as f64 / etere_dsp::AUDIO_RATE, path.display());
    Ok(())
}

#[cfg(not(feature = "vocoder"))]
fn voice_ref(_path: &Path, _frames: &[(f64, u64)]) -> Result<(), String> {
    Err("--voice-ref wants the vocoder feature".into())
}

/// A synthetic recording: HackRF format (8-bit IQ, 2 MS/s), white noise of
/// 20 counts per component, `count` transmissions of about `each_s` s at
/// `ebn0` dB, `gap_s` apart, on `--vfo` (438.5125 MHz by default) plus
/// `--offset` Hz. Also `<file>.meta`, `<file>.ysf` and `<file>.ysfv`.
fn make_iq(o: &Opts) -> Result<(), String> {
    let path = o.make_iq.as_ref().ok_or("--make-iq missing")?;
    let (rate, sigma) = (2_000_000.0, 20.0);
    let centre = o.centre_hz;
    let vfo = o.vfo_hz.unwrap_or(centre + 262_500.0);
    if (vfo - centre).abs() > 0.45 * rate {
        return Err("--vfo outside the recording".into());
    }
    let mut source = match o.voice.as_str() {
        "casuale" | "random" => VoiceSource::Random(Rng(0x5F5F_0000 + o.first as u64)),
        "tono" | "tone" => VoiceSource::Tone,
        f => VoiceSource::Frames(encode_wav(Path::new(f))?, 0),
    };
    let amp = synth::amplitude_for(rate, sigma, o.ebn0);
    let outer = if o.narrow { ysf::NARROW_OUTER_HZ } else { ysf::WIDE_OUTER_HZ };
    let mut m = C4fm::new(rate, outer, vfo - centre + o.offset_hz, amp);
    let mut rng = Rng(0x75F0_0000 + o.first as u64 * 7919 + (o.ebn0 * 10.0) as u64 * 31 + (o.offset_hz + 10_000.0) as u64 + o.late as u64 * 13);
    let mut f = std::io::BufWriter::new(std::fs::File::create(path).map_err(|e| format!("{}: {e}", path.display()))?);
    let (mut list, mut vlist) = (String::new(), String::new());
    let mut sent_voice: Vec<(f64, u64)> = Vec::new();
    let (mut x, mut bytes, mut n) = (Vec::<Complex32>::new(), Vec::<u8>::new(), 0u64);
    let mut noise = Rng(0x5EED_0000 + o.first as u64);
    let mut flush = |x: &mut Vec<Complex32>, n: &mut u64| -> Result<(), String> {
        bytes.clear();
        for c in x.drain(..) {
            let (a, b) = noise.gauss();
            let q = |v: f64| v.round().clamp(-127.0, 127.0) as i8 as u8;
            bytes.push(q(c.re as f64 + sigma * a));
            bytes.push(q(c.im as f64 + sigma * b));
            *n += 1;
        }
        f.write_all(&bytes).map_err(|e| e.to_string())
    };
    m.silence(0.3, &mut x);
    let frame_s = ysf::FRAME_BITS as f64 / ysf::BIT_RATE;
    for k in o.first..o.first + o.count {
        let mut spec = synth::invented(k, o.mode);
        spec.base.dev = o.narrow;
        if let Some(sc) = o.squelch {
            spec.base.sql = false;
            spec.base.sc = sc;
        }
        // Communication frames for about `each_s` s with header and terminator.
        let frames = ((o.each_s / frame_s).round() as usize).saturating_sub(2).max(1);
        spec.frames = frames;
        if o.late {
            // A random first frame of the cycle; about `each_s` left.
            let cycle = spec.mode.ft() as usize + 1;
            let r = (rng.next_u64() % cycle as u64) as usize;
            spec.late_from = Some(r);
            spec.frames = frames + 1 + r;
        }
        let tx = synth::tx_bits(&spec, &mut || source.next(), &mut rng);
        let ts = (n as usize + x.len()) as f64 / rate;
        let te = ts + tx.bits.len() as f64 / ysf::BIT_RATE;
        let t = |a: &[u8; 10]| ysf::field_text(a).unwrap_or_default();
        list.push_str(&format!("{ts:.4};{te:.4};{};{};{};{};{};{}\n", o.late as u8, spec.mode.dt(), t(&spec.dest), t(&spec.src), t(&spec.down), t(&spec.up)));
        for (tv, b) in &tx.voice {
            vlist.push_str(&format!("{:.4};{b:013x}\n", ts + tv));
            sent_voice.push((ts + tv, *b));
        }
        m.burst(&synth::levels(&tx.bits), &mut x);
        m.silence(o.gap_s, &mut x);
        flush(&mut x, &mut n)?;
    }
    let min_n = (o.seconds.unwrap_or(0.0) * rate) as u64;
    while n < min_n {
        m.silence(((min_n - n) as f64 / rate).min(0.5), &mut x);
        if x.is_empty() {
            break;
        }
        flush(&mut x, &mut n)?;
    }
    drop(flush);
    f.flush().map_err(|e| e.to_string())?;
    let secs = n as f64 / rate;
    let meta = format!(
        "centre_hz={centre:.0}\nrate={rate:.0}\nlna=0\nvga=0\namp=0\nvfo_hz={vfo:.0}\nseconds={secs:.3}\nbytes={}\ndropped_blocks=0\nunix_time=0\nsynthetic=ysf {:?} ebn0 {} dB, offset {} Hz, {} transmissions{}{}\n",
        2 * n,
        o.mode,
        o.ebn0,
        o.offset_hz,
        o.count,
        if o.late { ", late entry" } else { "" },
        if o.narrow { ", narrow" } else { "" }
    );
    std::fs::write(path.with_extension("meta"), meta).map_err(|e| e.to_string())?;
    std::fs::write(path.with_extension("ysf"), list).map_err(|e| e.to_string())?;
    std::fs::write(path.with_extension("ysfv"), vlist).map_err(|e| e.to_string())?;
    if let Some(r) = o.voice_ref.as_ref() {
        voice_ref(r, &sent_voice)?;
    }
    println!(
        "synthetic YSF: {} transmissions {:?} in {} ({secs:.1} s, 2 MS/s, centre {:.4} MHz, channel {:.4} MHz {:+.0} Hz, Eb/N0 {} dB, amplitude {amp:.2} counts, noise {sigma} counts{}{})",
        o.count,
        o.mode,
        path.display(),
        centre / 1e6,
        vfo / 1e6,
        o.offset_hz,
        o.ebn0,
        if o.late { ", joined midway" } else { "" },
        if o.narrow { ", narrow deviation" } else { "" }
    );
    Ok(())
}
