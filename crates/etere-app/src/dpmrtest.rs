//! `--dpmr-test`: dPMR (ETSI TS 102 490, the licence-free digital radios at
//! 446 MHz) of an IQ recording, in Italian: one line per event (start of a
//! transmission, identity, slow-data message, end), machine lines beginning
//! with `#`, counts and CPU. With `--dump-voice` one line
//! `#dpmrv;<time>;<72 bits as received>` per voice frame and the data in
//! hex; with `--wav-out` the proven voice through the vocoder (feature
//! `vocoder`). With a `<file>.dpmr` beside the recording (written by
//! `--make-iq`) the transmissions found are compared with the ones sent,
//! and with `<file>.dpmrv` the voice frames.
//!
//! `etere --dpmr-test --iq-file <f.iq> --vfo <MHz> [--start s] [--seconds N] [--wav-out f.wav] [--dump-voice]`
//! `etere --dpmr-test --make-iq <f.iq> [--count N] [--ebn0 dB] [--offset Hz] [--seconds-each s] [--gap s]
//!  [--late] [--group a|b] [--channel n] [--mode voce|lenti|dati1|dati2|connessione|misto] [--text T]
//!  [--status N] [--voice casuale|tono|<f.wav>] [--first K] [--seconds s] [--centre MHz] [--vfo MHz]
//!  [--voice-ref f.wav]`
//! (synthetic recording, 2 MS/s 8 bit, centre 446.25 MHz, channel
//! 446.103125 MHz, invented identifiers; `--count 0 --seconds 60` is noise
//! alone)

use etere_dsp::digital::WORK_RATE;
use etere_dsp::dmr::ambe;
use etere_dsp::dpmr::decoder::TxInfo;
use etere_dsp::dpmr::synth::{self, TxSpec};
use etere_dsp::dpmr::{self, DpmrDecoder, DpmrEvent, EndInfo, EndReason, Group};
use etere_dsp::nx::synth::Rng;
use etere_dsp::{Complex32, Ddc};
use std::io::{Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::time::Instant;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Mode {
    Voice,
    Slow,
    Data1,
    Data2,
    Connect,
    Mixed,
}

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
    group_a: bool,
    channel: usize,
    mode: Mode,
    text: String,
    status: Option<u8>,
    voice: String,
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
        group_a: false,
        channel: 1,
        mode: Mode::Voice,
        text: "ETERE TEST".into(),
        status: None,
        voice: "random".into(),
        first: 0,
        centre_hz: 446.25e6,
        voice_ref: None,
    };
    let mut it = args.iter();
    while let Some(a) = it.next() {
        let mut value = |name: &str| it.next().cloned().ok_or_else(|| format!("{name}: missing value"));
        let num = |v: String, name: &str| v.replace(',', ".").parse::<f64>().map_err(|_| format!("{name}: invalid value"));
        match a.as_str() {
            "--dpmr-test" | "--no-log" => {}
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
            "--group" | "--gruppo" => {
                o.group_a = match value("--group")?.to_ascii_lowercase().as_str() {
                    "a" => true,
                    "b" => false,
                    g => return Err(format!("--group: {g} not valid (a, b)")),
                }
            }
            "--channel" | "--canale" => o.channel = (num(value("--channel")?, "--channel")? as usize).clamp(1, 16),
            "--mode" | "--modo" => {
                o.mode = match value("--mode")?.to_ascii_lowercase().as_str() {
                    "voce" | "voice" => Mode::Voice,
                    "slow" | "lenti" | "sld" => Mode::Slow,
                    "data1" | "dati1" => Mode::Data1,
                    "data2" | "dati2" => Mode::Data2,
                    "connection" | "connessione" | "connect" => Mode::Connect,
                    "misto" | "mixed" => Mode::Mixed,
                    m => return Err(format!("--mode: {m} not valid (voice, slow, data1, data2, connection, mixed)")),
                }
            }
            "--text" | "--testo" => o.text = value("--text")?,
            "--status" | "--stato" => o.status = Some((num(value("--status")?, "--status")? as u8).min(31)),
            "--voice" | "--voce" => o.voice = value("--voice")?,
            "--first" => o.first = num(value("--first")?, "--first")? as u32,
            "--centre" | "--centro" => o.centre_hz = num(value("--centre")?, "--centre")? * 1e6,
            "--voice-ref" => o.voice_ref = Some(PathBuf::from(value("--voice-ref")?)),
            other => return Err(format!("invalid option with --dpmr-test: {other}")),
        }
    }
    if o.iq.is_some() == o.make_iq.is_some() {
        return Err("--dpmr-test wants --iq-file <file> --vfo <MHz> or --make-iq <file>".into());
    }
    if o.iq.is_some() && o.vfo_hz.is_none() {
        return Err("--dpmr-test with --iq-file wants --vfo <MHz>".into());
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

// ------------------------------------------------------------------ texts

/// "da 7654321 a 1234567", "ID comune 77", "a tutti".
pub fn who(info: &TxInfo) -> String {
    let g = info.group();
    let addr = |id: u32| dpmr::address_text(id, g);
    match (info.called, info.own) {
        (Some(c), Some(o)) if c == o && g == Some(Group::A) => addr(c),
        (Some(c), Some(o)) => format!("from {} to {}", addr(o), addr(c)),
        (Some(c), None) => format!("to {}", addr(c)),
        (None, Some(o)) => format!("from {}", addr(o)),
        (None, None) => "identity not received yet".to_string(),
    }
}

/// Communication mode (table 5.7).
pub fn mode_text(m: u8) -> String {
    match m {
        dpmr::M_VOICE => "voice".into(),
        dpmr::M_VOICE_SLD => "voice and slow data".into(),
        dpmr::M_DATA1 => "data type 1".into(),
        dpmr::M_DATA2 => "data type 2".into(),
        dpmr::M_DATA3 => "packet data".into(),
        dpmr::M_VOICE_APPENDED => "voice and appended data".into(),
        m => format!("reserved mode {m}"),
    }
}

/// Header type other than "communication start" (table 5.11, 5.10f).
pub fn ht_text(ht: u8, ci: Option<u16>) -> String {
    match ht {
        dpmr::HT_CONNECT => "connection request".into(),
        dpmr::HT_UNCONNECT => "end of connection".into(),
        dpmr::HT_ACK => match ci.map(|c| c >> 8) {
            Some(1) => "acknowledgement (received correctly)".into(),
            Some(2) => "refusal (wrong data, repeat)".into(),
            Some(3) => "refusal (request denied)".into(),
            _ => "acknowledgement".into(),
        },
        dpmr::HT_SYS_REQUEST => "system request".into(),
        dpmr::HT_SYS_ACK => "answer to a system request".into(),
        dpmr::HT_SYS_DELIVERY => "system delivery".into(),
        dpmr::HT_STATUS_RESPONSE => "status answer".into(),
        dpmr::HT_STATUS_REQUEST => "status request".into(),
        h => format!("reserved header (type {h})"),
    }
}

/// The parts after who: mode or header type, channel; "all call"
/// when the format says so (`all_formats`: also "point to point").
pub fn mode_parts(info: &TxInfo, all_formats: bool) -> Vec<String> {
    let mut p = Vec::new();
    if info.packet {
        p.push("packet data header (frames not followed)".to_string());
    } else {
        match info.ht {
            Some(h) if h != dpmr::HT_START => p.push(ht_text(h, info.ci)),
            _ => {
                if let Some(m) = info.mode {
                    p.push(mode_text(m));
                }
            }
        }
    }
    if let Some(c) = info.channel {
        p.push(dpmr::channel_text(c));
    }
    match info.format {
        Some(0) => p.push("all call".into()),
        Some(1) if all_formats => p.push("point to point".into()),
        _ => {}
    }
    p
}

/// What the payload becomes here: voice played / not proven, data.
pub fn voice_state(info: &TxInfo, proven: bool) -> &'static str {
    match info.mode {
        _ if info.ht.is_some_and(|h| !matches!(h, dpmr::HT_START | dpmr::HT_SYS_ACK | dpmr::HT_SYS_DELIVERY)) || info.packet => "",
        Some(m) if dpmr::mode_has_voice(m) => {
            if !proven {
                "voice not played (voice codec not recognised)"
            } else if cfg!(feature = "vocoder") {
                ""
            } else {
                "clear voice (vocoder not built in)"
            }
        }
        Some(_) => "data (content not interpreted)",
        None => "",
    }
}

/// One event as text (`None`: not listed). Voice and data are counted,
/// not listed.
pub fn event_text(e: &DpmrEvent) -> Option<String> {
    let line = |head: &str, info: &TxInfo| {
        let mut p = vec![who(info)];
        p.extend(mode_parts(info, true));
        format!("dPMR · {head}: {}", p.join(" · "))
    };
    Some(match e {
        DpmrEvent::Start { header: true, info, .. } => match info.ht {
            Some(h) if h != dpmr::HT_START && !info.packet => {
                let mut p = vec![who(info)];
                p.extend(mode_parts(info, true).into_iter().skip(1));
                format!("dPMR · {}: {}", ht_text(h, info.ci), p.join(" · "))
            }
            _ => line("transmission start", info),
        },
        DpmrEvent::Start { header: false, info, .. } => line("transmission joined midway", info),
        DpmrEvent::Identity { info, .. } => {
            let mut p = vec![who(info)];
            if let Some(c) = info.channel {
                p.push(dpmr::channel_text(c));
            }
            format!("dPMR · identity: {}", p.join(" · "))
        }
        DpmrEvent::Slow { msg, .. } => format!("dPMR · message: \"{}\"", msg.text()?),
        DpmrEvent::End { reason, end, info, duration, frames, voice, played, data, slow, .. } => {
            let mut s = format!("dPMR · end {}", who(info));
            match info.ht {
                Some(h) if h != dpmr::HT_START || info.packet => s.push_str(&format!(" ({})", if info.packet { "packet data".to_string() } else { ht_text(h, info.ci) })),
                _ => {}
            }
            s.push_str(&format!(": {duration:.1} s, {frames} frames"));
            if *voice > 0 {
                s.push_str(&format!(", {voice} voice frames of 20 ms ({played} played)"));
            }
            if *data > 0 {
                s.push_str(&format!(", {data} data units"));
            }
            if *slow > 0 {
                s.push_str(&format!(", {slow} slow messages"));
            }
            if let Some(e) = end {
                if let Some(st) = e.status() {
                    s.push_str(&format!(" · status {st}"));
                }
                if e.arq == 1 {
                    s.push_str(" · acknowledgement requested");
                }
            }
            s.push_str(match reason {
                EndReason::EndFrame => " · regular end",
                EndReason::SyncLost => " · signal lost",
                EndReason::NewHeader => " · new header",
                EndReason::EndOfInput => " · end of the recording",
                EndReason::Packet => "",
                EndReason::Single => "",
            });
            s
        }
        _ => return None,
    })
}

// ------------------------------------------------------------------ reading

fn meta_value(meta: &str, key: &str) -> Option<f64> {
    meta.lines().find_map(|l| l.strip_prefix(key)?.strip_prefix('=')?.trim().parse().ok())
}

fn hex(b: &[u8]) -> String {
    b.iter().map(|v| format!("{v:02x}")).collect()
}

fn opt_id(v: Option<u32>) -> String {
    v.map(|x| format!("{x:06X}")).unwrap_or_default()
}

fn opt_n<T: std::fmt::Display>(v: Option<T>) -> String {
    v.map(|x| x.to_string()).unwrap_or_default()
}

/// Infos seen: (time, info).
type Seen = Vec<(f64, TxInfo, bool)>;

struct Printer {
    dump: bool,
    seen: Seen,
    voice: Vec<(f64, [u8; 72])>,
    voice_n: u32,
    played: u32,
    data: u32,
    data_ok: u32,
    slow_text: u32,
    slow_other: u32,
    #[cfg(feature = "vocoder")]
    voc: Option<(blip25_vocoder::vocoder::Vocoder, Vec<f32>)>,
}

impl Printer {
    fn event(&mut self, e: &DpmrEvent, t_off: f64) {
        let t = e.time() + t_off;
        if let Some(text) = event_text(e) {
            println!("{t:9.3} s  {text}");
        }
        match e {
            DpmrEvent::Start { header, info, .. } => {
                self.seen.push((t, *info, *header));
                println!("#dpstart;{t:.3};{};{};{};{};{};{};{}", *header as u8, opt_n(info.ht), opt_id(info.called), opt_id(info.own), opt_n(info.mode), opt_n(info.channel), info.packet as u8);
            }
            DpmrEvent::Identity { info, .. } => {
                self.seen.push((t, *info, false));
                println!("#dpid;{t:.3};{};{};{}", opt_id(info.called), opt_id(info.own), opt_n(info.channel));
            }
            DpmrEvent::Slow { msg, .. } => {
                match msg.text() {
                    Some(s) => {
                        self.slow_text += 1;
                        println!("#dpsld;{t:.3};{s}");
                    }
                    None => {
                        self.slow_other += 1;
                        println!("#dpsldx;{t:.3};{};{}", msg.complete as u8, hex(&msg.bytes));
                    }
                }
            }
            DpmrEvent::Voice { bits, frame, play, .. } => {
                self.voice_n += 1;
                self.played += *play as u32;
                if self.dump {
                    println!("#dpmrv;{t:.3};{}", dpmr::bits_text(bits));
                }
                self.voice.push((t, *bits));
                #[cfg(feature = "vocoder")]
                if let Some((v, pcm)) = self.voc.as_mut() {
                    use blip25_vocoder::vocoder::FrameStatus;
                    if *play {
                        match v.decode_info(&frame.vectors(), FrameStatus::new(frame.errors(), false)) {
                            Ok(s) => pcm.extend(s.iter().map(|&x| x as f32 / 32768.0)),
                            Err(_) => pcm.extend(std::iter::repeat_n(0.0, 160)),
                        }
                    } else {
                        pcm.extend(std::iter::repeat_n(0.0, 160));
                    }
                }
                #[cfg(not(feature = "vocoder"))]
                let _ = frame;
            }
            DpmrEvent::Data { mode, bytes, ok, .. } => {
                self.data += 1;
                self.data_ok += *ok as u32;
                if self.dump {
                    println!("#dpdata;{t:.3};{mode};{};{}", *ok as u8, hex(bytes));
                }
            }
            DpmrEvent::End { reason, end, info, duration, frames, bad, voice, played, data, slow, .. } => {
                self.seen.push((t, *info, false));
                println!(
                    "#dpend;{t:.3};{duration:.3};{frames};{bad};{voice};{played};{data};{slow};{};{};{};{reason:?}",
                    opt_n(end.map(|e| e.et)),
                    opt_n(end.map(|e| e.arq)),
                    opt_n(end.and_then(|e| e.status()))
                );
            }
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
    let mut dec = DpmrDecoder::new(ddc.output_rate());
    println!("dPMR from {}: {:.6} MHz (centre {:.4} MHz, {:.1} MS/s, channel at {:.0} Hz)", path.display(), vfo / 1e6, centre / 1e6, rate / 1e6, ddc.output_rate());
    let mut f = std::fs::File::open(path).map_err(|e| format!("{}: {e}", path.display()))?;
    let skip = ((o.start * rate) as u64) * 2;
    f.seek(SeekFrom::Start(skip)).map_err(|e| e.to_string())?;
    let limit = o.seconds.map(|s| (s * rate * 2.0) as u64).unwrap_or(u64::MAX);
    let mut buf = vec![0u8; 1 << 20];
    let (mut done, mut x, mut ev, mut ib) = (0u64, Vec::<Complex32>::new(), Vec::new(), Vec::<i8>::new());
    let (mut t_ddc, mut t_dec) = (0.0f64, 0.0f64);
    let mut p = Printer {
        dump: o.dump_voice,
        seen: Vec::new(),
        voice: Vec::new(),
        voice_n: 0,
        played: 0,
        data: 0,
        data_ok: 0,
        slow_text: 0,
        slow_other: 0,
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
        "summary: {secs:.1} s; transmissions {} (joined midway {}); candidates {}, valid headers {}, not valid {}; valid CCH {}, not valid {}; ends {}; voice frames {} (played {}); data units {} (valid {}); slow text messages {}, others {}",
        st.transmissions, st.late, st.candidates, st.headers, st.headers_bad, st.cch_ok, st.cch_bad, st.ends, p.voice_n, p.played, p.data, p.data_ok, p.slow_text, p.slow_other
    );
    println!("#dpstat;{};{};{};{};{};{};{};{};{};{};{}", st.transmissions, st.late, st.candidates, st.headers, st.headers_bad, st.cch_ok, st.cch_bad, st.ends, p.voice_n, p.played, p.data);
    println!(
        "CPU (clock, single thread): DDC from {:.1} MS/s to the channel {:.3} % of a core, dPMR decoder {:.3} % ({secs:.1} s); decoder memory {} kB",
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

/// The transmissions sent (`<file>.dpmr`: start;end;late;called;own;channel)
/// against what was found; the voice sent (`<file>.dpmrv`: time;bits)
/// against the frames decoded.
fn compare(path: &Path, seen: &Seen, voice: &[(f64, [u8; 72])]) -> Result<(), String> {
    let Ok(list) = std::fs::read_to_string(path.with_extension("dpmr")) else { return Ok(()) };
    let (mut sent, mut id_hdr, mut id2, mut wrong) = (0u32, 0u32, 0u32, 0u32);
    for l in list.lines() {
        let p: Vec<&str> = l.split(';').collect();
        if p.len() < 6 {
            continue;
        }
        let (Ok(ts), Ok(te)) = (p[0].parse::<f64>(), p[1].parse::<f64>()) else { continue };
        let (Ok(called), Ok(own), Ok(ch)) = (u32::from_str_radix(p[3], 16), u32::from_str_radix(p[4], 16), p[5].parse::<usize>()) else { continue };
        sent += 1;
        let (mut hdr, mut first, mut bad) = (false, None::<f64>, false);
        for (t, i, header) in seen.iter().filter(|(t, _, _)| *t >= ts - 0.1 && *t <= te + 0.15) {
            if i.called.is_some_and(|c| c != called) || i.own.is_some_and(|c| c != own) || i.channel.is_some_and(|c| c != ch) {
                bad = true;
            }
            if i.called == Some(called) && i.own == Some(own) {
                hdr |= *header;
                first = Some(first.map_or(*t, |f: f64| f.min(*t)));
            }
        }
        id_hdr += hdr as u32;
        id2 += first.is_some_and(|t| t <= ts + 2.0) as u32;
        wrong += bad as u32;
    }
    println!(
        "synthetic dPMR: sent {sent}; identity from the header {id_hdr} ({:.1} %); identity within 2 s from the start {id2} ({:.1} %); transmissions with a wrong identity or channel {wrong}",
        100.0 * id_hdr as f64 / sent.max(1) as f64,
        100.0 * id2 as f64 / sent.max(1) as f64
    );
    println!("#dpcmp;{sent};{id_hdr};{id2};{wrong}");
    let Ok(vlist) = std::fs::read_to_string(path.with_extension("dpmrv")) else { return Ok(()) };
    let mut sent_v: Vec<(f64, String)> = Vec::new();
    for l in vlist.lines() {
        let mut it = l.split(';');
        if let (Some(Ok(t)), Some(b)) = (it.next().map(str::parse::<f64>), it.next()) {
            sent_v.push((t, b.to_string()));
        }
    }
    let (mut matched, mut exact) = (0u64, 0u64);
    let mut j = 0;
    for (t, b) in &sent_v {
        while j < voice.len() && voice[j].0 < t - 0.008 {
            j += 1;
        }
        if j < voice.len() && (voice[j].0 - t).abs() <= 0.008 {
            matched += 1;
            exact += (dpmr::bits_text(&voice[j].1) == *b) as u64;
            j += 1;
        }
    }
    println!(
        "voice: sent {} voice frames of 20 ms, found {matched} ({:.1} %), with all 72 bits right {exact} ({:.2} %)",
        sent_v.len(),
        100.0 * matched as f64 / sent_v.len().max(1) as f64,
        100.0 * exact as f64 / sent_v.len().max(1) as f64
    );
    println!("#dpvcmp;{};{matched};{exact}", sent_v.len());
    Ok(())
}

// ------------------------------------------------------------------ synthetic

/// The voice frames of a synthetic recording.
enum VoiceSource {
    Random(Rng),
    Tone,
    Frames(Vec<u64>, usize),
}

impl VoiceSource {
    fn next(&mut self) -> [u8; 72] {
        match self {
            VoiceSource::Random(r) => {
                let mut f = [0u8; 72];
                let (a, b) = (r.next_u64(), r.next_u64());
                for (i, x) in f.iter_mut().enumerate() {
                    *x = (if i < 64 { a >> i } else { b >> (i - 64) } & 1) as u8;
                }
                f
            }
            VoiceSource::Tone => ambe::encode_frame(etere_dsp::nx::synth::TONE_49),
            VoiceSource::Frames(v, i) => {
                let b = v[*i % v.len()];
                *i += 1;
                ambe::encode_frame(b)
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
        out.push(etere_dsp::ysf::vd2_from_vectors(&info));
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

/// The reference of the voice played: the frames sent that the voice rule
/// passes, through the decoder of the vocoder with no radio in between, then
/// the digital worker's own chain (8 -> 48 kHz, voice level), at their
/// times.
#[cfg(feature = "vocoder")]
fn voice_ref(path: &Path, frames: &[(f64, [u8; 72])]) -> Result<(), String> {
    use blip25_vocoder::vocoder::{FrameStatus, Rate, Vocoder};
    let mut v = Vocoder::new(Rate::HalfRate3600x2450);
    let mut up = etere_dsp::Resampler::new(8_000.0, etere_dsp::AUDIO_RATE, 3_800.0);
    let mut level = crate::engine::voicelevel::VoiceLevel::new();
    let (mut pcm, mut o48, mut all) = (Vec::new(), Vec::new(), Vec::new());
    for (t, b) in frames {
        pcm.clear();
        let f = ambe::decode_frame(b);
        let s = v.decode_info(&f.vectors(), FrameStatus::new(0, false)).map_err(|e| format!("{e:?}"))?;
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
fn voice_ref(_path: &Path, _frames: &[(f64, [u8; 72])]) -> Result<(), String> {
    Err("--voice-ref wants the vocoder feature".into())
}

/// The transmission `k` of a synthetic recording.
fn spec_of(o: &Opts, k: u32, rng: &mut Rng) -> TxSpec {
    let group = if o.group_a { Group::A } else { Group::B };
    let ch = dpmr::channel_code_index(group, o.channel);
    let (called, own) = if o.group_a {
        let c = 1 + (k * 37 + 76) % 254;
        (c << 16 | 0xFFFF, c << 16 | 0xFFFF)
    } else {
        synth::invented_b(k)
    };
    let frame_s = dpmr::FRAME_BITS as f64 / dpmr::BIT_RATE;
    let sf = (((o.each_s - 0.1) / (4.0 * frame_s)).round() as usize).max(1);
    let mut s = TxSpec::voice(called, own, ch, sf);
    let mode = match o.mode {
        Mode::Mixed => [Mode::Data1, Mode::Data2, Mode::Connect, Mode::Slow][k as usize % 4],
        m => m,
    };
    match mode {
        Mode::Voice => {}
        Mode::Slow => {
            s.hi.mode = dpmr::M_VOICE_SLD;
            s.slow_text = o.text.as_bytes().to_vec();
        }
        Mode::Data1 => s.hi.mode = dpmr::M_DATA1,
        Mode::Data2 => s.hi.mode = dpmr::M_DATA2,
        Mode::Connect => {
            s.hi.ht = dpmr::HT_CONNECT;
            s.superframes = 0;
        }
        Mode::Mixed => unreachable!("resolved above"),
    }
    if o.mode == Mode::Mixed && mode == Mode::Slow {
        s.end = Some(EndInfo { et: 1, arq: 1, stat: o.status.unwrap_or(21), ..EndInfo::default() });
    } else if let Some(st) = o.status {
        s.end = Some(EndInfo { et: 1, stat: st, ..EndInfo::default() });
    }
    if o.late && s.superframes > 0 {
        // A random first frame within the first two superframes.
        s.late_from = Some((rng.next_u64() % 8) as usize);
        s.superframes += 2;
    }
    s
}

/// A synthetic recording: HackRF format (8-bit IQ, 2 MS/s), white noise of
/// 20 counts per component, `count` transmissions of about `each_s` s at
/// `ebn0` dB, `gap_s` apart, on `--vfo` (446.103125 MHz by default) plus
/// `--offset` Hz. Also `<file>.meta`, `<file>.dpmr` and `<file>.dpmrv`.
fn make_iq(o: &Opts) -> Result<(), String> {
    let path = o.make_iq.as_ref().ok_or("--make-iq missing")?;
    let (rate, sigma) = (2_000_000.0, 20.0);
    let centre = o.centre_hz;
    let vfo = o.vfo_hz.unwrap_or(446.103_125e6);
    if (vfo - centre).abs() > 0.45 * rate {
        return Err("--vfo outside the recording".into());
    }
    let mut source = match o.voice.as_str() {
        "casuale" | "random" => VoiceSource::Random(Rng(0x5F5F_0000 + o.first as u64)),
        "tono" | "tone" => VoiceSource::Tone,
        f => VoiceSource::Frames(encode_wav(Path::new(f))?, 0),
    };
    let amp = synth::amplitude_for(rate, sigma, o.ebn0);
    let mut m = synth::modulator(rate, vfo - centre + o.offset_hz, amp);
    let mut rng = Rng(0x0D9A_0000 + o.first as u64 * 7919 + (o.ebn0 * 10.0) as u64 * 31 + (o.offset_hz + 10_000.0) as u64 + o.late as u64 * 13);
    let mut f = std::io::BufWriter::new(std::fs::File::create(path).map_err(|e| format!("{}: {e}", path.display()))?);
    let (mut list, mut vlist) = (String::new(), String::new());
    let mut sent_voice: Vec<(f64, [u8; 72])> = Vec::new();
    let (mut x, mut bytes, mut n) = (Vec::<Complex32>::new(), Vec::<u8>::new(), 0u64);
    let mut noise = Rng(0x5EED_D000 + o.first as u64);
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
    for k in o.first..o.first + o.count {
        let spec = spec_of(o, k, &mut rng);
        let tx = synth::tx_bits(&spec, &mut || source.next(), &mut rng);
        let ts = (n as usize + x.len()) as f64 / rate;
        let te = ts + tx.bits.len() as f64 / dpmr::BIT_RATE;
        list.push_str(&format!("{ts:.4};{te:.4};{};{:06X};{:06X};{};{};{}\n", spec.late_from.is_some() as u8, spec.hi.called, spec.hi.own, spec.channel, spec.hi.mode, spec.hi.ht));
        // The reference holds the frames the receiver plays: those the
        // voice rule passes, judged per transmission as on the air.
        let mut judge = dpmr::VoiceJudge::default();
        for (tv, b) in &tx.voice {
            vlist.push_str(&format!("{:.4};{}\n", ts + tv, dpmr::bits_text(b)));
            if judge.frame(&ambe::decode_frame(b)) {
                sent_voice.push((ts + tv, *b));
            }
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
    if !x.is_empty() {
        flush(&mut x, &mut n)?;
    }
    drop(flush);
    f.flush().map_err(|e| e.to_string())?;
    let secs = n as f64 / rate;
    let meta = format!(
        "centre_hz={centre:.0}\nrate={rate:.0}\nlna=0\nvga=0\namp=0\nvfo_hz={vfo:.0}\nseconds={secs:.3}\nbytes={}\ndropped_blocks=0\nunix_time=0\nsynthetic=dpmr {:?} ebn0 {} dB, offset {} Hz, {} transmissions{}\n",
        2 * n,
        o.mode,
        o.ebn0,
        o.offset_hz,
        o.count,
        if o.late { ", late entry" } else { "" }
    );
    std::fs::write(path.with_extension("meta"), meta).map_err(|e| e.to_string())?;
    std::fs::write(path.with_extension("dpmr"), list).map_err(|e| e.to_string())?;
    std::fs::write(path.with_extension("dpmrv"), vlist).map_err(|e| e.to_string())?;
    if let Some(r) = o.voice_ref.as_ref() {
        voice_ref(r, &sent_voice)?;
    }
    println!(
        "synthetic dPMR: {} transmissions {:?} in {} ({secs:.1} s, 2 MS/s, centre {:.4} MHz, channel {:.6} MHz {:+.0} Hz, Eb/N0 {} dB, amplitude {amp:.2} counts, noise {sigma} counts{})",
        o.count,
        o.mode,
        path.display(),
        centre / 1e6,
        vfo / 1e6,
        o.offset_hz,
        o.ebn0,
        if o.late { ", joined midway" } else { "" }
    );
    Ok(())
}

#[cfg(all(test, feature = "vocoder"))]
mod tests {
    use etere_dsp::dmr::ambe;
    use etere_dsp::dpmr::VoiceJudge;

    /// Frames from the vocoder's encoder (a sweep, then silence) pass the
    /// voice rule from the third.
    #[test]
    fn vocoder_frames_pass_the_voice_rule() {
        use blip25_vocoder::vocoder::{Rate, Vocoder};
        let mut v = Vocoder::new(Rate::HalfRate3600x2450);
        let mut j = VoiceJudge::default();
        let mut played = 0;
        for k in 0..100 {
            let mut pcm = [0i16; 160];
            for (i, p) in pcm.iter_mut().enumerate() {
                let t = (k * 160 + i) as f64 / 8000.0;
                *p = if k < 70 { (8000.0 * (2.0 * std::f64::consts::PI * (300.0 + 20.0 * k as f64) * t).sin()) as i16 } else { 0 };
            }
            let info = v.encode_info(&pcm).expect("encode");
            let f = ambe::encode_frame(etere_dsp::ysf::vd2_from_vectors(&info));
            played += j.frame(&ambe::decode_frame(&f)) as u32;
        }
        assert_eq!(played, 98);
    }
}
