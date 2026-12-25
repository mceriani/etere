//! `--p25-test`: P25 phase 1 of an IQ recording: one line per event, machine
//! lines beginning with `#p25`, counts and CPU. With `--dump-voice` one line
//! per voice frame as received; with `--wav-out` the voice of the clear
//! transmissions through the vocoder (feature `vocoder`), 8 kHz mono, one
//! after the other.
//!
//! `etere --p25-test --iq-file <f.iq> --vfo <MHz> [--start s] [--seconds N] [--wav-out f.wav] [--dump-voice]`

use crate::engine::digital::RepeatFilter;
use etere_dsp::digital::WORK_RATE;
use etere_dsp::p25::decoder::{EndReason, Raw};
use etere_dsp::p25::{Cipher, Control, Note, P25Decoder, P25Event, Packet, Talk};
use etere_dsp::{Complex32, Ddc};
use std::io::{Read, Seek, SeekFrom};
use std::path::PathBuf;
use std::process::ExitCode;
use std::time::Instant;

#[derive(Default)]
struct Opts {
    iq: PathBuf,
    vfo_hz: f64,
    start: f64,
    seconds: Option<f64>,
    wav_out: Option<PathBuf>,
    dump_voice: bool,
}

fn parse(args: &[String]) -> Result<Opts, String> {
    let mut o = Opts::default();
    let (mut iq, mut vfo) = (None, None);
    let mut it = args.iter();
    while let Some(a) = it.next() {
        let mut value = || it.next().cloned().ok_or_else(|| format!("{a}: missing value"));
        let num = |v: String| v.replace(',', ".").parse::<f64>().map_err(|_| format!("{a}: invalid value"));
        match a.as_str() {
            "--p25-test" | "--no-log" => {}
            "--iq-file" => iq = Some(PathBuf::from(value()?)),
            "--vfo" => vfo = Some(num(value()?)? * 1e6),
            "--start" => o.start = num(value()?)?.max(0.0),
            "--seconds" => o.seconds = Some(num(value()?)?),
            "--wav-out" => o.wav_out = Some(PathBuf::from(value()?)),
            "--dump-voice" => o.dump_voice = true,
            other => return Err(format!("invalid option with --p25-test: {other}")),
        }
    }
    let (Some(iq), Some(vfo)) = (iq, vfo) else { return Err("--p25-test wants --iq-file <file> --vfo <MHz>".into()) };
    if o.wav_out.is_some() && !cfg!(feature = "vocoder") {
        return Err("--wav-out wants the vocoder feature".into());
    }
    Ok(Opts { iq, vfo_hz: vfo, ..o })
}

pub fn run(args: &[String]) -> ExitCode {
    let o = match parse(args) {
        Ok(o) => o,
        Err(e) => {
            eprintln!("etere: {e}");
            return ExitCode::from(2);
        }
    };
    match run_iq(&o) {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            println!("ERROR: {e}");
            ExitCode::from(2)
        }
    }
}

// ------------------------------------------------------------------ texts

/// "from 7654321 to group 1234"; a transmission that has not said it yet.
pub fn who(t: &Talk) -> String {
    match t.who() {
        w if w.is_empty() => "identity not received yet".into(),
        w => w,
    }
}

/// "emergency · voice", "encrypted (AES) · key 0A0B".
pub fn state(t: &Talk) -> String {
    let s = match t.cipher {
        Cipher::Clear if !cfg!(feature = "vocoder") => "clear voice (vocoder not built in)".into(),
        c => c.text(),
    };
    if t.emergency {
        format!("emergency · {s}")
    } else {
        s
    }
}

fn talk_text(t: &Talk) -> String {
    format!("{} · {} · NAC {:03X}", who(t), state(t), t.nac)
}

/// The message of a data packet: who, what and how long, never the content.
fn packet_note(head: &[u8; 12], crc_ok: bool) -> Note {
    let p = Packet::parse(head);
    let unit = p.unit.to_string();
    let (from, to) = if p.outbound { (String::new(), unit) } else { (unit, String::new()) };
    let mut text = p.text();
    if p.octets().is_some() && !crc_ok {
        text.push_str(", not received whole");
    }
    Note::Traffic { from, to, text }
}

/// What to say of the decoder's events, here and live.
#[derive(Default)]
pub struct Teller {
    pub control: Control,
    /// The transmission's line last given.
    last: String,
}

impl Teller {
    /// Lines of a transmission.
    pub fn line(&mut self, e: &P25Event) -> Option<String> {
        match e {
            P25Event::Start { talk, header, .. } => {
                self.last = talk_text(talk);
                Some(format!("P25 · {}: {}", if *header { "transmission start" } else { "transmission joined midway" }, self.last))
            }
            P25Event::Talk { talk, .. } => {
                let t = talk_text(talk);
                (t != self.last).then(|| {
                    self.last = t;
                    format!("P25 · {}", self.last)
                })
            }
            P25Event::End { talk, reason, duration, frames, .. } => Some(format!(
                "P25 · transmission end: {} · {}: {duration:.1} s, {frames} voice frames of 20 ms · {}",
                who(talk),
                state(talk),
                match reason {
                    EndReason::Terminator => "regular end",
                    EndReason::SyncLost => "signal lost",
                    EndReason::NewUnit => "another transmission",
                    EndReason::EndOfInput => "end of the recording",
                }
            )),
            _ => None,
        }
    }

    /// What the control messages and the packets tell.
    pub fn notes(&mut self, e: &P25Event) -> Vec<Note> {
        match e {
            P25Event::Message { block, .. } => self.control.apply(block),
            P25Event::Packet { head, crc_ok, .. } => vec![packet_note(head, *crc_ok)],
            _ => Vec::new(),
        }
    }
}

// ------------------------------------------------------------------ recording

fn meta_value(meta: &str, key: &str) -> Option<f64> {
    meta.lines().find_map(|l| l.strip_prefix(key)?.strip_prefix('=')?.trim().parse().ok())
}

fn hex(b: &[u8]) -> String {
    b.iter().map(|v| format!("{v:02x}")).collect()
}

#[derive(Default)]
struct Printer {
    dump: bool,
    teller: Teller,
    repeats: RepeatFilter,
    /// Messages not interpreted: line and count.
    counted: Vec<(String, u32)>,
    messages: u32,
    packets: u32,
    #[cfg(feature = "vocoder")]
    voice: Option<(blip25_vocoder::vocoder::Vocoder, Vec<f32>)>,
}

impl Printer {
    fn event(&mut self, e: &P25Event, start: f64) {
        let t = e.time() + start;
        if let Some(l) = self.teller.line(e) {
            println!("{t:9.3} s  {l}");
        }
        let mut lines = Vec::new();
        for n in self.teller.notes(e) {
            match &n {
                Note::System(_) => lines.push(n.line()),
                Note::Traffic { .. } => self.repeats.admit(t, &n.line(), &mut lines),
                Note::Counted { n: 1, .. } => {
                    lines.push(n.line());
                    self.counted.push((n.line(), 1));
                }
                Note::Counted { n: k, .. } => {
                    let l = n.line();
                    if let Some(c) = self.counted.iter_mut().find(|c| c.0 == l) {
                        c.1 = *k;
                    }
                }
            }
        }
        for l in lines {
            println!("{t:9.3} s  {l}");
        }
        match e {
            P25Event::Raw { raw, .. } => match raw {
                Raw::Header { nac, mfid, alg, key, group } => println!("#p25hdr;{t:.3};{nac:03x};{mfid:02x};{alg:02x};{key:04x};{group:04x}"),
                Raw::LinkControl(lc) => println!("#p25lc;{t:.3};{}", hex(lc)),
                Raw::Encryption(es) => println!("#p25es;{t:.3};{}", hex(es)),
                Raw::Voice(f) if self.dump => println!("#p25v;{t:.3};{}", f.iter().map(|d| (b'0' + d) as char).collect::<String>()),
                Raw::Voice(_) => {}
                Raw::End(lc) => println!("#p25end;{t:.3};{}", lc.map_or("-".into(), |lc| hex(&lc))),
            },
            P25Event::Message { block, .. } => {
                self.messages += 1;
                println!("#p25tsbk;{t:.3};{}", hex(block));
            }
            P25Event::Packet { head, crc_ok, .. } => {
                self.packets += 1;
                println!("#p25pdu;{t:.3};{};{};{}", hex(head), Packet::parse(head).blocks, *crc_ok as u8);
            }
            #[cfg(feature = "vocoder")]
            P25Event::Start { .. } => {
                // Every transmission from the vocoder's initial state.
                if let Some((v, _)) = self.voice.as_mut() {
                    v.reset();
                }
            }
            #[cfg(feature = "vocoder")]
            P25Event::Voice { frame, .. } => {
                if let Some((v, pcm)) = self.voice.as_mut() {
                    // `wav_bytes` multiplies by the same 32767.
                    pcm.extend(decode(v, frame.as_ref()).map(|x| x as f32 / 32767.0));
                }
            }
            _ => {}
        }
    }
}

/// One full-rate voice frame (`None`: lost) as 20 ms of sound at 8 kHz.
#[cfg(feature = "vocoder")]
pub fn decode(v: &mut blip25_vocoder::vocoder::Vocoder, frame: Option<&etere_dsp::p25::decoder::VoiceFrame>) -> [i16; 160] {
    let mut pcm = [0; 160];
    let r = match frame {
        Some(f) => v.decode_into(&std::array::from_fn::<u8, 18, _>(|k| f[4 * k..4 * k + 4].iter().fold(0, |b, d| b << 2 | d)), &mut pcm),
        None => v.decode_with_status_into(&[0; 18], blip25_vocoder::vocoder::FrameStatus::LOST, &mut pcm),
    };
    debug_assert!(r.is_ok(), "a frame of 18 octets");
    pcm
}

fn run_iq(o: &Opts) -> Result<(), String> {
    let path = &o.iq;
    let fail = |e: std::io::Error| format!("{}: {e}", path.display());
    let meta_path = path.with_extension("meta");
    let meta = std::fs::read_to_string(&meta_path).map_err(|e| format!("{}: {e}", meta_path.display()))?;
    let centre = meta_value(&meta, "centre_hz").ok_or("metadata without centre_hz")?;
    let rate = meta_value(&meta, "rate").ok_or("metadata without rate")?;
    let vfo = o.vfo_hz;
    if (vfo - centre).abs() > 0.45 * rate {
        return Err(format!("{:.4} MHz is outside the recording (centre {:.4} MHz, {:.1} MS/s)", vfo / 1e6, centre / 1e6, rate / 1e6));
    }
    let mut ddc = Ddc::new(rate, WORK_RATE, vfo - centre);
    let mut dec = P25Decoder::new(ddc.output_rate());
    dec.raw = true;
    println!("P25 from {}: {:.4} MHz (centre {:.4} MHz, {:.1} MS/s, channel at {:.0} Hz)", path.display(), vfo / 1e6, centre / 1e6, rate / 1e6, ddc.output_rate());
    let mut f = std::fs::File::open(path).map_err(fail)?;
    f.seek(SeekFrom::Start((o.start * rate) as u64 * 2)).map_err(fail)?;
    let limit = o.seconds.map_or(u64::MAX, |s| (s * rate) as u64 * 2);
    let mut buf = vec![0u8; 1 << 20];
    let (mut done, mut x, mut ev, mut ib) = (0u64, Vec::<Complex32>::new(), Vec::new(), Vec::<i8>::new());
    let (mut t_ddc, mut t_dec) = (0.0f64, 0.0f64);
    let mut p = Printer {
        dump: o.dump_voice,
        #[cfg(feature = "vocoder")]
        voice: o.wav_out.as_ref().map(|_| (blip25_vocoder::vocoder::Vocoder::new(blip25_vocoder::vocoder::Rate::FullRate7200x4400), Vec::new())),
        ..Printer::default()
    };
    while done < limit {
        let want = (limit - done).min(buf.len() as u64) as usize;
        let n = f.read(&mut buf[..want]).map_err(fail)?;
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
    for (l, n) in &p.counted {
        println!("summary: {l}: {n}");
    }
    println!(
        "summary: {secs:.1} s; transmissions {} (joined midway {}); candidates {}, units {}, missed {}; Reed-Solomon words read {}, not read {}; messages {}, blocks not valid {}; packets {}; voice frames {}, for the vocoder {}",
        st.transmissions, st.late, st.candidates, st.units, st.missed, st.rs_ok, st.rs_bad, p.messages, st.crc_bad, p.packets, st.voice, st.played
    );
    let pct = |t: f64| 100.0 * t / secs.max(1e-9);
    println!(
        "CPU (clock, single thread): DDC from {:.1} MS/s to the channel {:.3} % of a core, P25 decoder with its front end {:.3} % ({secs:.1} s); decoder memory {} kB",
        rate / 1e6,
        pct(t_ddc),
        pct(t_dec),
        dec.heap_bytes() / 1024
    );
    #[cfg(feature = "vocoder")]
    if let (Some(w), Some((_, pcm))) = (o.wav_out.as_ref(), p.voice.as_ref()) {
        std::fs::write(w, crate::listen::wav_bytes(pcm, 8_000)).map_err(|e| format!("{}: {e}", w.display()))?;
        println!("voice: {:.2} s at 8 kHz in {}", pcm.len() as f64 / 8000.0, w.display());
    }
    Ok(())
}
