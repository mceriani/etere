//! `--rtty-test`: radioteletype in an IQ recording (command line only), the
//! synthetic table and the noise check.
//!
//! `etere --rtty-test --iq-file <f.iq> --vfo MHz [--start s] [--seconds N] [--reverse] [--usos]`
//! `etere --rtty-test --synth [table|fade|all] [--chars N]`
//! `etere --rtty-test --noise <s>`

use etere_dsp::cw::synth::{align, Rng};
use etere_dsp::rtty::synth::{codes, half_bits, random_text, Fsk};
use etere_dsp::rtty::ita2::Shift;
use etere_dsp::rtty::{Acquired, RttyDecoder, Status};
use etere_dsp::{Complex32, Ddc};
use std::io::{Read, Seek, SeekFrom};
use std::path::PathBuf;
use std::process::ExitCode;
use std::time::Instant;

/// Rate of the slice (Hz).
const SLICE_RATE: f64 = 4000.0;
/// Tuning error accepted around the VFO for the centre of the pair (Hz).
const TUNE_HZ: f64 = 300.0;

#[derive(Default)]
struct Opts {
    iq: Option<PathBuf>,
    vfo_hz: Option<f64>,
    start: f64,
    seconds: Option<f64>,
    reverse: bool,
    usos: bool,
    synth: Option<String>,
    chars: Option<usize>,
    noise_s: Option<f64>,
    debug: bool,
    mem: bool,
}

fn parse(args: &[String]) -> Result<Opts, String> {
    let mut o = Opts::default();
    let mut it = args.iter().peekable();
    let num = |v: &str, name: &str| v.replace(',', ".").parse::<f64>().map_err(|_| format!("{name}: invalid value: {v}"));
    while let Some(a) = it.next() {
        let mut value = |name: &str| it.next().cloned().ok_or_else(|| format!("{name}: missing value"));
        match a.as_str() {
            "--rtty-test" | "--no-log" => {}
            "--iq-file" => o.iq = Some(PathBuf::from(value("--iq-file")?)),
            "--vfo" => o.vfo_hz = Some(num(&value("--vfo")?, "--vfo")? * 1e6),
            "--start" => o.start = num(&value("--start")?, "--start")?,
            "--seconds" => o.seconds = Some(num(&value("--seconds")?, "--seconds")?),
            "--reverse" => o.reverse = true,
            "--usos" => o.usos = true,
            "--synth" => {
                let v = match it.peek() {
                    Some(s) if !s.starts_with("--") => it.next().cloned().unwrap_or_default(),
                    _ => "all".to_string(),
                };
                o.synth = Some(v);
            }
            "--chars" => o.chars = Some(num(&value("--chars")?, "--chars")? as usize),
            "--noise" => o.noise_s = Some(num(&value("--noise")?, "--noise")?),
            "--debug" => o.debug = true,
            "--mem" => o.mem = true,
            other => return Err(format!("invalid option with --rtty-test: {other}")),
        }
    }
    if o.synth.is_none() && o.noise_s.is_none() && !o.mem && (o.iq.is_none() || o.vfo_hz.is_none()) {
        return Err("--rtty-test wants --iq-file <file.iq> --vfo <MHz>, or --synth, or --noise <s>".into());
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
    let r = if o.mem {
        run_mem()
    } else if let Some(w) = o.synth.clone() {
        run_synth(&o, &w)
    } else if let Some(s) = o.noise_s {
        run_noise(&o, s)
    } else {
        run_iq(&o)
    };
    match r {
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

fn fmt_baud(b: f64) -> String {
    if b <= 0.0 {
        "-".into()
    } else if (b - 45.45).abs() < 0.01 {
        "45,45".into()
    } else {
        format!("{b:.0}")
    }
}

fn fmt_stop(s: f64) -> String {
    format!("{s:.1}")
}

fn describe(st: &Status, vfo: f64) -> String {
    let tones = |a: &Acquired| {
        format!(
            "tones {:.6} / {:.6} MHz, shift {:.0} Hz (family {:.0} Hz), tone correlation {:.2}, level {:.1} dB",
            (vfo + a.f_lo) / 1e6,
            (vfo + a.f_hi) / 1e6,
            a.shift(),
            a.family(),
            a.rho,
            a.level_db
        )
    };
    match st {
        Status::Nothing => "no rtty (no pair of tones keyed in opposition)".into(),
        Status::TooWeak(a) if a.baud <= 0.0 => format!(
            "rtty, speed not measurable, {:.0} Hz, too weak to read ({}; speed lines below the threshold)",
            a.shift(),
            tones(a)
        ),
        Status::TooWeak(a) => format!(
            "rtty {} Bd, {:.0} Hz, too weak to read ({}; speed lines {:.2}, other speed {:.2})",
            fmt_baud(a.baud),
            a.shift(),
            tones(a),
            a.score,
            a.score_other
        ),
        Status::Reading(a) => format!(
            "rtty {} Bd, {:.0} Hz, reading ({}; speed lines {:.2}, other speed {:.2})",
            fmt_baud(a.baud),
            a.shift(),
            tones(a),
            a.score,
            a.score_other
        ),
    }
}

fn run_iq(o: &Opts) -> Result<(), String> {
    let path = o.iq.clone().ok_or("--iq-file missing")?;
    let vfo = o.vfo_hz.ok_or("--vfo missing")?;
    let meta_path = path.with_extension("meta");
    let meta = std::fs::read_to_string(&meta_path).map_err(|e| format!("{}: {e}", meta_path.display()))?;
    let centre = meta_value(&meta, "centre_hz").ok_or("meta without centre_hz")?;
    let rate = meta_value(&meta, "rate").ok_or("meta without rate")?;
    let mut f = std::fs::File::open(&path).map_err(|e| format!("{}: {e}", path.display()))?;
    let len = f.metadata().map_err(|e| e.to_string())?.len();
    let skip = ((o.start.max(0.0) * rate) as u64 * 2).min(len);
    f.seek(SeekFrom::Start(skip)).map_err(|e| e.to_string())?;
    let mut left = len - skip;
    if let Some(s) = o.seconds {
        left = left.min((s * rate) as u64 * 2);
    }
    let mut ddc = Ddc::new(rate, SLICE_RATE, vfo - centre);
    let fs = ddc.output_rate();
    let mut dec = RttyDecoder::new(fs, 0.0, TUNE_HZ, o.reverse);
    dec.set_usos(o.usos);
    println!(
        "rtty: {} centre {:.6} MHz, VFO {:.6} MHz, centre of the tones searched within +-{TUNE_HZ:.0} Hz, slice {fs:.0} Hz, mark = {} tone",
        path.display(),
        centre / 1e6,
        vfo / 1e6,
        if o.reverse { "low (--reverse)" } else { "high" }
    );
    let mut bytes = vec![0u8; 1 << 18];
    let mut iq = vec![0i8; 1 << 18];
    let mut slice = Vec::with_capacity(1 << 14);
    let mut text = String::new();
    let (mut t_ddc, mut t_dec) = (0.0f64, 0.0f64);
    let mut samples = 0u64;
    let mut next_dbg = 5.0;
    while left > 0 {
        let want = (left as usize).min(bytes.len()) & !1;
        let mut got = 0;
        while got < want {
            let n = f.read(&mut bytes[got..want]).map_err(|e| e.to_string())?;
            if n == 0 {
                break;
            }
            got += n;
        }
        let got = got & !1;
        if got == 0 {
            break;
        }
        left -= got as u64;
        for (d, &s) in iq.iter_mut().zip(&bytes[..got]) {
            *d = s as i8;
        }
        let t0 = Instant::now();
        slice.clear();
        ddc.process(&iq[..got], &mut slice);
        let t1 = Instant::now();
        dec.process(&slice, &mut text);
        t_dec += t1.elapsed().as_secs_f64();
        t_ddc += (t1 - t0).as_secs_f64();
        samples += slice.len() as u64;
        let now = samples as f64 / fs;
        if o.debug && now >= next_dbg {
            next_dbg += 5.0;
            println!("#dbg;{now:.0} s;{};quality {:.2}", describe(&dec.status(), vfo), dec.framer().quality());
            let (rej, keyed) = dec.acquirer().diagnostics();
            let a = dec.acquired();
            println!(
                "#acq;{now:.0};pair {:?};rho {:?};discarded {:?};keyed tones {:?}",
                a.map(|a| (a.f_lo.round(), a.f_hi.round())),
                a.map(|a| (a.rho, a.rho_s)),
                rej.iter().map(|p| (p.0.round(), p.1.round())).collect::<Vec<_>>(),
                keyed.iter().map(|f| f.round()).collect::<Vec<_>>()
            );
        }
    }
    let secs = samples as f64 / fs;
    let st = dec.status();
    println!("{}", describe(&st, vfo));
    let fr = dec.framer();
    println!(
        "characters read {} (with good framing {}), shown {}; stop bits measured {}",
        fr.received,
        fr.framed,
        fr.shown,
        dec.stop_bits().map(fmt_stop).unwrap_or_else(|| "-".into())
    );
    let visible: usize = text.chars().filter(|c| !c.is_whitespace()).count();
    if let Some(a) = dec.acquired() {
        println!(
            "#rtty;{:.1};{};{};{:.2};{:.2};{};{};{};{}",
            a.shift(),
            fmt_baud(a.baud).replace(',', "."),
            if a.stop > 0.0 { format!("{}", a.stop) } else { "-".into() },
            a.rho,
            a.score,
            visible,
            fr.received,
            fr.framed,
            match st {
                Status::Nothing => "nothing",
                Status::TooWeak(_) => "weak",
                Status::Reading(_) => "reading",
            }
        );
    } else {
        println!("#rtty;-;-;-;-;-;{visible};{};{};nothing", fr.received, fr.framed);
    }
    println!("TEXT:");
    for l in text.lines().filter(|l| !l.trim().is_empty()) {
        println!("    {}", l.trim());
    }
    println!("#chars;{visible}");
    println!(
        "CPU (clock, single thread): DDC from {:.1} MS/s to the slice {:.3} % of a core, decoder {:.3} % ({:.1} s of recording)",
        rate / 1e6,
        100.0 * t_ddc / secs.max(1e-9),
        100.0 * t_dec / secs.max(1e-9),
        secs
    );
    println!("#cpu;{:.4};{:.4}", 100.0 * t_ddc / secs.max(1e-9), 100.0 * t_dec / secs.max(1e-9));
    Ok(())
}

/// Heap held by one decoder after 60 s of a synthetic signal.
fn run_mem() -> Result<(), String> {
    let mut rng = Rng(3);
    let text = random_text(&mut rng, 300);
    let mut gen = Fsk::new(half_bits(&codes(&text), 1.5, 10), SLICE_RATE, 45.45, -85.0, 85.0, Some(14.0), 4);
    let mut dec = RttyDecoder::new(SLICE_RATE, 0.0, TUNE_HZ, false);
    let mut buf = Vec::new();
    let mut out = String::new();
    let mut t = 0.0;
    while gen.fill(&mut buf, 4000) && t < 60.0 {
        dec.process(&buf, &mut out);
        t += 1.0;
    }
    let b = dec.heap_bytes();
    println!("memory of the rtty decoder (slice {SLICE_RATE:.0} Hz, 60 s): {:.0} kB on the heap", b as f64 / 1024.0);
    println!("{}", if b <= 2 << 20 { "MEM OK" } else { "MEM TOO MUCH" });
    Ok(())
}

fn run_noise(o: &Opts, seconds: f64) -> Result<(), String> {
    let fs = SLICE_RATE;
    let mut dec = RttyDecoder::new(fs, 0.0, TUNE_HZ, o.reverse);
    let mut rng = Rng(0x0dd_ba11);
    let mut text = String::new();
    let mut buf = Vec::with_capacity(4096);
    let total = (seconds * fs) as u64;
    let mut done = 0u64;
    while done < total {
        buf.clear();
        let n = (total - done).min(4096) as usize;
        for _ in 0..n {
            let (a, b) = rng.gauss();
            buf.push(Complex32::new((a * 0.01) as f32, (b * 0.01) as f32));
        }
        dec.process(&buf, &mut text);
        done += n as u64;
    }
    let visible: usize = text.chars().filter(|c| !c.is_whitespace()).count();
    println!("noise: {seconds:.0} s at {fs:.0} Hz: {}; characters shown {visible}", describe(&dec.status(), 0.0));
    println!("#chars;{visible}");
    Ok(())
}

/// Sends a synthetic signal through the decoder; returns the text shown,
/// the final status and the 5-bit codes behind the text.
fn decode_synth(mut gen: Fsk, centre: f64) -> (String, Status, Vec<u8>) {
    let fs = SLICE_RATE;
    let mut dec = RttyDecoder::new(fs, centre, TUNE_HZ, false);
    dec.log_codes();
    let mut buf = Vec::with_capacity(4096);
    let mut out = String::new();
    while gen.fill(&mut buf, 4096) {
        dec.process(&buf, &mut out);
    }
    // End of the recording: half a second of silence lets the reader see
    // the half bit after the last stop bit, as it would on the air.
    buf.clear();
    buf.resize((0.5 * fs) as usize, Complex32::new(0.0, 0.0));
    dec.process(&buf, &mut out);
    (out, dec.status(), dec.shown_codes().to_vec())
}

/// Textbook reference on the same signal (same noise, same fade): the
/// generator's exact tone frequencies and bit timing, each data bit
/// integrated over exactly one bit on both tones, the larger envelope wins
/// (theory for non-coherent FSK: bit errors 0.5 exp(-S/N / 2)). Returns the
/// code decided for each character sent.
fn reference_codes(mut gen: Fsk, n_codes: usize, stop: f64, baud: f64, f_lo: f64, f_hi: f64) -> Vec<u8> {
    let fs = SLICE_RATE;
    let mut x = Vec::new();
    let mut buf = Vec::new();
    while gen.fill(&mut buf, 65536) {
        x.extend_from_slice(&buf);
    }
    let per_char = 12 + (stop * 2.0).round() as usize;
    let idle_half = 40;
    let tone = |a: usize, b: usize, f: f64| -> f64 {
        let mut acc = Complex32::new(0.0, 0.0);
        for (i, v) in x.iter().enumerate().take(b.min(x.len())).skip(a) {
            let ph = -2.0 * std::f64::consts::PI * f * i as f64 / fs;
            acc += v * Complex32::new(ph.cos() as f32, ph.sin() as f32);
        }
        acc.norm() as f64
    };
    (0..n_codes)
        .map(|c| {
            let h0 = idle_half + c * per_char;
            let mut code = 0u8;
            for k in 0..5 {
                let hb = h0 + 2 + 2 * k;
                let a = (hb as f64 / (2.0 * baud) * fs).ceil() as usize;
                let b = ((hb + 2) as f64 / (2.0 * baud) * fs).ceil() as usize;
                code |= u8::from(tone(a, b, f_hi) > tone(a, b, f_lo)) << k;
            }
            code
        })
        .collect()
}

/// Text of a code sequence (letters/figures shifts applied).
fn text_of(codes: &[u8]) -> String {
    let mut shift = Shift::default();
    codes.iter().filter_map(|&c| shift.feed(c)).collect()
}

/// Per code sent: received right (aligned, so a lost or extra code costs
/// one, not the rest).
fn codes_right(sent: &[u8], got: &[u8]) -> Vec<bool> {
    align(sent, got).1
}

fn accuracy(sent: &str, got: &str) -> (f64, usize, usize) {
    let a: Vec<char> = sent.chars().filter(|c| !c.is_whitespace()).collect();
    let b: Vec<char> = got.chars().filter(|c| !c.is_whitespace()).collect();
    let (_, right) = align(&a, &b);
    let ok = right.iter().filter(|&&r| r).count();
    (ok as f64 / a.len().max(1) as f64, ok, a.len())
}

fn run_synth(o: &Opts, what: &str) -> Result<(), String> {
    let chars = o.chars.unwrap_or(2000);
    let fs = SLICE_RATE;
    let formats = [(45.45, 170.0, 1.5), (50.0, 450.0, 1.5)];
    if what == "table" || what == "all" {
        println!("synthetic rtty: {chars} characters per row, 1.5 stop bits, S/N in a band equal to the speed;");
        println!("% of right characters (spaces excluded) with the VFO at the centre of the tones and with 30 Hz of error");
        println!("{:>10} {:>8} {:>7} {:>10} {:>10}", "Bd", "shift Hz", "S/N dB", "centre", "+-30 Hz");
        let mut seed = 10u64;
        for &(baud, shift, stop) in &formats {
            for snr in (4..=16).step_by(2) {
                let mut row = Vec::new();
                for &err in &[0.0, 30.0] {
                    seed += 1;
                    let mut rng = Rng(0x7777 ^ seed.wrapping_mul(0x9E37_79B9));
                    let text = random_text(&mut rng, chars);
                    let half = half_bits(&codes(&text), stop, 20);
                    // Tuning error: the signal sits err Hz from the VFO
                    // (alternating sign between rows).
                    let off = if seed.is_multiple_of(2) { err } else { -err };
                    let (f_lo, f_hi) = (off - shift / 2.0, off + shift / 2.0);
                    let cs = codes(&text);
                    let rc = reference_codes(Fsk::new(half.clone(), fs, baud, f_lo, f_hi, Some(snr as f64), seed * 13 + 1), cs.len(), stop, baud, f_lo, f_hi);
                    let refr = rc.iter().zip(&cs).filter(|(a, b)| a == b).count() as f64 / cs.len() as f64;
                    let reft = accuracy(&text, &text_of(&rc)).0;
                    let gen = Fsk::new(half, fs, baud, f_lo, f_hi, Some(snr as f64), seed * 13 + 1);
                    let (got, st, gc) = decode_synth(gen, 0.0);
                    let decc = codes_right(&cs, &gc).iter().filter(|&&r| r).count() as f64 / cs.len() as f64;
                    let (acc, ok, n) = accuracy(&text, &got);
                    let stname = match st {
                        Status::Reading(a) | Status::TooWeak(a) => format!("{}/{:.0}", a.baud, a.shift()),
                        Status::Nothing => "nothing".into(),
                    };
                    println!("#synth;{baud};{shift};{snr};{err};{ok};{n};{acc:.4};{stname};{refr:.4};{reft:.4};{decc:.4}");
                    row.push(acc);
                }
                println!("{:>10} {:>8.0} {:>7} {:>9.1}% {:>9.1}%", fmt_baud(baud), shift, snr, 100.0 * row[0], 100.0 * row[1]);
            }
        }
    }
    if what == "fade" || what == "all" {
        println!("selective fading of one tone (20 dB for 1 s, every 10 s, high and low in turn), 12 dB, 600 characters:");
        for &(baud, shift, stop) in &formats {
            let mut rng = Rng(0xFADE + baud as u64);
            let text = random_text(&mut rng, 600);
            let half = half_bits(&codes(&text), stop, 20);
            let total = half.len() as f64 / (2.0 * baud);
            // One fade per run: several runs, each fading at a different time.
            let mut worst = 1.0f64;
            let mut lost_sync = 0;
            let mut k = 0;
            let mut t0 = 10.0;
            while t0 + 1.0 < total - 2.0 {
                let mk = || {
                    let mut gen = Fsk::new(half.clone(), fs, baud, -shift / 2.0, shift / 2.0, Some(12.0), 99 + k);
                    gen.fade = Some((k % 2 == 0, t0, 1.0, 20.0));
                    gen
                };
                let (got, _, gc) = decode_synth(mk(), 0.0);
                // Codes after the fade (from 0.5 s after its end): wrong ones
                // for the decoder and for the textbook reference.
                let cs = codes(&text);
                let rc = reference_codes(mk(), cs.len(), stop, baud, -shift / 2.0, shift / 2.0);
                let first = (((t0 + 1.5) * 2.0 * baud - 40.0) / (12.0 + 2.0 * stop)).ceil().max(0.0) as usize;
                let right = codes_right(&cs, &gc);
                let dec_err = right[first.min(cs.len())..].iter().filter(|&&r| !r).count();
                let ref_err = (first..cs.len()).filter(|&i| rc[i] != cs[i]).count();
                // The same over the 5 s after the fade only.
                let end5 = (first + (5.0 * baud / (6.0 + stop)) as usize).min(cs.len());
                let dec_err5 = right[first.min(end5)..end5].iter().filter(|&&r| !r).count();
                let ref_err5 = (first.min(end5)..end5).filter(|&i| rc[i] != cs[i]).count();
                let (acc, _, _) = accuracy(&text, &got);
                // Characters after the fade: compare the tail.
                let a: Vec<char> = text.chars().filter(|c| !c.is_whitespace()).collect();
                let b: Vec<char> = got.chars().filter(|c| !c.is_whitespace()).collect();
                let (_, right) = align(&a, &b);
                let cps = baud / (6.0 + stop);
                let after = ((t0 + 1.5) * cps * (text.chars().filter(|c| !c.is_whitespace()).count() as f64 / (codes(&text).len() as f64))) as usize;
                let tail_ok = right[after.min(right.len())..].iter().filter(|&&r| r).count();
                let tail_n = right.len().saturating_sub(after);
                if tail_n > 0 && (tail_ok as f64) < 0.98 * tail_n as f64 {
                    lost_sync += 1;
                }
                worst = worst.min(acc);
                println!("#fade;{baud};{t0:.0};{};{acc:.4};{tail_ok}/{tail_n};{dec_err};{ref_err};{dec_err5};{ref_err5}", if k % 2 == 0 { "high" } else { "low" });
                k += 1;
                t0 += 10.0;
            }
            println!(
                "{} Bd / {shift:.0} Hz: {k} trials, right characters at least {:.1} %, trials with less than 98 % right after the fading: {lost_sync}",
                fmt_baud(baud),
                100.0 * worst
            );
        }
    }
    Ok(())
}
