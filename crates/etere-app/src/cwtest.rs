//! `--cw-test`: Morse telegraphy in an IQ recording (command line only),
//! the band survey, the synthetic table and the noise check.
//!
//! `etere --cw-test --iq-file <f.iq> --vfo MHz [--window Hz] [--start s] [--seconds N]`
//! `etere --cw-test --iq-file <f.iq> --survey LO HI [--seconds N]`
//! `etere --cw-test --synth [table|speed|all] [--chars N]`
//! `etere --cw-test --noise <s>`

use etere_dsp::cw::synth::{align, keying, random_text, signs, KeyedTone, Rng};
use etere_dsp::cw::{CwDecoder, CwSurvey, DEFAULT_WINDOW_HZ};
use etere_dsp::{Complex32, Ddc};
use std::io::{Read, Seek, SeekFrom};
use std::path::PathBuf;
use std::process::ExitCode;
use std::time::Instant;

/// Rate of the slice for one signal (Hz).
const SLICE_RATE: f64 = 4000.0;

#[derive(Default)]
struct Opts {
    iq: Option<PathBuf>,
    vfo_hz: Option<f64>,
    window: Option<f64>,
    start: f64,
    seconds: Option<f64>,
    survey: Option<(f64, f64)>,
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
            "--cw-test" | "--no-log" => {}
            "--iq-file" => o.iq = Some(PathBuf::from(value("--iq-file")?)),
            "--vfo" => o.vfo_hz = Some(num(&value("--vfo")?, "--vfo")? * 1e6),
            "--window" => o.window = Some(num(&value("--window")?, "--window")?),
            "--start" => o.start = num(&value("--start")?, "--start")?,
            "--seconds" => o.seconds = Some(num(&value("--seconds")?, "--seconds")?),
            "--survey" => {
                let lo = num(&value("--survey")?, "--survey")? * 1e6;
                let hi = num(&value("--survey")?, "--survey")? * 1e6;
                o.survey = Some((lo.min(hi), lo.max(hi)));
            }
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
            other => return Err(format!("invalid option with --cw-test: {other}")),
        }
    }
    if o.synth.is_none() && o.noise_s.is_none() && !o.mem && (o.iq.is_none() || (o.vfo_hz.is_none() && o.survey.is_none())) {
        return Err("--cw-test wants --iq-file <file.iq> with --vfo <MHz> or --survey <MHz> <MHz>, or --synth, or --noise <s>".into());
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
    } else if o.survey.is_some() {
        run_survey(&o)
    } else {
        run_one(&o)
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

/// An IQ recording read in blocks.
struct Recording {
    f: std::fs::File,
    centre: f64,
    rate: f64,
    left: u64,
    bytes: Vec<u8>,
    buf: Vec<i8>,
}

impl Recording {
    fn open(path: &PathBuf, start: f64, seconds: Option<f64>) -> Result<Self, String> {
        let meta_path = path.with_extension("meta");
        let meta = std::fs::read_to_string(&meta_path).map_err(|e| format!("{}: {e}", meta_path.display()))?;
        let centre = meta_value(&meta, "centre_hz").ok_or("meta without centre_hz")?;
        let rate = meta_value(&meta, "rate").ok_or("meta without rate")?;
        let mut f = std::fs::File::open(path).map_err(|e| format!("{}: {e}", path.display()))?;
        let len = f.metadata().map_err(|e| e.to_string())?.len();
        let skip = ((start.max(0.0) * rate) as u64 * 2).min(len);
        f.seek(SeekFrom::Start(skip)).map_err(|e| e.to_string())?;
        let mut left = len - skip;
        if let Some(s) = seconds {
            left = left.min((s * rate) as u64 * 2);
        }
        Ok(Recording { f, centre, rate, left, bytes: vec![0; 1 << 18], buf: vec![0; 1 << 18] })
    }

    /// Next block of interleaved i8 IQ, None at the end.
    fn next(&mut self) -> Result<Option<&[i8]>, String> {
        let want = (self.left as usize).min(self.bytes.len()) & !1;
        if want == 0 {
            return Ok(None);
        }
        let mut got = 0;
        while got < want {
            let n = self.f.read(&mut self.bytes[got..want]).map_err(|e| e.to_string())?;
            if n == 0 {
                break;
            }
            got += n;
        }
        let got = got & !1;
        if got == 0 {
            return Ok(None);
        }
        for (d, &s) in self.buf.iter_mut().zip(&self.bytes[..got]) {
            *d = s as i8;
        }
        self.left -= got as u64;
        Ok(Some(&self.buf[..got]))
    }
}

/// Wraps text at about 100 columns for the report.
fn wrapped(text: &str) -> String {
    let mut out = String::new();
    let mut col = 0;
    for w in text.split(' ').filter(|w| !w.is_empty()) {
        if col + w.len() > 100 && col > 0 {
            out.push_str("\n    ");
            col = 0;
        } else if col > 0 {
            out.push(' ');
            col += 1;
        }
        out.push_str(w);
        col += w.len();
    }
    out
}

fn fmt_num(v: f32, digits: usize) -> String {
    if v.is_finite() {
        format!("{v:.digits$}")
    } else {
        "-".into()
    }
}

fn run_one(o: &Opts) -> Result<(), String> {
    let path = o.iq.clone().ok_or("--iq-file missing")?;
    let vfo = o.vfo_hz.ok_or("--vfo missing")?;
    let mut rec = Recording::open(&path, o.start, o.seconds)?;
    let (centre, rate) = (rec.centre, rec.rate);
    let window = o.window.unwrap_or(DEFAULT_WINDOW_HZ);
    let mut ddc = Ddc::new(rate, SLICE_RATE, vfo - centre);
    let fs = ddc.output_rate();
    let mut dec = CwDecoder::new(fs, 0.0, window);
    dec.trace = std::env::var_os("ETERE_CW_TRACE").is_some();
    println!(
        "cw: {} centre {:.6} MHz, VFO {:.6} MHz, search window +-{window:.0} Hz, slice {fs:.0} Hz",
        path.display(),
        centre / 1e6,
        vfo / 1e6
    );
    let mut slice = Vec::with_capacity(1 << 14);
    let mut text = String::new();
    let (mut t_ddc, mut t_dec, mut cpu) = (0.0f64, 0.0f64, 0.0f64);
    let mut samples = 0u64;
    let mut next_dbg = 1.0;
    let mut shown = 0usize;
    let c_start = thread_cpu_s();
    while let Some(iq) = rec.next()? {
        let t0 = Instant::now();
        slice.clear();
        ddc.process(iq, &mut slice);
        let t1 = Instant::now();
        dec.process(&slice, &mut text);
        t_dec += t1.elapsed().as_secs_f64();
        t_ddc += (t1 - t0).as_secs_f64();
        samples += slice.len() as u64;
        let now = samples as f64 / fs;
        if o.debug && now >= next_dbg {
            next_dbg += 1.0;
            if let (Some(g), Some(c)) = (dec.gate(), dec.current()) {
                println!(
                    "#dbg;{now:.1};f {:.1};marks {};level {:.1};ratio {:.2};fit {:.2};wpm {:.1};duty {:.2};empty {:.2};fsk {:.1};valid {:.2};open {};dot {:.0} dash {:.0} space {:.0}",
                    c.freq_hz, g.marks, g.level, g.ratio, g.fit, g.wpm, g.duty, g.empty_up, g.fsk, g.valid, g.open, g.dot, g.dash, g.intra
                );
            }
        }
        if text.len() > shown && o.debug {
            println!("#txt;{now:.1};{}", &text[shown..]);
            shown = text.len();
        }
    }
    dec.flush(&mut text);
    cpu += thread_cpu_s() - c_start;
    let secs = samples as f64 / fs;
    let stats = dec.stats();
    match dec.spot() {
        Some(s) => println!(
            "tone at {:.6} MHz (search: {:.0} % of the frames high, {:.0} % low, peak {:.1} dB over the floor)",
            (vfo + s.offset_hz) / 1e6,
            100.0 * s.high,
            100.0 * s.low,
            s.peak_db
        ),
        None => println!("no keyed tone in the window"),
    }
    let mut chars = 0;
    for c in &stats {
        chars += c.chars;
        println!(
            "channel {:.6} MHz: S/N {} dB in 100 Hz, speed {} wpm, characters shown {}, cw recognised for {:.1} s (mean over the characters: {} wpm, {} dB)",
            (vfo + c.freq_hz) / 1e6,
            fmt_num(c.snr_db, 1),
            fmt_num(c.wpm, 1),
            c.chars,
            c.locked_s,
            fmt_num(c.wpm_shown, 1),
            fmt_num(c.snr_shown, 1)
        );
        println!(
            "#cw;{:.6};{};{};{};{:.1}",
            (vfo + c.freq_hz) / 1e6,
            fmt_num(c.wpm_shown, 2),
            fmt_num(c.snr_shown, 2),
            c.chars,
            c.locked_s
        );
    }
    println!("TEXT: {}", wrapped(&text));
    println!("#chars;{chars}");
    if let Some(tr) = dec.channel().and_then(|c| c.trace.as_ref()) {
        for (on, ms, t) in tr {
            println!("#run;{:.3};{};{ms:.1}", *t as f64 / 2000.0, if *on { "1" } else { "0" });
        }
    }
    println!(
        "CPU (clock, single thread): DDC from {:.1} MS/s to the slice {:.3} % of a core, decoder {:.3} % ({:.1} s of recording); total thread time {:.3} s",
        rate / 1e6,
        100.0 * t_ddc / secs.max(1e-9),
        100.0 * t_dec / secs.max(1e-9),
        secs,
        cpu
    );
    println!("#cpu;{:.4};{:.4}", 100.0 * t_ddc / secs.max(1e-9), 100.0 * t_dec / secs.max(1e-9));
    Ok(())
}

fn run_survey(o: &Opts) -> Result<(), String> {
    let path = o.iq.clone().ok_or("--iq-file missing")?;
    let (lo, hi) = o.survey.ok_or("--survey missing")?;
    let mut rec = Recording::open(&path, o.start, o.seconds)?;
    let (centre, rate) = (rec.centre, rec.rate);
    let mid = 0.5 * (lo + hi);
    // The slice holds the band plus the RTTY partner check (850 Hz) of the
    // channels at its edges, inside the alias-free 80 % of its rate.
    let need = ((hi - lo) / 2.0 + 900.0) / 0.4;
    let mut ddc = Ddc::new(rate, need, mid - centre);
    let fs = ddc.output_rate();
    let mut sv = CwSurvey::new(fs, lo - mid, hi - mid);
    println!(
        "cw, search: {} from {:.6} to {:.6} MHz ({:.1} kHz), slice {fs:.0} Hz",
        path.display(),
        lo / 1e6,
        hi / 1e6,
        (hi - lo) / 1e3
    );
    let mut slice = Vec::with_capacity(1 << 16);
    let (mut t_ddc, mut t_sv) = (0.0f64, 0.0f64);
    let mut samples = 0u64;
    while let Some(iq) = rec.next()? {
        let t0 = Instant::now();
        slice.clear();
        ddc.process(iq, &mut slice);
        let t1 = Instant::now();
        sv.process(&slice);
        t_sv += t1.elapsed().as_secs_f64();
        t_ddc += (t1 - t0).as_secs_f64();
        samples += slice.len() as u64;
    }
    sv.flush();
    let secs = samples as f64 / fs;
    let mut rows: Vec<_> = sv.rows.iter().collect();
    rows.sort_by(|a, b| a.channel.freq_hz().total_cmp(&b.channel.freq_hz()));
    let mut listed = 0;
    for r in rows {
        let st = r.channel.stats();
        // Listed only when the keying gate opened and text was shown: a
        // tone with on/off steps that never passed the Morse statistics
        // (a carrier, a spur, a data burst) is not a telegraphy signal.
        if st.chars == 0 {
            continue;
        }
        listed += 1;
        let f = (mid + st.freq_hz) / 1e6;
        let text = r.text.trim();
        println!(
            "{f:.6} MHz  S/N {} dB in 100 Hz  {} wpm  found at {:.1} s  characters {}  TEXT: {}",
            fmt_num(st.snr_shown, 1),
            fmt_num(st.wpm_shown, 1),
            r.found_s,
            st.chars,
            wrapped(text)
        );
        println!("#row;{f:.6};{};{}", st.chars, fmt_num(st.snr_db, 1));
    }
    println!("keyed signals listed: {listed}");
    println!(
        "time (clock, single thread): DDC from {:.1} MS/s to the slice {:.2} s, search and channels {:.2} s for {:.1} s of recording ({:.3} % and {:.3} % of a core)",
        rate / 1e6,
        t_ddc,
        t_sv,
        secs,
        100.0 * t_ddc / secs.max(1e-9),
        100.0 * t_sv / secs.max(1e-9)
    );
    Ok(())
}

/// Heap held by one decoder after 60 s of a synthetic signal.
fn run_mem() -> Result<(), String> {
    let mut rng = Rng(3);
    let text = random_text(&mut rng, 200);
    let seg = keying(&text, &|_| 25.0, 0.0, &mut rng);
    let mut gen = KeyedTone::new(seg, SLICE_RATE, 100.0, Some(15.0), 4);
    let mut dec = CwDecoder::new(SLICE_RATE, 0.0, DEFAULT_WINDOW_HZ);
    let mut buf = Vec::new();
    let mut out = String::new();
    let mut t = 0.0;
    while gen.fill(&mut buf, 4000) && t < 60.0 {
        dec.process(&buf, &mut out);
        t += 1.0;
    }
    let b = dec.heap_bytes();
    println!("memory of the cw decoder (slice {SLICE_RATE:.0} Hz, 60 s): {:.0} kB on the heap", b as f64 / 1024.0);
    println!("{}", if b <= 2 << 20 { "MEM OK" } else { "MEM TOO MUCH" });
    Ok(())
}

fn run_noise(o: &Opts, seconds: f64) -> Result<(), String> {
    let fs = SLICE_RATE;
    let mut dec = CwDecoder::new(fs, 0.0, o.window.unwrap_or(DEFAULT_WINDOW_HZ));
    let mut rng = Rng(0x5eed_c0de);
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
    dec.flush(&mut text);
    let chars = signs(&text).len();
    println!("noise: {seconds:.0} s at {fs:.0} Hz, window +-{:.0} Hz: characters shown {chars}", o.window.unwrap_or(DEFAULT_WINDOW_HZ));
    if chars > 0 {
        println!("TEXT: {}", wrapped(&text));
    }
    println!("#chars;{chars}");
    Ok(())
}

/// Sends `text` through the decoder at `fs` and returns what it shows.
fn decode_synth(seg: Vec<(bool, f64)>, snr_db: f64, seed: u64, tone_hz: f64) -> String {
    let fs = SLICE_RATE;
    let mut gen = KeyedTone::new(seg, fs, tone_hz, Some(snr_db), seed);
    let mut dec = CwDecoder::new(fs, 0.0, DEFAULT_WINDOW_HZ);
    let mut buf = Vec::with_capacity(4096);
    let mut out = String::new();
    while gen.fill(&mut buf, 4096) {
        dec.process(&buf, &mut out);
    }
    dec.flush(&mut out);
    out
}

/// Share of the sent signs received right (alignment on signs, spaces
/// not counted).
fn accuracy(sent: &str, got: &str) -> (f64, usize, usize) {
    let a = signs(sent);
    let b = signs(got);
    let (_, right) = align(&a, &b);
    let ok = right.iter().filter(|&&r| r).count();
    (ok as f64 / a.len().max(1) as f64, ok, a.len())
}

fn run_synth(o: &Opts, what: &str) -> Result<(), String> {
    let chars = o.chars.unwrap_or(2000);
    if what == "table" || what == "all" {
        println!("synthetic cw: {chars} characters per row (letters, digits, . , ? / = + -), random tone within +-300 Hz,");
        println!("S/N in 100 Hz, timing spread: every element x (1 + e), e uniform within +-spread; % of right characters");
        println!("{:>8} {:>7} {:>8} {:>8} {:>8}", "wpm", "S/N dB", "spread 0", "10 %", "20 %");
        let mut seed = 1u64;
        for &wpm in &[12.0, 20.0, 30.0, 40.0] {
            for &snr in &[6.0, 9.0, 12.0, 15.0, 20.0] {
                let mut row = Vec::new();
                for &jit in &[0.0, 0.1, 0.2] {
                    seed += 1;
                    let mut rng = Rng(0x1234_5678 ^ seed.wrapping_mul(0x9E37_79B9));
                    let text = random_text(&mut rng, chars);
                    let tone = (rng.uniform() - 0.5) * 600.0;
                    let seg = keying(&text, &|_| wpm, jit, &mut rng);
                    let got = decode_synth(seg, snr, seed * 7 + 3, tone);
                    let (acc, ok, n) = accuracy(&text, &got);
                    println!("#synth;{wpm};{snr};{jit};{ok};{n};{:.4}", acc);
                    row.push(acc);
                }
                println!("{:>8.0} {:>7.0} {:>7.1}% {:>7.1}% {:>7.1}%", wpm, snr, 100.0 * row[0], 100.0 * row[1], 100.0 * row[2]);
            }
        }
    }
    if what == "speed" || what == "all" {
        println!("speed change from 18 to 30 wpm in the middle of the message (15 dB, spread 0, 20 trials of 120 characters):");
        let mut worst = 0usize;
        let mut lost_total = 0usize;
        for trial in 0..20u64 {
            let mut rng = Rng(0xABCD_0000 + trial);
            let text = random_text(&mut rng, 120);
            let change = 60usize;
            let seg = keying(&text, &|i| if i < change { 18.0 } else { 30.0 }, 0.0, &mut rng);
            let got = decode_synth(seg, 15.0, 1000 + trial, (rng.uniform() - 0.5) * 400.0);
            let a = signs(&text);
            let b = signs(&got);
            let (_, right) = align(&a, &b);
            // Signs after the change until the last error among the next 40.
            let last_err = (change..(change + 40).min(a.len())).filter(|&i| !right[i]).map(|i| i - change + 1).max().unwrap_or(0);
            let errs_after = (change + 5..a.len()).filter(|&i| !right[i]).count();
            lost_total += errs_after;
            worst = worst.max(last_err);
            println!("#speed;{trial};{last_err};{errs_after}");
        }
        println!(
            "last wrong character after the change: at most the {worst}th (required within the 5th); errors after the 5th character in all the trials: {lost_total}"
        );
        // Same trials on a clean signal (25 dB): separates the following of
        // the speed from the random errors of the 15 dB noise.
        let mut worst25 = 0usize;
        for trial in 0..20u64 {
            let mut rng = Rng(0xABCD_0000 + trial);
            let text = random_text(&mut rng, 120);
            let change = 60usize;
            let seg = keying(&text, &|i| if i < change { 18.0 } else { 30.0 }, 0.0, &mut rng);
            let got = decode_synth(seg, 25.0, 1000 + trial, (rng.uniform() - 0.5) * 400.0);
            let (_, right) = align(&signs(&text), &signs(&got));
            let last_err = (change..(change + 40).min(right.len())).filter(|&i| !right[i]).map(|i| i - change + 1).max().unwrap_or(0);
            let errs_after = (change + 5..right.len()).filter(|&i| !right[i]).count();
            worst25 = worst25.max(last_err);
            println!("#speed25;{trial};{last_err};{errs_after}");
        }
        println!("same trials at 25 dB: last wrong character after the change at most the {worst25}th");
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
