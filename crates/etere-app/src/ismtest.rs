//! `--ism-test`: bursts of the 433 / 868 MHz ISM bands in an IQ recording.
//!
//! `etere --ism-test --iq-file <f.iq> [--analyse] [--seconds N] [--from S] [--detect-only] [--timeline]`
//! `etere --ism-test --noise <s> --rate <MS/s> [--centre <MHz>]`
//! `etere --ism-test --synthetic <format|all> [--frames N] [--snr 6,9,12] [--verbose] [--tuned <kHz>]`
//! `etere --ism-test --protocols`

use etere_dsp::ism::analyse::{Analysis, ModClass};
use etere_dsp::ism::proto::{masked, Message, PROTOCOLS};
use etere_dsp::ism::tuned::Tuned;
use etere_dsp::ism::{gen, synth, BurstReport, IsmConfig, IsmReceiver};
use std::collections::BTreeMap;
use std::io::{Read, Seek, SeekFrom};
use std::path::PathBuf;
use std::process::ExitCode;
use std::time::Instant;

#[derive(Default)]
struct Opts {
    iq: Option<PathBuf>,
    seconds: Option<f64>,
    from: f64,
    analyse: bool,
    detect_only: bool,
    timeline: bool,
    noise_s: Option<f64>,
    rate: Option<f64>,
    /// `--noise`: frequency of the input centre (Hz), e.g. to hold the band
    /// of mode N (169.4 MHz).
    centre: Option<f64>,
    threshold: Option<f32>,
    synthetic: Option<String>,
    frames: Option<usize>,
    snr: Option<Vec<f64>>,
    verbose: bool,
    protocols: bool,
    /// Measurement only: decode through a decimated slice centred here (Hz;
    /// in `--noise`, an offset from the centre).
    slice: Option<f64>,
    /// Target rate of the slice (Hz).
    slice_rate: f64,
    /// Fixed gain of the slice (counts per full-scale unit / 128); None: automatic.
    slice_gain: Option<f32>,
    /// Report only messages whose centre is within this of the slice centre (Hz).
    near: Option<f64>,
    /// DDC spec of the slice: alias-free passband (fraction of the output
    /// rate) and stopband attenuation (dB); None: the standard DDC.
    slice_spec: Option<(f64, f64)>,
    /// With `--slice`: the whole shared front end of the receiver, timed
    /// against today's channel DDC (to 72 kS/s) on the same input.
    chain: bool,
    /// `--synthetic` through the tuned-frequency path: the frames this far
    /// from the VFO (Hz).
    tuned: Option<f64>,
}

/// Measurement: the tuned-frequency path of the receiver (DDC to
/// ~`slice_rate`, then [`Tuned`]: DC tone removed, i8, detector, decoders).
struct Slice {
    ddc: etere_dsp::Ddc,
    tuned: Tuned,
    tmp: Vec<etere_dsp::Complex32>,
    msgs: Vec<Message>,
    cpu_ddc: f64,
    /// `--chain`: the second decimation to the decoders' channel, and
    /// today's channel DDC as the reference; their CPU seconds.
    chain: Option<(etere_dsp::Decim, etere_dsp::Ddc, Vec<etere_dsp::Complex32>)>,
    cpu_decim: f64,
    cpu_ref: f64,
}

impl Slice {
    /// `vfo_hz`: slice centre (absolute); `offset_hz`: VFO - input centre.
    fn new(in_rate: f64, o: &Opts, vfo_hz: f64, offset_hz: f64) -> Slice {
        let ddc = match o.slice_spec {
            Some((pass, atten)) => etere_dsp::Ddc::with_spec(in_rate, o.slice_rate, offset_hz, pass, atten),
            None => etere_dsp::Ddc::new(in_rate, o.slice_rate, offset_hz),
        };
        let tuned = Tuned::with_gain(ddc.output_rate(), vfo_hz, -offset_hz, o.slice_gain);
        let chain = o.chain.then(|| {
            (etere_dsp::Decim::new(ddc.output_rate(), etere_dsp::digital::WORK_RATE), etere_dsp::Ddc::new(in_rate, etere_dsp::digital::WORK_RATE, offset_hz), Vec::new())
        });
        Slice { ddc, tuned, tmp: Vec::new(), msgs: Vec::new(), cpu_ddc: 0.0, chain, cpu_decim: 0.0, cpu_ref: 0.0 }
    }

    /// Raw IQ in; the bursts of the slice out.
    fn feed(&mut self, iq: &[i8], out: &mut Vec<BurstReport>) {
        let c0 = thread_cpu_s();
        self.tmp.clear();
        self.ddc.process(iq, &mut self.tmp);
        self.cpu_ddc += thread_cpu_s() - c0;
        if let Some((decim, reference, buf)) = self.chain.as_mut() {
            let c1 = thread_cpu_s();
            buf.clear();
            decim.process(&self.tmp, buf);
            let c2 = thread_cpu_s();
            buf.clear();
            reference.process(iq, buf);
            self.cpu_decim += c2 - c1;
            self.cpu_ref += thread_cpu_s() - c2;
        }
        self.msgs.clear();
        self.tuned.process(&self.tmp, &mut self.msgs, Some(out));
    }

    fn flush(&mut self, out: &mut Vec<BurstReport>) {
        self.msgs.clear();
        self.tuned.flush(&mut self.msgs, Some(out));
    }

    fn report(&self, cpu_rx: f64, secs: f64) {
        let i = self.ddc.info();
        println!(
            "slice: {:.1} kS/s (decimation {}x{}, taps {}+{}), gain {:.1}, clipped samples {:.2e} of the slice; CPU DDC {:.3} %, conversion+detector+analysis+decoders {:.3} %, total {:.3} % of a core",
            i.output_rate / 1e3,
            i.decim1,
            i.decim2,
            i.taps1,
            i.taps2,
            self.tuned.gain().unwrap_or(0.0),
            self.tuned.clipped as f64 / (2 * self.tuned.samples.max(1)) as f64,
            100.0 * self.cpu_ddc / secs,
            100.0 * cpu_rx / secs,
            100.0 * (self.cpu_ddc + cpu_rx) / secs
        );
        if let Some((decim, reference, _)) = &self.chain {
            // cpu_rx (from the caller) includes the decimation and the reference: taken out.
            let tuned = cpu_rx - self.cpu_decim - self.cpu_ref;
            let total = self.cpu_ddc + self.cpu_decim + tuned;
            println!(
                "chain: slice {:.1} kS/s, channel {:.1} kS/s; DDC {:.3} %, second decimation {:.3} %, detector+decoders {:.3} %, total {:.3} %; today's DDC at {:.1} kS/s {:.3} %; more than today {:.3} % of a core",
                self.ddc.output_rate() / 1e3,
                decim.output_rate() / 1e3,
                100.0 * self.cpu_ddc / secs,
                100.0 * self.cpu_decim / secs,
                100.0 * tuned / secs,
                100.0 * total / secs,
                reference.output_rate() / 1e3,
                100.0 * self.cpu_ref / secs,
                100.0 * (total - self.cpu_ref) / secs
            );
        }
    }
}

fn parse(args: &[String]) -> Result<Opts, String> {
    let mut o = Opts { slice_rate: 250e3, ..Opts::default() };
    let mut it = args.iter();
    let num = |v: &str, name: &str| v.replace(',', ".").parse::<f64>().map_err(|_| format!("{name}: invalid value: {v}"));
    while let Some(a) = it.next() {
        let mut value = |name: &str| it.next().cloned().ok_or_else(|| format!("{name}: missing value"));
        match a.as_str() {
            "--ism-test" | "--no-log" => {}
            "--iq-file" => o.iq = Some(PathBuf::from(value("--iq-file")?)),
            "--seconds" => o.seconds = Some(num(&value("--seconds")?, "--seconds")?),
            "--from" => o.from = num(&value("--from")?, "--from")?,
            "--analyse" | "--analyze" => o.analyse = true,
            "--detect-only" => o.detect_only = true,
            "--timeline" => o.timeline = true,
            "--threshold" => o.threshold = Some(num(&value("--threshold")?, "--threshold")? as f32),
            "--noise" => o.noise_s = Some(num(&value("--noise")?, "--noise")?),
            "--rate" => o.rate = Some(num(&value("--rate")?, "--rate")? * 1e6),
            "--centre" | "--center" => o.centre = Some(num(&value("--centre")?, "--centre")? * 1e6),
            "--synthetic" => o.synthetic = Some(value("--synthetic")?),
            "--frames" => o.frames = Some(num(&value("--frames")?, "--frames")? as usize),
            "--snr" => {
                let v = value("--snr")?;
                o.snr = Some(v.split(',').map(|x| num(x, "--snr")).collect::<Result<Vec<f64>, String>>()?);
            }
            "--verbose" => o.verbose = true,
            "--protocols" => o.protocols = true,
            "--slice" => o.slice = Some(num(&value("--slice")?, "--slice")? * 1e6),
            "--slice-rate" => o.slice_rate = num(&value("--slice-rate")?, "--slice-rate")? * 1e3,
            "--slice-gain" => o.slice_gain = Some(num(&value("--slice-gain")?, "--slice-gain")? as f32),
            "--chain" => o.chain = true,
            "--slice-spec" => {
                let v = value("--slice-spec")?;
                let mut it = v.split(':').map(|x| num(x, "--slice-spec"));
                match (it.next(), it.next()) {
                    (Some(Ok(p)), Some(Ok(a))) => o.slice_spec = Some((p, a)),
                    _ => return Err("--slice-spec wants <passband>:<attenuation dB>, e.g. 0.3:50".into()),
                }
            }
            "--near" => o.near = Some(num(&value("--near")?, "--near")? * 1e3),
            "--tuned" => o.tuned = Some(num(&value("--tuned")?, "--tuned")? * 1e3),
            other => return Err(format!("invalid option with --ism-test: {other}")),
        }
    }
    if o.iq.is_none() && o.noise_s.is_none() && o.synthetic.is_none() && !o.protocols {
        return Err("--ism-test wants --iq-file <file.iq>, --noise <s> --rate <MS/s>, --synthetic <format|all> or --protocols".into());
    }
    Ok(o)
}

fn meta_value(meta: &str, key: &str) -> Option<f64> {
    meta.lines().find_map(|l| l.strip_prefix(key)?.strip_prefix('=')?.trim().parse().ok())
}

pub fn run(args: &[String]) -> ExitCode {
    let o = match parse(args) {
        Ok(o) => o,
        Err(e) => {
            eprintln!("etere: {e}");
            return ExitCode::from(2);
        }
    };
    let r = if o.protocols {
        print_protocols();
        Ok(())
    } else if let Some(s) = &o.synthetic {
        run_synthetic(&o, s)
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

fn config(o: &Opts, rate: f64, centre: f64) -> IsmConfig {
    let mut c = IsmConfig::new(rate, centre);
    c.analyse = !o.detect_only;
    if let Some(t) = o.threshold {
        c.detect.threshold_db = t;
    }
    c
}

fn run_noise(o: &Opts, secs: f64) -> Result<(), String> {
    let rate = o.rate.ok_or("--noise wants --rate <MS/s>")?;
    let centre = o.centre.unwrap_or(0.0);
    println!("Noise only: {secs:.0} s at {:.1} MS/s (Gaussian, 10 RMS counts per component), centre {:.4} MHz", rate / 1e6, centre / 1e6);
    let mut slice = o.slice.map(|off| Slice::new(rate, o, off, off));
    let mut rx = IsmReceiver::new(config(o, rate, centre));
    if rx.mode_n() {
        println!("Wireless M-Bus mode N: the band 169.400-169.475 MHz is covered, its receiver runs");
    }
    let mut rng = synth::Rng(4242);
    let block = 1usize << 17;
    let mut iq = vec![0i8; 2 * block];
    let mut out = Vec::new();
    let total = (secs * rate) as usize;
    let mut done = 0;
    let mut cpu = 0.0;
    while done < total {
        for v in iq.as_chunks_mut::<2>().0 {
            let (a, b) = rng.gauss();
            v[0] = (a * 10.0).round().clamp(-128.0, 127.0) as i8;
            v[1] = (b * 10.0).round().clamp(-128.0, 127.0) as i8;
        }
        let c0 = thread_cpu_s();
        match slice.as_mut() {
            Some(s) => s.feed(&iq, &mut out),
            None => rx.process_iq(&iq, &mut out),
        }
        cpu += thread_cpu_s() - c0;
        done += block;
    }
    if let Some(s) = &slice {
        s.report(cpu - s.cpu_ddc, secs);
    }
    match slice.as_mut() {
        Some(s) => s.flush(&mut out),
        None => rx.flush(&mut out),
    }
    for b in &out {
        println!("{}", line(b, false));
    }
    let st = slice.as_ref().map_or(rx.detector(), |s| s.tuned.receiver().detector()).stats;
    println!("bursts: {} (discarded as too short {})", out.len(), st.too_short);
    println!("messages: {}", out.iter().map(|b| b.messages.len()).sum::<usize>());
    println!("speed: CPU {:.2} s for {:.1} s of signal = {:.2} % of a core", cpu, secs, 100.0 * cpu / secs);
    Ok(())
}

fn run_iq(o: &Opts) -> Result<(), String> {
    let path = o.iq.as_ref().expect("checked");
    let meta_path = path.with_extension("meta");
    let meta = std::fs::read_to_string(&meta_path).map_err(|e| format!("{}: {e}", meta_path.display()))?;
    let centre = meta_value(&meta, "centre_hz").ok_or("metadata without centre_hz")?;
    let rate = meta_value(&meta, "rate").ok_or("metadata without rate")?;
    println!("ISM from {}: centre {:.4} MHz, {:.1} MS/s", path.display(), centre / 1e6, rate / 1e6);
    print_protocols();
    let mut slice = o.slice.map(|f| Slice::new(rate, o, f, f - centre));
    if let Some(s) = &slice {
        println!("slice centred on {:.4} MHz at {:.1} kS/s", o.slice.unwrap_or(centre) / 1e6, s.tuned.rate() / 1e3);
    }
    let mut rx = IsmReceiver::new(config(o, rate, centre));
    if rx.mode_n() && slice.is_none() {
        println!("Wireless M-Bus mode N: the band 169.400-169.475 MHz is covered, its receiver runs");
    }
    let mut f = std::fs::File::open(path).map_err(|e| format!("{}: {e}", path.display()))?;
    let skip = (o.from * rate) as u64 * 2;
    f.seek(SeekFrom::Start(skip)).map_err(|e| e.to_string())?;
    let limit = o.seconds.map(|s| (s * rate * 2.0) as u64).unwrap_or(u64::MAX);
    let mut buf = vec![0u8; 1 << 18];
    let mut ib: Vec<i8> = Vec::with_capacity(1 << 18);
    let mut out: Vec<BurstReport> = Vec::new();
    let mut all: Vec<BurstReport> = Vec::new();
    let mut done = 0u64;
    let mut cpu = 0.0f64;
    let mut wall = 0.0f64;
    while done < limit {
        let want = ((limit - done) as usize).min(buf.len()) & !1;
        let n = f.read(&mut buf[..want]).map_err(|e| e.to_string())?;
        if n == 0 {
            break;
        }
        done += n as u64;
        ib.clear();
        ib.extend(buf[..n & !1].iter().map(|&v| v as i8));
        let t0 = Instant::now();
        let c0 = thread_cpu_s();
        match slice.as_mut() {
            Some(s) => s.feed(&ib, &mut out),
            None => rx.process_iq(&ib, &mut out),
        }
        cpu += thread_cpu_s() - c0;
        wall += t0.elapsed().as_secs_f64();
        all.append(&mut out);
    }
    let c0 = thread_cpu_s();
    match slice.as_mut() {
        Some(s) => s.flush(&mut out),
        None => rx.flush(&mut out),
    }
    cpu += thread_cpu_s() - c0;
    all.append(&mut out);
    let secs = done as f64 / 2.0 / rate;
    for b in &mut all {
        b.time += o.from;
        b.signal_time += o.from;
        if let (Some(c), Some(n)) = (o.slice, o.near) {
            b.messages.retain(|m| (m.freq_hz - c).abs() <= n);
        }
    }
    if o.analyse || o.detect_only {
        for b in &all {
            println!("{}", line(b, o.timeline));
        }
    } else {
        for b in &all {
            for m in &b.messages {
                println!("{}", message_line(m));
            }
        }
    }
    let rxr = slice.as_ref().map_or(&rx, |s| s.tuned.receiver());
    let st = rxr.detector().stats;
    println!(
        "{:.1} s read; bursts {} (IQ mirror images {}, too short {}, clipped {}); noise {:.1} dBFS per cell of {:.1} kHz",
        secs,
        all.len(),
        rxr.images,
        st.too_short,
        st.truncated,
        10.0 * (rxr.detector().noise_floor() as f64).max(1e-20).log10(),
        slice.as_ref().map_or(rate, |s| s.tuned.rate()) / rxr.detector().bins() as f64 / 1e3
    );
    emitters(&all);
    summary(&all);
    if let Some((b, opens)) = rxr.mode_n_busy() {
        println!("Wireless M-Bus mode N: receiver run on {:.1} % of the time (band busy, {opens} openings)", 100.0 * b);
    }
    println!(
        "speed: CPU time {:.2} s for {:.1} s of signal = {:.2} % of a core (elapsed time {:.2} s)",
        cpu,
        secs,
        100.0 * cpu / secs.max(1e-9),
        wall
    );
    if let Some(s) = &slice {
        s.report(cpu - s.cpu_ddc, secs);
    }
    Ok(())
}

fn describe(a: &Analysis, remote: bool) -> String {
    let mut s = format!("{:<8}", a.class.name());
    match a.class {
        ModClass::Ook => {
            let cl = |v: &[etere_dsp::ism::analyse::Cluster]| v.iter().map(|c| format!("{:.0}x{}", c.us, c.count)).collect::<Vec<_>>().join("/");
            s += &format!(" {:<10} pulses {} gaps {}", a.code.name(), cl(&a.pulses), cl(&a.gaps));
            if !a.separators.is_empty() {
                s += &format!(" separators {}", cl(&a.separators));
            }
            if a.symbol_us > 0.0 {
                s += &format!(" symbol {:.0} us", a.symbol_us);
            }
        }
        ModClass::Fsk => {
            s += &format!(" {:<10} dev ±{:.1} kHz, {:.0} Bd (symbol {:.1} us), quality {:.1}/{:.2}", a.code.name(), a.deviation_hz / 1e3, a.baud(), a.symbol_us, a.fsk_quality.0, a.fsk_quality.1);
        }
        ModClass::Chirp => {
            s += &format!(" band swept {:.0} kHz, chirp {:.2} ms, {} regular distances", a.chirp_bw_hz / 1e3, a.chirp_s * 1e3, a.chirps);
        }
        _ => {
            s += &format!(" FSK quality {:.1}/{:.2}", a.fsk_quality.0, a.fsk_quality.1);
        }
    }
    // Rows: identical ones counted.
    let mut rows: Vec<(String, usize)> = Vec::new();
    for r in &a.rows {
        let mut t = if remote { masked(&r.bits) } else { r.bits.to_string() };
        if r.preamble > 0 {
            t = format!("pre{} {}", r.preamble, t);
        }
        match rows.last_mut() {
            Some((x, c)) if *x == t => *c += 1,
            _ => rows.push((t, 1)),
        }
    }
    if !rows.is_empty() {
        s += " | rows:";
        for (t, c) in rows.iter().take(8) {
            s += &format!(" {t}");
            if *c > 1 {
                s += &format!(" x{c}");
            }
        }
        if rows.len() > 8 {
            s += &format!(" (+{} rows)", rows.len() - 8);
        }
    }
    s
}

fn line(b: &BurstReport, timeline: bool) -> String {
    let mut s = format!("[{:9.4} s] {:9.4} MHz band {:5.1} kHz peak {:4.1} dB", b.signal_time, b.freq_hz / 1e6, b.band_hz / 1e3, b.peak_db);
    if let Some(f) = b.image_of {
        s += &format!("  image of {:.4} MHz", f / 1e6);
        return s;
    }
    if b.truncated {
        s += " (clipped)";
    }
    if let Some(a) = &b.analysis {
        s += &format!(" duration {:7.1} ms S/N {:4.1} dB  {}", a.on_s * 1e3, a.level_db, describe(a, b.remote));
        if let Some(l) = b.label {
            s += &format!("  [{l}]");
        }
        if timeline && b.remote {
            s += "\n      (pulses of a remote control: not shown)";
        } else if timeline && !a.timeline.is_empty() {
            let t: Vec<String> = a.timeline.iter().take(600).map(|x| format!("{x:+}")).collect();
            s += &format!("\n      {}", t.join(" "));
        }
    }
    for m in &b.messages {
        s += &format!("\n   {}", message_line(m));
    }
    s
}

fn message_line(m: &Message) -> String {
    let f: Vec<String> = m.fields.iter().map(|(k, v)| format!("{k} {v}")).collect();
    format!(
        "MESSAGE [{:9.4} s] {:9.4} MHz {}{} | id {} | {} | {} | S/N {:.1} dB",
        m.time,
        m.freq_hz / 1e6,
        m.protocol,
        if m.synthetic_only { " (not proven on real signals)" } else { "" },
        m.id,
        f.join(", "),
        m.validation,
        m.level_db
    )
}

fn print_protocols() {
    println!("Formats decoded by --ism-test:");
    for (p, real) in PROTOCOLS {
        println!("  {p}{}", if *real { "" } else { " (not proven on real signals)" });
    }
}

/// Messages per protocol and per emitter (frequency within 15 kHz).
fn summary(all: &[BurstReport]) {
    let mut per: BTreeMap<&str, usize> = BTreeMap::new();
    let mut labels: BTreeMap<&str, usize> = BTreeMap::new();
    for b in all {
        for m in &b.messages {
            *per.entry(m.protocol).or_default() += 1;
        }
        if let Some(l) = b.label {
            *labels.entry(l).or_default() += 1;
        }
    }
    println!("messages: {}", per.values().sum::<usize>());
    for (p, n) in &per {
        // Emitters of this protocol: frequencies within 15 kHz.
        let mut fs: Vec<(f64, usize, usize)> = Vec::new();
        for b in all {
            let k = b.messages.iter().filter(|m| m.protocol == *p).count();
            if k == 0 {
                continue;
            }
            match fs.iter_mut().find(|x| (x.0 - b.freq_hz).abs() < 15e3) {
                Some(x) => {
                    x.1 += k;
                    x.2 += 1;
                }
                None => fs.push((b.freq_hz, k, 1)),
            }
        }
        let e: Vec<String> = fs.iter().map(|x| format!("{:.4} MHz: {} messages from {} bursts", x.0 / 1e6, x.1, x.2)).collect();
        println!("  {p}: {n} ({})", e.join("; "));
    }
    for (l, n) in &labels {
        println!("  bursts \"{l}\": {n}");
    }
}

/// The S/N of the synthetic tables is measured in the occupied band of the
/// signal, but never less than the narrowest analysis band (20 kHz).
const SNR_MIN_BW: f64 = 20e3;

/// Synthetic frames of one format (or all) at several S/N: decoded share,
/// wrong values and false messages. With `--tuned <kHz>`: through the
/// tuned-frequency path (slice around a VFO 200 kHz from the centre, the
/// frames that far from the VFO, only the messages within ±25 kHz of it).
fn run_synthetic(o: &Opts, which: &str) -> Result<(), String> {
    let rate = o.rate.unwrap_or(2e6);
    let frames = o.frames.unwrap_or(200);
    let snrs = o.snr.clone().unwrap_or(vec![6.0, 9.0, 12.0, 15.0, 20.0]);
    let names: Vec<&str> = if which == "all" { gen::NAMES.to_vec() } else { which.split(',').collect() };
    println!("Synthetic signals at {:.1} MS/s, {frames} frames per format and per S/N (S/N in the band occupied by the signal, at least 20 kHz: the narrowest band of the analysis; mode N: in its 12.5 kHz channel, frequency error within ±2.5 kHz)", rate / 1e6);
    const CENTRE: f64 = 868.0e6;
    const CENTRE_N: f64 = 169.7e6;
    const VFO_OFF: f64 = 200e3;
    if let Some(t) = o.tuned {
        println!("tuned-frequency path: VFO {:.0} kHz from the centre, frames {:+.1} kHz from the VFO", VFO_OFF / 1e3, t / 1e3);
    }
    let mut head = format!("{:<12} {:>9}", "format", "band kHz");
    for s in &snrs {
        head += &format!(" {:>8}", format!("{s:.0} dB"));
    }
    println!("{head}   wrong  false  CPU %");
    for name in names {
        let mut row = String::new();
        let (mut falsi, mut wrong) = (0usize, 0usize);
        let mut bw = 0.0;
        let (mut cpu, mut secs) = (0.0f64, 0.0f64);
        // Formats on fixed channels (mode N at 169 MHz): the centre of the
        // recording of 2026-12-17, the frame on its channel.
        let fixed = name.starts_with("wmbus-n-");
        if fixed && o.tuned.is_some() {
            return Err(format!("{name}: --tuned does not apply (mode N on the tuned frequency runs on the digital channel)"));
        }
        let centre = if fixed { CENTRE_N } else { CENTRE };
        for &snr in &snrs {
            let mut rng = synth::Rng(0x5EED ^ (snr as u64 * 7919));
            let mut rx = IsmReceiver::new(IsmConfig::new(rate, centre));
            let mut slice = o.tuned.map(|_| Slice::new(rate, o, CENTRE + VFO_OFF, VFO_OFF));
            let mut out = Vec::new();
            // Warm-up of the noise floor (and of the slice's DC estimate and gain).
            let warm = synth::Scene::new(rate, if slice.is_some() { 0.5 } else { 0.1 });
            match slice.as_mut() {
                Some(s) => s.feed(&warm.to_iq(10.0, &mut rng), &mut out),
                None => rx.process_iq(&warm.to_iq(10.0, &mut rng), &mut out),
            }
            out.clear();
            let mut ok = 0usize;
            for k in 0..frames {
                let f = gen::make(name, &mut rng).ok_or_else(|| format!("unknown format: {name}"))?;
                bw = f.bw_hz;
                let mut sc = synth::Scene::new(rate, f.secs + 0.2);
                // Mode N: S/N in its 12.5 kHz channel.
                let snr_bw = if fixed { f.bw_hz } else { f.bw_hz.max(SNR_MIN_BW) };
                let amp = synth::amplitude_for(snr, 10.0, snr_bw, rate);
                let off = match (f.at_hz, o.tuned) {
                    (Some(at), _) => at - centre,
                    (None, Some(t)) => VFO_OFF + t,
                    (None, None) => -400e3 + 800e3 * rng.uniform(),
                };
                gen::place(&mut sc, &f, 0.05, off, amp);
                let iq = sc.to_iq(10.0, &mut rng);
                let c0 = thread_cpu_s();
                match slice.as_mut() {
                    Some(s) => s.feed(&iq, &mut out),
                    None => rx.process_iq(&iq, &mut out),
                }
                cpu += thread_cpu_s() - c0;
                secs += sc.z.len() as f64 / rate;
                let mut hit = false;
                for b in out.drain(..) {
                    if o.verbose {
                        println!("  [{name} {snr:.0} dB frame {k}] {}", line(&b, false));
                    }
                    for m in &b.messages {
                        if slice.is_some() && (m.freq_hz - CENTRE - VFO_OFF).abs() > etere_dsp::ism::tuned::TUNED_HALF_HZ {
                            continue;
                        }
                        if m.protocol == f.protocol && m.id == f.id {
                            if f.fields.is_empty() || m.fields == f.fields || partial_meter_ok(&f.fields, m) {
                                hit = true;
                            } else {
                                wrong += 1;
                                println!("  wrong values [{name} {snr:.0} dB frame {k}] sent {:?}: {}", f.fields, message_line(m));
                            }
                        } else {
                            falsi += 1;
                            println!("  false [{name} {snr:.0} dB frame {k}] sent {} {}: {}", f.protocol, f.id, message_line(m));
                        }
                    }
                }
                ok += hit as usize;
            }
            row += &format!(" {:>7.1}%", 100.0 * ok as f64 / frames as f64);
        }
        println!("{name:<12} {:>9.1}{row}   {wrong:>5}  {falsi:>5}  {:.2}", bw / 1e3, 100.0 * cpu / secs.max(1e-9));
    }
    Ok(())
}

/// A Wireless M-Bus message with a later block invalid ("3 of 4 blocks"):
/// its header fields are those sent, it shows no reading, and its content
/// label is what the valid blocks allow (a frame in clear: "clear (not
/// interpreted)"; declared DLMS ciphering: that label, or "DLMS/COSEM (not
/// decoded)" when the declaration lies in the invalid block).
fn partial_meter_ok(sent: &[(&'static str, String)], m: &Message) -> bool {
    use etere_dsp::ism::proto::wmbus;
    if !wmbus::is_wmbus(m.protocol) {
        return false;
    }
    let Some((ok, all)) = m.validation.rsplit_once(" of ").and_then(|(a, b)| {
        let ok: usize = a.rsplit(' ').next()?.parse().ok()?;
        let all: usize = b.split(' ').next()?.parse().ok()?;
        Some((ok, all))
    }) else {
        return false;
    };
    if ok >= all {
        return false;
    }
    let content_like = |k: &str| k == "content" || k == "more" || k == "not interpreted" || wmbus::is_reading(k);
    let head = |f: &[(&'static str, String)]| f.iter().filter(|(k, _)| !content_like(k)).cloned().collect::<Vec<_>>();
    let label = |f: &[(&'static str, String)]| f.iter().find(|(k, _)| *k == "content").map(|(_, v)| v.clone()).unwrap_or_default();
    let (want, got) = (label(sent), label(&m.fields));
    let label_ok = match want.as_str() {
        "clear" => got == "clear (not interpreted)",
        "encrypted (DLMS ciphering)" => got == want || got == "DLMS/COSEM (not decoded)",
        _ => got == want,
    };
    label_ok && head(sent) == head(&m.fields) && !m.fields.iter().any(|(k, _)| content_like(k) && *k != "content")
}

/// Groups the bursts into emitters by frequency (within 15 kHz) and prints a summary.
fn emitters(all: &[BurstReport]) {
    let mut groups: Vec<(f64, Vec<&BurstReport>)> = Vec::new();
    let mut sorted: Vec<&BurstReport> = all.iter().filter(|b| b.image_of.is_none()).collect();
    sorted.sort_by(|a, b| a.freq_hz.total_cmp(&b.freq_hz));
    for b in sorted {
        match groups.last_mut() {
            Some((f, v)) if (b.freq_hz - *f).abs() < 15e3 => {
                v.push(b);
                *f = v.iter().map(|x| x.freq_hz).sum::<f64>() / v.len() as f64;
            }
            _ => groups.push((b.freq_hz, vec![b])),
        }
    }
    println!("emitters (bursts within 15 kHz):");
    for (f, v) in &groups {
        let mut v = v.clone();
        v.sort_by(|a, b| a.signal_time.total_cmp(&b.signal_time));
        let mut classes: BTreeMap<String, usize> = BTreeMap::new();
        let mut durs: Vec<f64> = Vec::new();
        let mut lv: Vec<f32> = Vec::new();
        let mut rows: BTreeMap<String, usize> = BTreeMap::new();
        for b in &v {
            if let Some(a) = &b.analysis {
                *classes.entry(format!("{} {}", a.class.name(), if matches!(a.class, ModClass::Ook | ModClass::Fsk) { a.code.name() } else { "" }).trim().to_string()).or_default() += 1;
                durs.push(a.on_s * 1e3);
                lv.push(a.level_db);
                for r in &a.rows {
                    if r.bits.len() >= 8 {
                        *rows.entry(if b.remote { masked(&r.bits) } else { r.bits.to_string() }).or_default() += 1;
                    }
                }
            }
        }
        durs.sort_by(|a, b| a.total_cmp(b));
        let med = |x: &[f64]| if x.is_empty() { 0.0 } else { x[x.len() / 2] };
        let gaps: Vec<f64> = v.windows(2).map(|w| w[1].signal_time - w[0].signal_time).collect();
        let mut gs = gaps.clone();
        gs.sort_by(|a, b| a.total_cmp(b));
        let mut top: Vec<(&String, &usize)> = rows.iter().collect();
        top.sort_by(|a, b| b.1.cmp(a.1));
        println!(
            "  {:9.4} MHz: {:4} bursts; {}; median duration {:.1} ms (min {:.1}, max {:.1}); S/N max {:.0} dB; median interval {:.2} s; first at {}",
            f / 1e6,
            v.len(),
            classes.iter().map(|(k, c)| format!("{k} x{c}")).collect::<Vec<_>>().join(", "),
            med(&durs),
            durs.first().copied().unwrap_or(0.0),
            durs.last().copied().unwrap_or(0.0),
            lv.iter().cloned().fold(0.0f32, f32::max),
            med(&gs),
            v.iter().take(6).map(|b| format!("{:.2}", b.signal_time)).collect::<Vec<_>>().join(" ")
        );
        for (r, c) in top.iter().take(3) {
            println!("      row {r} x{c}");
        }
    }
}

/// CPU time (user + kernel) of the calling thread, in seconds.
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
