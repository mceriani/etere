//! `--adsb-test`: Mode S / ADS-B decoding of an IQ recording, or the
//! synthetic measurements of the decoder.
//!
//! `etere --adsb-test --iq-file <f.iq> [--vfo 1090] [--seconds N] [--rx-pos lat,lon] [--frames] [--ac] [--fix1]
//!  [--front fir|box] [--gate-quiet x] [--gate-strict] [--profile] [--ac-gate on,off,gap,quiet,ratio]`
//! `etere --adsb-test --synth [--rates 2/12.5] [--count 200]`
//! `etere --adsb-test --noise <s> --rate <MS/s>`

use etere_dsp::adsb::frame::Content;
use etere_dsp::adsb::demod::{FrontEnd, Gate};
use etere_dsp::adsb::synth;
use etere_dsp::adsb::frame::{emergency_key, nacp_metres};
use etere_dsp::adsb::{code_emergency, cpr, AdsbConfig, AdsbDecoder, AdsbFrame, AdsbStats, Aircraft};
use std::collections::BTreeMap;
use std::io::Read;
use std::path::PathBuf;
use std::process::ExitCode;
use std::time::Instant;

#[derive(Default)]
struct Opts {
    iq: Option<PathBuf>,
    vfo_hz: Option<f64>,
    seconds: Option<f64>,
    rx: Option<(f64, f64)>,
    frames: bool,
    ac: bool,
    ac_gate: Option<Vec<f32>>,
    fix1: bool,
    boxcar: bool,
    gate_quiet: Option<f32>,
    gate_strict: Option<bool>,
    profile: bool,
    synth: bool,
    rates: Option<Vec<f64>>,
    count: usize,
    noise_s: Option<f64>,
    rate: Option<f64>,
}

fn parse(args: &[String]) -> Result<Opts, String> {
    let mut o = Opts { count: 200, ..Default::default() };
    let mut it = args.iter();
    let num = |v: &str, name: &str| v.replace(',', ".").parse::<f64>().map_err(|_| format!("{name}: invalid value: {v}"));
    while let Some(a) = it.next() {
        let mut value = |name: &str| it.next().cloned().ok_or_else(|| format!("{name}: missing value"));
        match a.as_str() {
            "--adsb-test" | "--no-log" => {}
            "--iq-file" => o.iq = Some(PathBuf::from(value("--iq-file")?)),
            "--vfo" => o.vfo_hz = Some(num(&value("--vfo")?, "--vfo")? * 1e6),
            "--seconds" => o.seconds = Some(num(&value("--seconds")?, "--seconds")?),
            "--rx-pos" => {
                let v = value("--rx-pos")?;
                let p: Vec<&str> = v.split(',').collect();
                let bad = || format!("--rx-pos: invalid position: {v} (e.g. 45.4642,9.19)");
                if p.len() != 2 {
                    return Err(bad());
                }
                let (lat, lon) = (p[0].trim().parse::<f64>().map_err(|_| bad())?, p[1].trim().parse::<f64>().map_err(|_| bad())?);
                if lat.abs() > 90.0 || lon.abs() > 180.0 {
                    return Err(bad());
                }
                o.rx = Some((lat, lon));
            }
            "--frames" => o.frames = true,
            "--ac" => o.ac = true,
            "--ac-gate" => {
                let v = value("--ac-gate")?;
                let g: Vec<f32> = v.split(',').map(|x| x.trim().parse::<f32>().map_err(|_| format!("--ac-gate: invalid value: {v}"))).collect::<Result<_, _>>()?;
                if g.len() != 5 {
                    return Err("--ac-gate wants five numbers: on,off,gap,quiet,ratio".into());
                }
                o.ac_gate = Some(g);
            }
            "--fix1" => o.fix1 = true,
            "--front" => match value("--front")?.as_str() {
                "fir" => o.boxcar = false,
                "box" => o.boxcar = true,
                v => return Err(format!("--front: {v} (fir, box)")),
            },
            "--gate-quiet" => o.gate_quiet = Some(num(&value("--gate-quiet")?, "--gate-quiet")? as f32),
            "--gate-strict" => o.gate_strict = Some(true),
            "--gate-loose" => o.gate_strict = Some(false),
            "--profile" => o.profile = true,
            "--synth" => o.synth = true,
            "--rates" => {
                let v = value("--rates")?;
                o.rates = Some(v.split(';').flat_map(|x| x.split('/')).map(|x| num(x, "--rates").map(|r| r * 1e6)).collect::<Result<_, _>>()?);
            }
            "--count" => o.count = num(&value("--count")?, "--count")? as usize,
            "--noise" => o.noise_s = Some(num(&value("--noise")?, "--noise")?),
            "--rate" => o.rate = Some(num(&value("--rate")?, "--rate")? * 1e6),
            other => return Err(format!("invalid option with --adsb-test: {other}")),
        }
    }
    if o.iq.is_none() && !o.synth && o.noise_s.is_none() {
        return Err("--adsb-test wants --iq-file <file.iq>, --synth or --noise <s> --rate <MS/s>".into());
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
    let r = if o.synth {
        run_synth(&o);
        Ok(())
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

const RATES: [f64; 7] = [2e6, 4e6, 8e6, 10e6, 12.5e6, 16e6, 20e6];

fn run_synth(o: &Opts) {
    let rates = o.rates.clone().unwrap_or(RATES.to_vec());
    let n = o.count;
    println!("Synthetic ADS-B test: {n} random DF17 frames per cell; S/N = peak power of the pulses over the noise in 2 MHz");
    println!("cell: decoded (valid CRC) / exact bit for bit / spurious");
    for &rate in &rates {
        for off in [0.0, 8e3, -8e3] {
            let mut line = format!("{:5.1} MS/s, offset {:+3.0} kHz:", rate / 1e6, off / 1e3);
            let mut tried = 0;
            for snr in [8.0, 10.0, 12.0, 15.0, 20.0] {
                let d = synth::measure(rate, off, snr, n, 1000 + (rate / 1e5) as u64 + snr as u64);
                tried += d.preambles;
                line += &format!("  {snr:2.0} dB {:3}/{:3}/{}", d.decoded, d.exact, d.spurious);
            }
            println!("{line}  (preambles {tried})");
        }
    }
    println!("Overlapping frames: the stronger by 6 dB (20 dB of S/N), delay 2-100 µs in both orders");
    for &rate in &rates {
        let d = synth::measure_overlap(rate, 20.0, n, 77 + (rate / 1e5) as u64);
        println!(
            "{:5.1} MS/s: the stronger decoded {}/{} ({:.0} %), exact {}, frames not sent {}",
            rate / 1e6,
            d.decoded,
            d.sent,
            100.0 * d.decoded as f64 / d.sent as f64,
            d.exact,
            d.spurious
        );
    }
}

fn print_stats(st: &AdsbStats) {
    let d = &st.demod;
    println!(
        "candidates for the comparison with the model {}; preambles tried {}; attempts with unknown format {}; discarded for incoherent bits {}; 112-bit frames with wrong CRC {}; 56-bit {}; address not known (DF0/4/5/16/20/21) {}",
        d.fitted,
        d.preambles, d.unknown_df, d.poor_fit, d.long_failed, d.short_failed, st.unknown_address
    );
    let per_df: Vec<String> = st.valid.iter().enumerate().filter(|(_, &v)| v > 0).map(|(df, v)| format!("DF{df} {v}")).collect();
    println!(
        "valid frames: {} ({}); corrected by one bit {}; positions discarded {}",
        st.valid.iter().sum::<u64>(),
        if per_df.is_empty() { "none".to_string() } else { per_df.join(", ") },
        st.corrected,
        st.positions_rejected
    );
}

fn run_noise(o: &Opts, secs: f64) -> Result<(), String> {
    let rate = o.rate.ok_or("--noise wants --rate <MS/s>")?;
    println!("Noise only: {secs:.0} s at {:.1} MS/s (Gaussian noise, 10 RMS counts per component)", rate / 1e6);
    let mut dec = AdsbDecoder::new(AdsbConfig { fix_single_bit: o.fix1, ..AdsbConfig::new(rate, 0.0) });
    apply_gate(o, dec.gate_mut());
    let mut rng = synth::Rng(12345);
    let block = 1usize << 17;
    let mut iq = vec![0i8; 2 * block];
    let mut out = Vec::new();
    let total = (secs * rate) as usize;
    let mut done = 0;
    let t = Instant::now();
    while done < total {
        for v in iq.as_chunks_mut::<2>().0 {
            let (a, b) = rng.gauss();
            v[0] = (a * 10.0).round().clamp(-128.0, 127.0) as i8;
            v[1] = (b * 10.0).round().clamp(-128.0, 127.0) as i8;
        }
        dec.process_iq(&iq, &mut out);
        done += block;
    }
    println!("time {:.1} s (includes the noise generation)", t.elapsed().as_secs_f64());
    print_stats(&dec.stats());
    for f in &out {
        println!("FALSE: [{:9.6}] {} {}", f.time, f.frame.hex(), f.content.describe());
    }
    println!("frames accepted: {}", out.len());
    Ok(())
}

#[derive(Default)]
struct Summary {
    callsign: Option<String>,
    frames: u32,
    first: f64,
    last: f64,
    track: Vec<(f64, f64, f64)>,
    altitudes: Vec<i32>,
    speed: Option<f32>,
    track_deg: Option<f32>,
    squawk: Option<u16>,
    max_level: f32,
}

fn run_iq(o: &Opts) -> Result<(), String> {
    let path = o.iq.as_ref().expect("checked");
    let meta_path = path.with_extension("meta");
    let meta = std::fs::read_to_string(&meta_path).map_err(|e| format!("{}: {e}", meta_path.display()))?;
    let centre = meta_value(&meta, "centre_hz").ok_or("metadata without centre_hz")?;
    let rate = meta_value(&meta, "rate").ok_or("metadata without rate")?;
    if !RATES.iter().any(|&r| (r - rate).abs() < 1.0) {
        return Err(format!("sample rate {rate} not expected"));
    }
    let offset = o.vfo_hz.map(|v| v - centre).unwrap_or(0.0);
    if offset.abs() > 0.45 * rate {
        return Err(format!("{:.4} MHz is outside the recording (centre {:.4} MHz)", centre / 1e6 + offset / 1e6, centre / 1e6));
    }
    println!(
        "ADS-B from {}: centre {:.4} MHz, {:.1} MS/s, 1090 MHz at {:+.1} kHz from the centre{}",
        path.display(),
        centre / 1e6,
        rate / 1e6,
        offset / 1e3,
        if o.vfo_hz.is_none() && (centre - 1090e6).abs() > 1e6 { " (recording read as if it were at 1090 MHz)" } else { "" }
    );
    let mut dec = AdsbDecoder::new(AdsbConfig {
        receiver: o.rx,
        fix_single_bit: o.fix1,
        front_end: if o.boxcar { FrontEnd::Boxcar } else { FrontEnd::Fir },
        ..AdsbConfig::new(rate, offset)
    });
    apply_gate(o, dec.gate_mut());
    dec.demod_mut().profile = o.profile;
    dec.keep_replies = o.ac;
    if let (Some(v), Some(g)) = (&o.ac_gate, dec.demod_mut().ac_gate_mut()) {
        (g.on, g.off, g.gap, g.quiet, g.framing_ratio) = (v[0], v[1], v[2], v[3], v[4]);
    }
    let mut f = std::fs::File::open(path).map_err(|e| format!("{}: {e}", path.display()))?;
    let limit = o.seconds.map(|s| (s * rate * 2.0) as u64).unwrap_or(u64::MAX);
    let mut buf = vec![0u8; 1 << 18];
    let mut ib: Vec<i8> = Vec::with_capacity(1 << 18);
    let mut out: Vec<AdsbFrame> = Vec::new();
    let mut done = 0u64;
    let (mut peak, mut clipped) = (0i32, 0u64);
    let mut t_dec = 0.0f64;
    let mut cpu = 0.0f64;
    let mut sum: BTreeMap<u32, Summary> = BTreeMap::new();
    let mut best: Option<AdsbFrame> = None;
    let mut ended = false;
    while !ended {
        let want = ((limit.saturating_sub(done)) as usize).min(buf.len()) & !1;
        let n = if want == 0 { 0 } else { f.read(&mut buf[..want]).map_err(|e| e.to_string())? };
        // End of the input: the samples waiting for a whole segment.
        ended = n == 0;
        done += n as u64;
        ib.clear();
        ib.extend(buf[..n & !1].iter().map(|&v| v as i8));
        for &v in &ib {
            let a = (v as i32).abs();
            peak = peak.max(a);
            clipped += (a >= 127) as u64;
        }
        let t0 = Instant::now();
        let c0 = thread_cpu_s();
        if ended {
            dec.flush(&mut out);
        } else {
            dec.process_iq(&ib, &mut out);
        }
        t_dec += t0.elapsed().as_secs_f64();
        cpu += thread_cpu_s() - c0;
        for r in dec.replies.drain(..) {
            println!("ac {:.6} {:04o} {} {:.1}", r.time, r.code, r.ident as u8, r.level_db);
        }
        for fr in out.drain(..) {
            if o.frames {
                let pos = fr.position.map(|p| format!(" -> {:.5} {:.5}", p.lat, p.lon)).unwrap_or_default();
                let mb = fr.commb.as_ref().map(|m| format!("; {}", m.describe())).unwrap_or_default();
                println!("[{:9.6}] {:<28} {:06X} {:5.1} dB  {}{mb}{}", fr.time, fr.frame.hex(), fr.address, fr.level_db, fr.content.describe(), pos);
            }
            let s = sum.entry(fr.address).or_insert_with(|| Summary { first: fr.time, ..Default::default() });
            s.frames += 1;
            s.last = fr.time;
            s.max_level = s.max_level.max(fr.level_db);
            if let Some(p) = fr.position {
                s.track.push((fr.time, p.lat, p.lon));
            }
            match &fr.content {
                Content::Identification { callsign, .. } => s.callsign = Some(callsign.trim_end().to_string()),
                Content::AirbornePosition { altitude_ft: Some(a), .. } | Content::Altitude { altitude_ft: Some(a) } => s.altitudes.push(*a),
                Content::GroundVelocity { speed_kt, track_deg, .. } => {
                    s.speed = *speed_kt;
                    s.track_deg = *track_deg;
                }
                Content::Identity { squawk } => s.squawk = Some(*squawk),
                _ => {}
            }
            if best.as_ref().is_none_or(|b| fr.level_db > b.level_db) {
                best = Some(fr);
            }
        }
    }
    let secs = done as f64 / 2.0 / rate;
    println!(
        "{:.1} s read; ADC: peak {peak} counts, samples at the limit {:.4} %; noise {:.1} dBFS in the working band",
        secs,
        100.0 * clipped as f64 / done.max(1) as f64,
        10.0 * (dec.noise_power() as f64).max(1e-12).log10()
    );
    print_stats(&dec.stats());
    if let Some(b) = &best {
        println!("strongest frame: {:.1} dB above the noise (peak power of the pulses over the noise in the working band), {:06X} at {:.3} s", b.level_db, b.address, b.time);
    }
    println!("distinct aircraft: {}", sum.len());
    // Name, speed and track from the decoder's table when the frames
    // above did not give them (name and speed from the replies).
    let now = dec.time();
    for a in dec.aircraft() {
        if let Some(s) = sum.get_mut(&a.address) {
            if s.callsign.is_none() {
                s.callsign = a.name(now).map(|n| n.0);
            }
            if s.speed.is_none() {
                let (v, t, _) = a.speed_track(now);
                s.speed = v;
                s.track_deg = s.track_deg.or(t);
            }
        }
    }
    for (addr, s) in &sum {
        let pos = s.track.last().map(|p| format!("{:9.5} {:10.5}", p.1, p.2)).unwrap_or_else(|| format!("{:>20}", "-"));
        let alt = s.altitudes.last().map(|a| format!("{a:6} ft")).unwrap_or_else(|| "     - ft".into());
        let spd = s.speed.map(|v| format!("{v:5.0} kt")).unwrap_or_else(|| "    - kt".into());
        let trk = s.track_deg.map(|v| format!("{v:5.1}°")).unwrap_or_else(|| "    -°".into());
        let sq = s.squawk.map(|v| format!(" squawk {v:04o}")).unwrap_or_default();
        println!(
            "  {addr:06X} {:<8} {pos} {alt} {spd} {trk}  frames {:4}  from {:7.2} s to {:7.2} s  max {:4.1} dB{sq}",
            s.callsign.as_deref().unwrap_or("-"),
            s.frames,
            s.first,
            s.last,
            s.max_level
        );
    }
    let mut planes: Vec<&Aircraft> = dec.aircraft().collect();
    planes.sort_by_key(|a| a.address);
    for a in planes {
        if let Some(l) = extra_line(a, now) {
            println!("{l}");
        }
    }
    if dec.mode_ac() {
        let st = dec.stats().ac;
        let rows: Vec<_> = dec.ac_rows().iter().filter(|r| r.shown).collect();
        println!(
            "modeac summary: clean replies {} ({:.1}/s); dropped as a Mode S aircraft {}; undetermined {}; aircraft listed {}",
            st.clean,
            st.clean as f64 / secs.max(1e-9),
            st.dropped,
            st.undetermined,
            rows.len()
        );
        let rj = dec.demod().ac_rejects();
        let words: Vec<String> = etere_dsp::adsb::modeac::REJECTS.iter().chain(["touching a Mode S frame"].iter()).zip(rj).map(|(w, n)| format!("{w} {n}")).collect();
        println!("modeac candidates rejected: {}", words.join(", "));
        for r in rows {
            println!(
                "modeac aircraft: code={:04o} altitude_ft={} ident={} replies={} first={:.2} last={:.2} level_db={:.1}",
                r.code,
                r.altitude_ft.map_or("none".to_string(), |a| a.to_string()),
                if r.ident { "yes" } else { "no" },
                r.replies,
                r.first,
                r.last,
                r.level_db
            );
        }
    } else {
        println!("modeac: not attempted below 8 MS/s");
    }
    // Self-consistency: positions forming a track, plausible altitudes and speeds.
    println!("consistency:");
    let mut problems = 0;
    for (addr, s) in &sum {
        let mut worst = 0.0f64;
        let mut jumps = 0;
        for w in s.track.windows(2) {
            let d = cpr::distance_km((w[0].1, w[0].2), (w[1].1, w[1].2));
            let dt = (w[1].0 - w[0].0).max(1e-3);
            let v = d / dt;
            worst = worst.max(v);
            if d > 5.0 * dt.max(1.0) {
                jumps += 1;
            }
        }
        let bad_alt = s.altitudes.iter().filter(|&&a| !(-1500..=60000).contains(&a)).count();
        let alt_span = match (s.altitudes.iter().min(), s.altitudes.iter().max()) {
            (Some(a), Some(b)) => b - a,
            _ => 0,
        };
        let bad_spd = s.speed.is_some_and(|v| v > 700.0);
        problems += jumps + bad_alt + bad_spd as usize;
        let dist = match (o.rx, s.track.last()) {
            (Some(r), Some(p)) => format!(", {:.0} km from the receiver", cpr::distance_km(r, (p.1, p.2))),
            _ => String::new(),
        };
        println!(
            "  {addr:06X}: {} positions, maximum step {:.3} km/s, jumps over 5 km/s {jumps}; altitudes {} (range {alt_span} ft, off scale {bad_alt}); speed {}{dist}",
            s.track.len(),
            worst,
            s.altitudes.len(),
            if bad_spd { "NOT plausible" } else { "plausible or absent" }
        );
    }
    println!("consistency: {}", if problems == 0 { "OK".to_string() } else { format!("{problems} PROBLEMS") });
    println!(
        "speed: CPU time of the decoder {:.2} s for {:.1} s of signal = {:.1} % of a core (elapsed time {:.2} s = {:.1} %)",
        cpu,
        secs,
        100.0 * cpu / secs.max(1e-9),
        t_dec,
        100.0 * t_dec / secs.max(1e-9)
    );
    if o.profile {
        let p = dec.demod().prof;
        let (a, b, c) = (p.front_end.as_secs_f64(), p.preamble.as_secs_f64(), p.bits.as_secs_f64());
        let tot = (a + b + c).max(1e-9);
        println!(
            "breakdown (elapsed time): input {:.2} s ({:.0} %), preambles {:.2} s ({:.0} %), bits {:.2} s ({:.0} %)",
            a,
            100.0 * a / tot,
            b,
            100.0 * b / tot,
            c,
            100.0 * c / tot
        );
    }
    let st = dec.stats();
    let crc = st.demod.long_failed + st.demod.short_failed;
    let overlay = st.unknown_address;
    let day = 86400.0 / secs.max(1e-9) / 16_777_216.0;
    let k = sum.len().max(1) as f64;
    println!(
        "false frames expected: {crc} DF11/17/18 candidates rejected by the CRC ({:.1}/s) -> {:.3} per day; {overlay} candidates with overlaid address ({:.1}/s) x {} known aircraft -> {:.3} per day",
        crc as f64 / secs.max(1e-9),
        crc as f64 * day,
        overlay as f64 / secs.max(1e-9),
        k as u64,
        overlay as f64 * k * day
    );
    Ok(())
}

fn yes(b: bool) -> &'static str {
    if b {
        "yes"
    } else {
        "no"
    }
}

/// `extra <ADDRESS>: key=value ...` with the values known at `now`, or None.
fn extra_line(a: &Aircraft, now: f64) -> Option<String> {
    let x = a.extra(now);
    let mut k: Vec<String> = Vec::new();
    if let Some((_, commb)) = a.name(now) {
        k.push(format!("name_src={}", if commb { "commb" } else { "adsb" }));
    }
    if let Some(v) = x.gnss_alt_ft {
        k.push(format!("gnss_alt_ft={v}"));
    }
    if let Some(v) = x.sel_alt_ft {
        k.push(format!("sel_alt_ft={v} sel_alt_src={}", if x.sel_alt_fms { "fms" } else { "mcp" }));
    }
    if let Some(v) = x.baro_hpa {
        k.push(format!("baro_hpa={v:.1}"));
    }
    if let Some(v) = x.sel_hdg_deg {
        k.push(format!("sel_hdg_deg={v:.1}"));
    }
    if let Some(m) = x.modes {
        let s = m.keys();
        k.push(format!("modes={}", if s.is_empty() { "none".to_string() } else { s }));
    }
    if let Some(v) = x.tcas {
        k.push(format!("tcas={}", yes(v)));
    }
    if let Some(n) = x.nacp {
        k.push(format!("nacp={n}"));
        if let Some(m) = nacp_metres(n) {
            k.push(format!("accuracy_m={m}"));
        }
    }
    if let Some(v) = x.sil {
        k.push(format!("sil={v}"));
    }
    if let Some(v) = x.version {
        k.push(format!("version={v}"));
    }
    let by_code = a.squawk.and_then(code_emergency);
    let em = match (x.emergency, by_code) {
        (Some(e), _) if e != 0 => Some(e),
        (_, Some(c)) => Some(c),
        (e, None) => e,
    };
    if let Some(e) = em {
        k.push(format!("emergency={}", emergency_key(e)));
    }
    for (name, v) in [("alert", x.alert), ("ident", x.ident), ("ground", x.ground), ("acas", x.acas)] {
        if let Some(v) = v {
            k.push(format!("{name}={}", yes(v)));
        }
    }
    if let Some(v) = x.ias_kt {
        k.push(format!("ias_kt={v:.0}"));
    }
    if let Some(v) = x.mach {
        k.push(format!("mach={v:.3}"));
    }
    if let Some(v) = x.tas_kt {
        k.push(format!("tas_kt={v:.0}"));
    }
    if let Some(v) = x.mag_hdg_deg {
        k.push(format!("mag_hdg_deg={v:.1}"));
    }
    if let Some(v) = x.roll_deg {
        k.push(format!("roll_deg={v:.1}"));
    }
    if let Some(v) = x.turn_deg_s {
        k.push(format!("turn_deg_s={v:.2}"));
    }
    if let Some(v) = x.baro_rate_fpm {
        k.push(format!("baro_rate_fpm={v}"));
    }
    if let Some(v) = x.inertial_rate_fpm {
        k.push(format!("inertial_rate_fpm={v}"));
    }
    if a.speed_track(now).0.is_some() {
        k.push(format!("speed_src={}", if x.speed_from_replies { "commb" } else { "adsb" }));
    }
    let c = x.commb_counts;
    if c.iter().sum::<u32>() > 0 {
        k.push(format!("commb={}/{}/{}/{}/{}", c[0], c[1], c[2], c[3], c[4]));
    }
    (!k.is_empty()).then(|| format!("extra {:06X}: {}", a.address, k.join(" ")))
}

fn apply_gate(o: &Opts, g: &mut Gate) {
    if let Some(q) = o.gate_quiet {
        g.quiet = q;
    }
    if let Some(v) = o.gate_strict {
        g.strict = v;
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
