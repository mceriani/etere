//! Automatic squelch (`Receiver::set_squelch_auto`) in the level modes,
//! with synthetic signals: the threshold comes from the noise beside the
//! channel in a display spectrum frame (8192 points, 30 frames/s, as the
//! app computes it), so it follows the gain; noise alone never opens.

use etere_dsp::synth::{generate_modulated, power_for_snr, Audio, ModulatedSpec, Modulation};
use etere_dsp::{Mode, Receiver, Spectrum, Window};

const FS: u32 = 1_000_000;
const FPS: usize = 30;
const FFT: usize = 8192;
/// Squelch state sampled this often, s.
const TICK_S: f64 = 0.001;

struct Rng(u64);

impl Rng {
    fn next(&mut self) -> f64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        (self.0 >> 11) as f64 / (1u64 << 53) as f64
    }
    fn gauss(&mut self) -> f64 {
        let (u, v) = (self.next().max(1e-12), self.next());
        (-2.0 * u.ln()).sqrt() * (2.0 * std::f64::consts::PI * v).cos()
    }
}

/// Complex Gaussian noise of `sigma` counts per component plus `signal`
/// (interleaved i8 counts).
fn mix(n: usize, sigma: f64, signal: Option<&[i8]>, rng: &mut Rng) -> Vec<i8> {
    (0..2 * n)
        .map(|i| (rng.gauss() * sigma + signal.map_or(0.0, |x| x[i] as f64)).round().clamp(-127.0, 127.0) as i8)
        .collect()
}

/// A receiver with the automatic squelch on, fed like the DSP thread:
/// blocks of one display frame, the spectrum of each frame's last samples.
struct Chain {
    rx: Receiver,
    sp: Spectrum,
    frame: Vec<f32>,
    audio: Vec<f32>,
    t: f64,
    hist: Vec<i8>,
    since: usize,
    /// (time, open, threshold) every TICK_S.
    log: Vec<(f64, bool, f32)>,
}

impl Chain {
    fn new(mode: Mode, bw: f32, offset: f64) -> Chain {
        let mut rx = Receiver::new(FS);
        rx.set_mode(mode);
        rx.set_bandwidth(bw);
        rx.set_offset(offset);
        rx.set_squelch_auto(true);
        rx.set_squelch(Some(-60.0));
        Chain { rx, sp: Spectrum::new(FFT, Window::BlackmanHarris), frame: Vec::new(), audio: Vec::new(), t: 0.0, hist: Vec::new(), since: 0, log: Vec::new() }
    }

    /// Feeds `iq` in 1 ms blocks; a spectrum frame of the latest FFT
    /// samples every 1/FPS s (the DSP thread's frame clock).
    fn feed(&mut self, iq: &[i8]) {
        let flen = FS as usize / FPS;
        let tick = (FS as f64 * TICK_S) as usize;
        for c in iq.chunks(2 * tick) {
            self.audio.clear();
            self.rx.process(c, &mut self.audio);
            self.t += (c.len() / 2) as f64 / FS as f64;
            self.hist.extend_from_slice(c);
            if self.hist.len() > 2 * FFT {
                self.hist.drain(..self.hist.len() - 2 * FFT);
            }
            self.since += c.len() / 2;
            if self.since >= flen && self.hist.len() == 2 * FFT {
                self.since -= flen;
                self.sp.compute(&self.hist, &mut self.frame);
                self.rx.spectrum_frame(&self.frame, flen as f64 / FS as f64);
            }
            self.log.push((self.t, self.rx.squelch_open(), self.rx.auto_threshold().unwrap_or(f32::NAN)));
        }
    }

    fn open_time(&self, from: f64, to: f64) -> f64 {
        self.log.iter().filter(|l| l.0 > from && l.0 <= to && l.1).count() as f64 * TICK_S
    }

    fn first_open(&self, from: f64) -> Option<f64> {
        self.log.iter().find(|l| l.0 > from && l.1).map(|l| l.0 - from)
    }

    fn intervals(&self) -> String {
        let mut out = String::new();
        let mut start = None;
        for l in &self.log {
            match (l.1, start) {
                (true, None) => start = Some(l.0),
                (false, Some(s)) => {
                    out += &format!("{:.3}-{:.3} ", s, l.0);
                    start = None;
                }
                _ => {}
            }
        }
        if let Some(s) = start {
            out += &format!("{s:.3}-end");
        }
        out
    }

    fn threshold_at(&self, t: f64) -> f32 {
        self.log.iter().find(|l| l.0 >= t).map_or(f32::NAN, |l| l.2)
    }
}

/// Noise in the channel, dBFS, for `sigma` counts per component.
fn channel_noise_dbfs(sigma: f64, nbw: f64) -> f32 {
    let p = 2.0 * (sigma / 128.0).powi(2) * nbw / FS as f64;
    (10.0 * p.log10()) as f32
}

/// A2: noise only, then the whole input +20 dB, later -20 dB: after each
/// step the threshold is right within 1 s (a false opening after the
/// upward step lasts at most 1 s) and a carrier 10 dB over the new noise
/// opens.
#[test]
fn follows_the_gain() {
    let (sigma, bw, off) = (2.0, 8_000.0, 150_000.0);
    let mut rng = Rng(7);
    let mut c = Chain::new(Mode::Am, bw, off);
    let carrier = |n: usize, snr_db: f64, sigma: f64| -> Vec<i8> {
        // A carrier at the channel centre, snr_db over the noise in the channel.
        let a = (2.0 * sigma * sigma * bw as f64 / FS as f64 * 10f64.powf(snr_db / 10.0)).sqrt();
        let w = 2.0 * std::f64::consts::PI * off / FS as f64;
        (0..n).flat_map(|i| [(a * (w * i as f64).cos()).round() as i8, (a * (w * i as f64).sin()).round() as i8]).collect()
    };
    let sec = FS as usize;
    // 0-5 s noise; 5-10 s noise x10 (+20 dB) with a carrier 10 dB over it at
    // 7-8 s; 10-15 s back (-20 dB) with a carrier 10 dB over at 12-13 s.
    c.feed(&mix(5 * sec, sigma, None, &mut rng));
    let base_thr = c.threshold_at(4.9);
    let up = sigma * 10.0;
    c.feed(&mix(2 * sec, up, None, &mut rng));
    let car = carrier(sec, 10.0, up);
    c.feed(&mix(sec, up, Some(&car), &mut rng));
    c.feed(&mix(2 * sec, up, None, &mut rng));
    c.feed(&mix(2 * sec, sigma, None, &mut rng));
    let car = carrier(sec, 10.0, sigma);
    c.feed(&mix(sec, sigma, Some(&car), &mut rng));
    c.feed(&mix(2 * sec, sigma, None, &mut rng));
    let n_lo = channel_noise_dbfs(sigma, bw as f64);
    let n_hi = channel_noise_dbfs(up, bw as f64);
    let (t_up, t_dn) = (c.threshold_at(6.0), c.threshold_at(11.0));
    let (f_up, f_dn) = (c.threshold_at(9.9), c.threshold_at(14.9));
    println!(
        "noise {n_lo:.1} / {n_hi:.1} dBFS; threshold before {base_thr:.1}, 1 s after +20 dB {t_up:.1} (settled {f_up:.1}), 1 s after -20 dB {t_dn:.1} (settled {f_dn:.1})"
    );
    println!(
        "open: 0-5 s {:.3} s, 5-6 s {:.3} s, 6-7 s {:.3} s, carrier 7-8 s {:.3} s (after {:?} s), 8.5-12 s {:.3} s, carrier 12-13 s {:.3} s (after {:?}), 13.5-15 s {:.3} s",
        c.open_time(0.0, 5.0),
        c.open_time(5.0, 6.0),
        c.open_time(6.0, 7.0),
        c.open_time(7.0, 8.0),
        c.first_open(7.0),
        c.open_time(8.5, 12.0),
        c.open_time(12.0, 13.0),
        c.first_open(12.0),
        c.open_time(13.5, 15.0)
    );
    println!("open intervals: {}", c.intervals());
    assert!((t_up - f_up).abs() < 1.0 && (t_dn - f_dn).abs() < 1.0);
    assert!((f_up - f_dn - 20.0).abs() < 1.0);
    assert!(c.open_time(0.0, 5.0) == 0.0);
    assert!(c.open_time(5.0, 6.0) <= 1.0 && c.open_time(6.0, 7.0) == 0.0);
    assert!(c.first_open(7.0).is_some_and(|d| d < 0.15) && c.open_time(7.0, 8.0) > 0.84);
    assert!(c.open_time(8.5, 12.0) == 0.0 && c.open_time(13.5, 15.0) == 0.0);
    assert!(c.first_open(12.0).is_some_and(|d| d < 0.15) && c.open_time(12.0, 13.0) > 0.84);
}

/// A5: noise alone never opens in 60 s (USB, WFM).
#[test]
fn noise_alone_never_opens() {
    for (mode, bw, off) in [(Mode::Usb, 2_800.0, 120_000.0), (Mode::Wfm, 180_000.0, 0.0), (Mode::Am, 8_000.0, -200_000.0)] {
        let mut rng = Rng(11);
        let mut c = Chain::new(mode, bw, off);
        for _ in 0..60 {
            c.feed(&mix(FS as usize, 3.0, None, &mut rng));
        }
        let open = c.open_time(0.0, 61.0);
        println!("{mode:?}: open {open:.3} s of 60, threshold {:.1} dBFS, level {:.1}, noise {:.1}", c.threshold_at(59.0), c.rx.signal_level_dbfs(), channel_noise_dbfs(3.0, etere_dsp::sqauto::noise_bandwidth_hz(mode, bw as f64)));
        assert_eq!(open, 0.0, "{mode:?}");
    }
}

/// A5: speech-like SSB 10 dB over the noise in 2.7 kHz opens within 150 ms
/// of each talkspurt that follows a pause longer than the hang, and stays
/// open through it (only pauses longer than the hang close it).
#[test]
fn ssb_speech_opens_and_holds() {
    let (sigma, off, secs) = (3.0, 120_000.0, 20usize);
    let n = secs * FS as usize;
    let noise_rms = sigma / 128.0;
    let spec = ModulatedSpec {
        sample_rate: FS as f64,
        offset_hz: off,
        power: power_for_snr(noise_rms, FS as f64, 2_700.0, 10.0),
        modulation: Modulation::Usb,
        audio: Audio::Speech,
        noise_rms: 0.0,
        seed: 5,
    };
    let mut clean = generate_modulated(&spec, n);
    // Overs of 2.4 s with 1.6 s pauses (longer than the hang), the speech's
    // own syllables and short gaps inside.
    for (i, v) in clean.iter_mut().enumerate() {
        if (i / 2) as f64 / FS as f64 % 4.0 >= 2.4 {
            *v = 0;
        }
    }
    // Speech envelope (truth): 20 ms power of the clean signal.
    let w = (0.02 * FS as f64) as usize;
    let p: Vec<f64> = clean.chunks(2 * w).map(|c| c.iter().map(|&v| (v as f64).powi(2)).sum::<f64>() / w as f64).collect();
    let pmax = p.iter().cloned().fold(0.0, f64::max);
    let on: Vec<bool> = p.iter().map(|&v| v > pmax * 1e-2).collect();
    // Talkspurts: merge gaps shorter than the hang.
    let hang = etere_dsp::sqauto::hang_s(Mode::Usb);
    let mut spurts: Vec<(f64, f64)> = Vec::new();
    for (i, &o) in on.iter().enumerate() {
        let t = i as f64 * 0.02;
        if o {
            match spurts.last_mut() {
                Some(s) if t - s.1 < hang - 0.05 => s.1 = t + 0.02,
                _ => spurts.push((t, t + 0.02)),
            }
        }
    }
    let mut rng = Rng(3);
    let mut c = Chain::new(Mode::Usb, 2_800.0, off);
    c.feed(&mix(n, sigma, Some(&clean), &mut rng));
    let mut worst_onset = 0.0f64;
    let mut closed_inside = 0.0f64;
    for &(s, e) in spurts.iter().filter(|s| s.0 > 1.0) {
        let d = c.first_open(s - 0.001).map_or(9.9, |t| if c.log.iter().any(|l| l.0 > s - 0.001 && l.0 <= s && l.1) { 0.0 } else { t });
        worst_onset = worst_onset.max(d);
        closed_inside += (e - s) - c.open_time(s + 0.15, e) - 0.15;
    }
    // Closed in the pauses once the hang (and the level's decay) is over.
    let in_pauses: f64 = spurts.windows(2).map(|w| c.open_time(w[0].1 + hang + 0.2, w[1].0)).sum();
    println!(
        "{} talkspurts, worst onset {:.0} ms, closed inside {:.3} s, open in the pauses {:.3} s, open {:.1} s of {secs}",
        spurts.len(),
        worst_onset * 1e3,
        closed_inside,
        in_pauses,
        c.open_time(0.0, secs as f64)
    );
    assert!(spurts.len() >= 4);
    assert_eq!(in_pauses, 0.0);
    assert!(worst_onset < 0.15, "{worst_onset}");
    assert!(closed_inside < 0.05, "{closed_inside}");
}


/// A6: manual squelch and squelch off give sample-identical audio whatever
/// happened to the automatic one before (chosen, measured, left), with
/// spectrum frames still fed; together with
/// `demod::tests::level_squelch_audio_is_unchanged` (the demodulator's
/// gating against the old code), the manual path is the old one.
#[test]
fn manual_and_off_are_unchanged() {
    let mut rng = Rng(5);
    let sec = FS as usize;
    let off = 100_000.0;
    let w = 2.0 * std::f64::consts::PI * off / FS as f64;
    // Noise with a carrier keyed on and off around the threshold.
    let car: Vec<i8> = (0..3 * sec)
        .flat_map(|i| {
            let a = if (i / 150_000) % 2 == 1 { 3.0 } else { 0.0 };
            [(a * (w * i as f64).cos()).round() as i8, (a * (w * i as f64).sin()).round() as i8]
        })
        .collect();
    let iq = mix(3 * sec, 2.0, Some(&car), &mut rng);
    for mode in [Mode::Am, Mode::Usb, Mode::Nfm, Mode::Wfm] {
        for manual in [Some(-52.0f32), None] {
            let mut a = Chain::new(mode, mode.default_bandwidth(), off);
            a.rx.set_squelch_auto(false);
            a.rx.set_squelch_hysteresis(4.0);
            a.rx.set_squelch(manual);
            // The other went through the automatic squelch first.
            let mut b = Chain::new(mode, mode.default_bandwidth(), off);
            b.rx.set_squelch(Some(-30.0));
            b.rx.set_squelch_hysteresis(4.0);
            b.rx.set_squelch_auto(false);
            b.rx.set_squelch(manual);
            let mut fresh = Receiver::new(FS);
            fresh.set_mode(mode);
            fresh.set_bandwidth(mode.default_bandwidth());
            fresh.set_offset(off);
            // Switched on before any sample like the other two (it then
            // starts muted and ramps up if switched off: old behaviour).
            fresh.set_squelch(Some(-60.0));
            fresh.set_squelch_hysteresis(4.0);
            fresh.set_squelch(manual);
            let (mut ua, mut ub, mut uf) = (Vec::new(), Vec::new(), Vec::new());
            for c in iq.chunks(2 * sec / FPS) {
                a.rx.process(c, &mut ua);
                b.rx.process(c, &mut ub);
                fresh.process(c, &mut uf);
                a.sp.compute(&c[c.len().saturating_sub(2 * FFT)..], &mut a.frame);
                a.rx.spectrum_frame(&a.frame, 1.0 / FPS as f64);
                b.rx.spectrum_frame(&a.frame, 1.0 / FPS as f64);
            }
            let opened = ua.iter().filter(|v| **v != 0.0).count();
            println!("{mode:?} {manual:?}: {} samples, {opened} not muted", ua.len());
            assert!(ua == ub && ua == uf, "{mode:?} {manual:?}");
            if manual.is_some() && mode != Mode::Wfm {
                assert!(opened > 0 && opened < ua.len(), "{mode:?}: the test should open and close");
            }
        }
    }
}
