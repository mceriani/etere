//! The DSP thread loop. Allocation-free per block once warmed up: every
//! buffer is sized at start (or when the user changes rate / FFT size).

use std::sync::atomic::Ordering;
use std::sync::mpsc::{Receiver as CmdReceiver, TryRecvError};
use std::sync::Arc;
use std::time::{Duration, Instant};

use etere_dsp::spectrum::MAX_SIZE;
use etere_dsp::{Receiver, Spectrum, Window};

use etere_dsp::AdcMeter;

use super::auto::AutoRun;
use super::scan::ScanRun;
use super::{Command, EngineParams, Failure, RepaintFn, RunState, Shared};
use crate::audio::{self, AudioOutput, AudioSink, DriftControl, AUDIO_RATE, TARGET_FILL};
use crate::source::{OpenError, Source, SourceError};

const RECV_TIMEOUT: Duration = Duration::from_millis(100);
const STATS_PERIOD: Duration = Duration::from_millis(250);
/// Audio fade per output sample (48 kHz): 0 -> 1 in 5 ms.
const FADE_STEP: f32 = 1.0 / 240.0;
/// Resets tried after a stall before giving up.
const RECOVERY_ATTEMPTS: u32 = 3;

struct FrameClock {
    interval: u64,
    since: u64,
}

impl FrameClock {
    fn new(rate: u32, fps: u32) -> FrameClock {
        let interval = (rate / fps.max(1)) as u64;
        FrameClock { interval, since: interval }
    }

    /// Accounts `n` samples; true when a frame is due.
    fn tick(&mut self, n: u64) -> bool {
        self.since += n;
        if self.since >= self.interval {
            // Never accumulate a backlog of frames.
            self.since = (self.since - self.interval).min(self.interval);
            true
        } else {
            false
        }
    }
}

pub(super) fn run(
    p: EngineParams,
    cmds: CmdReceiver<Command>,
    shared: Arc<Shared>,
    sink: AudioSink,
    repaint: Option<RepaintFn>,
) {
    let notify = || {
        if let Some(r) = &repaint {
            r();
        }
    };
    // Everything slow (DSP chain, buffers, audio device) is set up before
    // the source starts streaming, so no samples pile up and get dropped.
    let mut rate = p.source.rate;
    let mut center = p.source.center_hz;
    let mut rx = Receiver::new(rate);
    rx.set_mode(p.mode);
    rx.set_bandwidth(p.bandwidth);
    rx.set_offset(p.offset);
    rx.set_squelch(p.squelch);
    stats_nan(&shared);
    let mut spectrum = Spectrum::new(p.fft_size, Window::BlackmanHarris);
    let mut fps = p.fps;
    let mut clock = FrameClock::new(rate, fps);
    let mut frame: Vec<f32> = Vec::with_capacity(MAX_SIZE);
    // Sliding window of the latest samples, used when blocks are shorter
    // than the FFT.
    let mut hist: Vec<i8> = Vec::with_capacity(2 * MAX_SIZE);
    let mut audio_buf: Vec<f32> = Vec::with_capacity(1 << 16);
    // Speech noise reduction (off until the window or a test mode says).
    let mut denoise = etere_dsp::NoiseReducer::new();
    // Method asked for; held off while the mode is WFM (music).
    let mut denoise_want: Option<etere_dsp::DenoiseMethod> = None;
    let mut drift = DriftControl::new();
    let stats = &shared.stats;
    let (mut producer, consumer) = audio::ring();
    let output = match audio::open(sink, consumer, shared.audio.clone()) {
        Ok(o) => o,
        Err(msg) => {
            shared.lock_status().warning = Some(format!("Audio not available: {msg}"));
            AudioOutput::None
        }
    };
    let (mut source, description) = match Source::open(p.kind, &p.source) {
        Ok(s) => s,
        Err(e) => {
            let f = match e {
                OpenError::NotFound => Failure::NotFound,
                OpenError::Busy(m) => Failure::Busy(m),
                OpenError::Other(m) => Failure::Other(m),
            };
            crate::applog!("ricezione: avvio non riuscito: {}", f.message().replace('\n', " "));
            let mut st = shared.lock_status();
            st.state = RunState::Failed;
            st.failure = Some(f);
            drop(st);
            notify();
            return;
        }
    };
    crate::applog!(
        "ricezione avviata: {description}, {} MS/s, centro {:.6} MHz, VFO {:.6} MHz, {:?} {:.0} Hz, LNA {} VGA {} AMP {}",
        rate as f64 / 1e6,
        center as f64 / 1e6,
        (center as f64 + p.offset) / 1e6,
        p.mode,
        p.bandwidth,
        p.source.lna_db,
        p.source.vga_db,
        if p.source.amp { "acceso" } else { "spento" }
    );
    {
        let mut st = shared.lock_status();
        st.state = RunState::Running;
        st.description = description;
    }
    notify();

    let mut window_start = Instant::now();
    let mut window_busy = Duration::ZERO;
    let mut window_samples: u64 = 0;
    let mut rate_ref: Option<(u64, Instant)> = None;
    let mut last_audio_update = Instant::now();
    let has_audio = !matches!(output, AudioOutput::None);

    let warn = |shared: &Shared, r: Result<(), String>| {
        if let Err(m) = r {
            shared.lock_status().warning = Some(m);
        }
    };

    // Auto / scan state. While either runs, each block is copied to `work`
    // (preallocated) so they can drive the source while looking at it.
    let mut auto: Option<AutoRun> = None;
    let mut scan: Option<ScanRun> = None;
    let mut watch = super::watch::WatchRun::new();
    let mut work: Vec<i8> = Vec::with_capacity(262_144);
    let mut adc = AdcMeter::with_stride(8);
    let (mut lna, mut vga, mut amp) = (p.source.lna_db, p.source.vga_db, p.source.amp);
    let mut filter = p.source.bb_filter_hz;
    // Once-per-session survey of the strongest band (amplifier safety check).
    let mut survey: Option<Vec<crate::ampdecide::LevelSample>> = None;
    let mut snr_smooth = crate::snr::Smoother::default();
    let mut snr_scratch: Vec<f32> = Vec::with_capacity(MAX_SIZE);
    let mut last_frame_at = Instant::now();
    let mut recover_times: Vec<Instant> = Vec::with_capacity(8);
    // Samples of the block before (sample clock of a file, below).
    let mut last_n: u64 = 0;
    // GSM: blocks lost by the source and the recording's clock of the block
    // before (a wrap of the recording is a hole in the stream, too).
    let mut gsm_src_dropped: u64 = 0;
    let mut gsm_prev_unix: Option<f64> = None;
    let mut quiet_blocks: u32 = 0;
    // The quiet stretch comes only from the gain search's visits (same
    // tuning, gains changing): in FM the audio stays on (see below).
    let mut quiet_by_visit = false;
    let mut act_logged = false;
    let mut width_kind: Option<etere_dsp::WidthKind> = None;
    let mut rds_gen: u64 = u64::MAX;
    let mut fade: f32 = 1.0;
    // Channel activity: fed per block (level) and per display frame
    // (spectral S/R); reset when the listening setting changes.
    let mut activity = crate::activity::Tracker::new();
    let mut act_setting: Option<Setting> = None;
    // Channel noise shift of the gains Auto's search just applied, dB.
    let mut gain_shift: Option<f32> = None;
    // `--gain-grid --after-auto`: the reference of the next grid run.
    let mut grid_ref: Option<(etere_dsp::Gains, bool)> = None;
    // Diagnostics: `ETERE_RECORD_WAV=<file>` keeps up to 5 minutes of the
    // played audio and writes it when reception stops (reserved up front).
    let mut record: Option<Vec<f32>> = std::env::var_os("ETERE_RECORD_WAV").map(|_| Vec::with_capacity(crate::audio::AUDIO_RATE as usize * 300));
    // Digital decoding of the channel (off until the window or a test mode says).
    let mut digital = super::digital::DigitalLink::new(shared.digital.clone());
    digital.set_setting(p.digital);
    // ADS-B on 1090 MHz (idle elsewhere).
    let mut adsb = super::adsb::AdsbLink::new(shared.adsb.clone());
    adsb.set_digital_auto(p.digital == super::digital::DigitalSetting::Auto);
    // GSM cell information on a GSM carrier (idle elsewhere).
    let mut gsm = super::gsm::GsmLink::new(shared.gsm.clone());
    gsm.set_digital_auto(p.digital == super::digital::DigitalSetting::Auto);
    let mut meteor = super::meteor::MeteorLink::new(shared.meteor.clone());
    // File playback position of the previous block: going back is the
    // recording starting again (also for files without a start time).
    let mut meteor_prev_pos: Option<f64> = None;
    meteor.set_setting(p.digital);
    // DAB+ on a band III block (idle elsewhere).
    let mut dab = super::dab::DabLink::new(shared.dab.clone());
    dab.set_digital_auto(p.digital == super::digital::DigitalSetting::Auto);
    let mut voice_was = false;
    // Diagnostics (`source::deterministic`): the resampler stays at 48 kHz.
    let fixed_rate = crate::source::deterministic();

    'main: loop {
        loop {
            match cmds.try_recv() {
                Ok(Command::Stop) | Err(TryRecvError::Disconnected) => break 'main,
                Err(TryRecvError::Empty) => break,
                Ok(c) => {
                // The amplifier comparison (test mode) is an Auto run.
                let (c, compare) = match c {
                    Command::AmpCompare(r) => (Command::AutoStart(r), super::CompareKind::Candidates),
                    Command::GainGrid(r) => (Command::AutoStart(r), super::CompareKind::Grid),
                    Command::GainGridFrom(r, g, a) => {
                        grid_ref = Some((g, a));
                        (Command::AutoStart(r), super::CompareKind::Grid)
                    }
                    other => (other, super::CompareKind::None),
                };
                watch.before_command(&c, center, rx.offset(), rx.mode(), rate, &shared);
                match c {
                    // While scanning, tuning commands only update what is
                    // restored when the scan stops.
                    Command::Center(hz) => {
                        center = hz;
                        if let Some(a) = auto.as_mut() {
                            if a.follows_retune() {
                                a.set_centre(hz);
                            } else {
                                a.cancel(&mut source, &shared, "tuning changed");
                            }
                        }
                        if scan.is_none() {
                            warn(&shared, source.set_frequency(hz));
                        }
                        // The width measurement is relative to the tuned
                        // frequency: it starts again after a retune.
                        if width_kind.is_some() {
                            rx.set_width_tracking(width_kind);
                        }
                        // Another station: RDS starts afresh, the
                        // satellite follower at 0.
                        rx.reset_rds();
                        rx.reset_follow();
                    }
                    Command::Offset(off) => {
                        if (off - rx.offset()).abs() > 0.5 {
                            if let Some(a) = auto.as_mut() {
                                if !a.follows_retune() {
                                    a.cancel(&mut source, &shared, "tuning changed");
                                }
                            }
                            rx.set_offset(off);
                            if width_kind.is_some() {
                                rx.set_width_tracking(width_kind);
                            }
                        } else {
                            rx.set_offset(off);
                        }
                    }
                    Command::WidthTracking(k) => {
                        width_kind = k;
                        rx.set_width_tracking(k);
                        if k.is_none() {
                            *shared.width.lock().unwrap_or_else(|p| p.into_inner()) = None;
                        }
                    }
                    Command::AutoStart(req) => {
                        if let Some(a) = auto.as_mut() {
                            a.cancel(&mut source, &shared, "restarted");
                        }
                        if scan.is_some() {
                            let mut r = shared.lock_auto();
                            *r = super::AutoReport { id: req.id, phase: super::AutoPhase::Failed, ..Default::default() };
                            r.message = Some("not available during the scan".into());
                        } else {
                            let total = stats.samples.load(Ordering::Relaxed);
                            let g = etere_dsp::Gains { lna, vga };
                            if let Some(a) = auto.as_mut() {
                                if a.survey.is_some() {
                                    survey = a.survey.take();
                                }
                            }
                            auto = Some(AutoRun::start(
                                req,
                                rate,
                                rx.offset(),
                                rx.bandwidth(),
                                center,
                                total,
                                g,
                                amp,
                                survey.take(),
                                compare,
                                &mut source,
                                &shared,
                            ));
                            if let Some(a) = auto.as_mut() {
                                a.grid_ref = grid_ref.take();
                            }
                        }
                        notify();
                    }
                    Command::AutoCancel => {
                        if let Some(mut a) = auto.take() {
                            a.cancel(&mut source, &shared, "stopped by the user");
                            if a.survey.is_some() {
                                survey = a.survey.take();
                            }
                        }
                        notify();
                    }
                    Command::ScanStart(req) => {
                        if let Some(mut a) = auto.take() {
                            a.cancel(&mut source, &shared, "scan started");
                            if a.survey.is_some() {
                                survey = a.survey.take();
                            }
                        }
                        if let Some(mut s) = scan.take() {
                            s.stop(&shared, None);
                            if s.survey.is_some() {
                                survey = s.survey.take();
                            }
                        }
                        let total = stats.samples.load(Ordering::Relaxed);
                        match ScanRun::start(req, &mut source, total, &shared, etere_dsp::Gains { lna, vga }, amp, survey.take()) {
                            Ok(s) => scan = Some(s),
                            Err(e) => {
                                {
                                    let mut s = shared.lock_scan();
                                    s.id = req.id;
                                    s.running = false;
                                    s.error = Some(e);
                                    s.seq = s.seq.wrapping_add(1);
                                }
                                if let Err(m) = restore_after_scan(&mut source, rate, center, filter, lna, vga, amp) {
                                    fail(&shared, Failure::Lost(m));
                                    break 'main;
                                }
                            }
                        }
                        notify();
                    }
                    Command::ScanStop => {
                        if let Some(mut s) = scan.take() {
                            s.stop(&shared, None);
                            if s.survey.is_some() {
                                survey = s.survey.take();
                            }
                            if let Err(m) = restore_after_scan(&mut source, rate, center, filter, lna, vga, amp) {
                                fail(&shared, Failure::Lost(m));
                                break 'main;
                            }
                            clock = FrameClock::new(rate, fps);
                            hist.clear();
                            rate_ref = None;
                        }
                        notify();
                    }
                    Command::Rate(r) if scan.is_some() => {
                        rate = r;
                        rx.set_input_rate(r);
                    }
                    Command::BasebandFilter(hz) if scan.is_some() => filter = hz,
                    Command::Rate(r) => {
                        if let Some(a) = auto.as_mut() {
                            a.cancel(&mut source, &shared, "sample rate changed");
                        }
                        if r != rate {
                            let off = rx.offset();
                            if let Err(m) = source.set_sample_rate(r) {
                                fail(&shared, Failure::Lost(m));
                                break 'main;
                            }
                            rate = r;
                            rx.set_input_rate(r);
                            rx.set_offset(off);
                            clock = FrameClock::new(rate, fps);
                            hist.clear();
                            rate_ref = None;
                            window_start = Instant::now();
                            window_busy = Duration::ZERO;
                            window_samples = 0;
                        }
                    }
                    Command::Mode(m, bw) => {
                        if m != rx.mode() {
                            if let Some(a) = auto.as_mut() {
                                if !a.follows_retune() {
                                    a.cancel(&mut source, &shared, "mode changed");
                                }
                            }
                        }
                        rx.set_mode(m);
                        rx.set_bandwidth(bw);
                        if let Some(a) = auto.as_mut() {
                            a.set_channel_bw(bw);
                        }
                    }
                    // Click-free in the DSP (constant filter delay).
                    Command::Bandwidth(bw) => {
                        rx.set_bandwidth(bw);
                        if let Some(a) = auto.as_mut() {
                            a.set_channel_bw(bw);
                        }
                    }
                    Command::AutoSearch => {
                        if let Some(a) = auto.as_mut() {
                            let total = stats.samples.load(Ordering::Relaxed);
                            a.begin_search(total, rate, &mut source, &shared);
                        }
                    }
                    Command::Squelch(s) => rx.set_squelch(s),
                    Command::SquelchAuto(on) => rx.set_squelch_auto(on),
                    Command::Denoise(m) => denoise_want = m,
                    Command::FmAudio(de, dc) => rx.set_fm_options(de, dc),
                    Command::Digital(s) => {
                        digital.set_setting(s);
                        adsb.set_digital_auto(s == super::digital::DigitalSetting::Auto);
                        gsm.set_digital_auto(s == super::digital::DigitalSetting::Auto);
                        meteor.set_setting(s);
                        dab.set_digital_auto(s == super::digital::DigitalSetting::Auto);
                    }
                    Command::DmrHint => digital.set_dmr_hint(center as f64 + rx.offset()),
                    #[cfg(feature = "tetra-voice")]
                    Command::TetraHint => digital.set_tetra_hint(center as f64 + rx.offset()),
                    Command::SquelchHysteresis(h) => rx.set_squelch_hysteresis(h),
                    Command::BasebandFilter(hz) => {
                        filter = hz;
                        warn(&shared, source.set_baseband_filter(hz));
                    }
                    // While the scan or Auto's gain / amplifier phases own
                    // the hardware, these only update what comes back
                    // afterwards. (The window sends Auto's gains back as soon
                    // as the gain search ends: applied at once they undid the
                    // survey's low gains and made the FM band read ~30 dB
                    // too strong, so the amplifier option always refused.)
                    Command::Lna(db) => {
                        lna = db;
                        if scan.is_none() && !auto.as_ref().is_some_and(|a| a.muting()) {
                            warn(&shared, source.set_lna(db));
                        }
                    }
                    Command::Vga(db) => {
                        vga = db;
                        if scan.is_none() && !auto.as_ref().is_some_and(|a| a.muting()) {
                            warn(&shared, source.set_vga(db));
                        }
                    }
                    Command::Amp(on) => {
                        amp = on;
                        // The user's click supersedes a verdict Auto already
                        // gave: it must not come back when Auto finishes.
                        if auto.as_ref().is_some_and(|a| !a.muting()) {
                            shared.lock_auto().amp_on = None;
                        }
                        if scan.is_none() && !auto.as_ref().is_some_and(|a| a.muting()) {
                            warn(&shared, source.set_amp(on));
                        }
                    }
                    Command::FftSize(n) => {
                        spectrum.set_size(n);
                        hist.clear();
                    }
                    Command::Fps(f) => {
                        fps = f;
                        clock = FrameClock::new(rate, fps);
                    }
                    Command::ForceStall(s) => source.force_stall(Duration::from_secs_f64(s.max(0.0))),
                    Command::Watch(w) => watch.command(w, center, rate, auto.is_some() || scan.is_some(), &shared),
                    Command::Stop => unreachable!(),
                    Command::AmpCompare(_) | Command::GainGrid(_) | Command::GainGridFrom(..) => unreachable!(),
                }
                }
            }
        }

        // Sample clock of the coming block from a file: the recording's time
        // of the block before plus its length (the block itself borrows the
        // source; after a wrap the FT8 receiver restarts one block late).
        let file_unix = source.file_position_unix().map(|u| u + last_n as f64 / rate as f64);
        // Blocks the source lost so far (GSM, below; read here: the block
        // borrows the source).
        let src_dropped = source.dropped();
        // Playback position of the block before (Meteor-M: going back is the
        // recording starting again; read here for the same reason).
        let file_pos = source.file_position_s();
        let block = match source.recv(RECV_TIMEOUT) {
            Ok(b) => b,
            Err(SourceError::Timeout) => continue,
            Err(SourceError::Stalled) => {
                // The board stopped sending samples: reset it, restore the
                // settings and carry on with whatever was running. A couple
                // of attempts, then give up with a clear message.
                // Repeated stalls in a short time are not worth chasing.
                let now = Instant::now();
                recover_times.retain(|t| now.duration_since(*t) < Duration::from_secs(60));
                recover_times.push(now);
                let mut done = false;
                for attempt in 1..=RECOVERY_ATTEMPTS {
                    if recover_times.len() > RECOVERY_ATTEMPTS as usize {
                        break;
                    }
                    match source.recover() {
                        Ok(()) => {
                            done = true;
                            break;
                        }
                        Err(m) => {
                            shared.lock_status().warning = Some(format!("HackRF stalled, restart attempt {attempt} failed: {m}"));
                            notify();
                            std::thread::sleep(Duration::from_millis(800));
                        }
                    }
                }
                if !done {
                    fail(
                        &shared,
                        Failure::Lost(format!(
                            "the HackRF stopped sending samples and did not resume after {RECOVERY_ATTEMPTS} restarts: \
                             unplug it and plug it back in, then press «Retry»"
                        )),
                    );
                    break 'main;
                }
                let k = stats.recoveries.fetch_add(1, Ordering::Relaxed) + 1;
                crate::applog!("ricezione: la sorgente si era bloccata, riavviata (volta n. {k})");
                shared.lock_status().warning = Some(if k == 1 {
                    "The HackRF had stalled: restarted by itself, reception goes on".to_string()
                } else {
                    format!("The HackRF had stalled: restarted by itself ({k} times), reception goes on")
                });
                if let Some(s) = scan.as_mut() {
                    s.after_recovery(stats.samples.load(Ordering::Relaxed), &mut source, &shared);
                }
                hist.clear();
                notify();
                continue;
            }
            Err(SourceError::Lost(m)) => {
                fail(&shared, Failure::Lost(m));
                break 'main;
            }
        };
        let t0 = Instant::now();
        let iq: &[i8] = &block;
        let n = (iq.len() / 2) as u64;
        last_n = n;
        let first_sample = stats.samples.load(Ordering::Relaxed);
        // Channel samples before this block (squelch transitions, below).
        let ch0 = rx.channel_samples();
        // Squelch transitions of this block (channel sample, open): the DMR
        // hint and the test runs' log.
        let mut sq_ev = [(0u64, false); 32];
        let mut sq_n = 0usize;
        adc.process(iq);
        // ADS-B: while active the audio is silence and the other digital
        // decoders are not fed.
        let adsb_on = adsb.feed(iq, rate, center, rx.offset(), scan.is_some());
        // GSM: the same (never together with ADS-B: other bands). Blocks
        // lost by the source or a wrap of the recording: a hole in the
        // stream for the GSM decoder.
        let wrapped = matches!((file_unix, gsm_prev_unix), (Some(a), Some(b)) if a < b);
        if wrapped {
            rx.forget_station_clock();
        }
        if src_dropped != gsm_src_dropped || wrapped {
            gsm.mark_gap();
            dab.mark_gap();
        }
        // Meteor-M: a hole is a resync, the recording starting again ends
        // the pass. It changes nothing else (audio and decoders go on).
        let restarted = wrapped || matches!((file_pos, meteor_prev_pos), (Some(a), Some(b)) if a + 0.5 < b);
        meteor_prev_pos = file_pos;
        if restarted {
            meteor.mark_restart();
        } else if src_dropped != gsm_src_dropped {
            meteor.mark_gap();
        }
        meteor.feed(iq, rate, center, rx.offset(), scan.is_some());
        (gsm_src_dropped, gsm_prev_unix) = (src_dropped, file_unix);
        let gsm_on = gsm.feed(iq, rate, center, rx.offset(), scan.is_some());
        // DAB+: the same (other bands again).
        let dab_on = dab.feed(iq, rate, center, rx.offset(), scan.is_some());
        if auto.is_some() || scan.is_some() {
            work.clear();
            work.extend_from_slice(iq);
        }
        if scan.is_some() {
            // No digital decoding while scanning.
            digital.feed(&[], first_sample, rate, center, 0.0, 0.0, false);
            rx.set_follow(None);
            stats.follow_on.store(false, Ordering::Relaxed);
        }
        if scan.is_none() {
        // Auto is changing gains, the amplifier or the tuning (the FM band
        // survey): silence and a frozen display instead of level jumps, also
        // for the blocks still in flight afterwards. The audio fades in and
        // out over ~5 ms so nothing clicks.
        let muting = auto.as_ref().is_some_and(|a| a.muting());
        if muting {
            quiet_by_visit = auto.as_ref().is_some_and(|a| a.visiting());
        }
        // FM (WFM/NFM): the discriminator's audio does not depend on the RF
        // gain, so a visit of the gain search is not muted; the squelch
        // does not close through it (the level jumps with the gain). AM and
        // SSB keep the mute: the AM normalisation alone settles within 2 dB
        // 30 ms after a step (`tests/am_gain_step.rs`), but in the whole
        // chain on the simulator the AM audio during the visits sat ~3 dB
        // louder with 3x larger sample steps at the switches.
        let gain_free = matches!(rx.mode(), etere_dsp::Mode::Nfm | etere_dsp::Mode::Wfm);
        let visit_audible = gain_free && quiet_by_visit && (muting || quiet_blocks > 0);
        rx.hold_squelch(visit_audible);
        // The width figure is fed only while the tracker certifies the
        // station on (key-up and the tail of each over, pauses and the
        // search's visits excluded); held, not reset, in between.
        rx.set_width_gate(!muting && quiet_blocks == 0 && activity.station_on());
        // Satellite follower: NFM, dial in a satellite segment, not Watch.
        let follow = if rx.mode() == etere_dsp::Mode::Nfm && !watch.is_on() { etere_dsp::follow::segment_range(center as f64 + rx.offset()) } else { None };
        rx.set_follow(follow);
        // Channel: DDC -> demodulator -> 48 kHz.
        audio_buf.clear();
        let sq_open0 = rx.squelch_open();
        rx.process(iq, &mut audio_buf);
        rx.take_squelch_events(|i, open| {
            if sq_n < sq_ev.len() {
                sq_ev[sq_n] = (i, open);
                sq_n += 1;
            }
        });
        // Speech noise reduction, held off in WFM (music).
        let want = if rx.mode() == etere_dsp::Mode::Wfm { None } else { denoise_want };
        if denoise.method() != want {
            denoise.set_method(want);
        }
        denoise.process(&mut audio_buf);
        // Digital channel (DMR, TETRA): not in WFM. The audio is left as it
        // is unless a digital carrier is recognised.
        // The tone detectors run while the squelch is open (or off).
        let sq_any = !rx.squelch_on() || sq_open0 || rx.squelch_open() || sq_ev[..sq_n].iter().any(|e| e.1);
        digital.set_listen(rx.mode() == etere_dsp::Mode::Nfm, sq_any);
        // FT8 slots follow the clock of the samples: the recording's own
        // time from a file, the PC clock live.
        let unix = file_unix.unwrap_or_else(|| super::items::unix_now() - n as f64 / rate as f64);
        digital.set_band(rx.mode(), rx.bandwidth() as f64, unix);
        digital.feed(iq, first_sample, rate, center, rx.offset(), rx.follow_shift(), rx.mode() != etere_dsp::Mode::Wfm && !(adsb_on || gsm_on || dab_on));
        let following = rx.following();
        stats.follow_on.store(following.is_some(), Ordering::Relaxed);
        stats.follow_hz.set(following.unwrap_or(0.0) as f32);
        {
            // The squelch transitions as input samples, for the DMR hint.
            let ch_n = rx.channel_samples().saturating_sub(ch0).max(1);
            let mut ev = [(0u64, false); 32];
            for (d, &(i, open)) in ev.iter_mut().zip(&sq_ev[..sq_n]) {
                *d = (first_sample + (i.saturating_sub(ch0) as f64 * n as f64 / ch_n as f64) as u64, open);
            }
            let sq = super::digital::SquelchBlock { on: rx.squelch_on(), open_at_start: sq_open0, events: &ev[..sq_n], level_db: rx.signal_level_dbfs() };
            digital.apply_hint(&mut audio_buf, first_sample, n, sq);
        }
        let mut voice = digital.apply_audio(&mut audio_buf, first_sample);
        if adsb_on || gsm_on || dab_on {
            audio_buf.fill(0.0);
        }
        // DAB+: the chosen station's audio, played like decoded voice.
        if dab_on {
            voice = dab.apply_audio(&mut audio_buf);
        } else {
            dab.drain();
        }
        if muting {
            quiet_blocks = super::probe::IN_FLIGHT_BLOCKS as u32 + 1;
        } else {
            quiet_blocks = quiet_blocks.saturating_sub(1);
        }
        let quiet = quiet_blocks > 0;
        stats.auto_quiet.store(quiet, Ordering::Relaxed);
        stats.squelch_open.store(rx.squelch_open(), Ordering::Relaxed);
        stats.squelch_auto_dbfs.set(rx.auto_threshold().filter(|_| rx.squelch_on()).unwrap_or(f32::NAN));
        activity.set_paused(quiet);
        if !quiet {
            let (g, a) = auto.as_ref().map_or((etere_dsp::Gains { lna, vga }, amp), |r| r.hw());
            let set = Setting { centre: center, offset: rx.offset(), mode: rx.mode(), bw: rx.bandwidth(), gains: g, amp: a };
            if let Some(old) = act_setting {
                if old != set {
                    let shift = setting_shift(&old, &set, gain_shift.take());
                    activity.reset(shift);
                    *shared.activity.lock().unwrap_or_else(|p| p.into_inner()) = activity.snapshot();
                }
            }
            act_setting = Some(set);
            if activity.block(rx.signal_level_dbfs(), n as f64 / rate as f64) {
                *shared.activity.lock().unwrap_or_else(|p| p.into_inner()) = activity.snapshot();
            }
            // While Auto runs: every change of the tracker's state (what the
            // search waits on), with the figures that decided it.
            let a = activity.snapshot();
            if a.active != act_logged && auto.is_some() {
                crate::applog!(
                    "[attività] {}: livello {:.1} dBFS, fondo {:.1}, rumore accanto {:.1}, S/R {:.1} dB",
                    if a.active { "stazione attiva" } else { "canale libero" },
                    a.level_dbfs,
                    a.floor_dbfs,
                    a.noise_ref_dbfs,
                    a.snr_now_db
                );
            }
            act_logged = a.active;
        }
        let target = if quiet && !visit_audible { 0.0f32 } else { 1.0 };
        if fade != target || target == 0.0 {
            for s in audio_buf.iter_mut() {
                fade = if target > fade { (fade + FADE_STEP).min(1.0) } else { (fade - FADE_STEP).max(0.0) };
                *s *= fade;
            }
        }
        // The recorder keeps the decoded voice too.
        crate::recorder::tap(&mut audio_buf, (rx.squelch_open() || voice) && fade > 0.0);
        let out0 = stats.audio_out.fetch_add(audio_buf.len() as u64, Ordering::Relaxed);
        if voice != voice_was {
            // Test runs: where the decoded voice starts and stops.
            voice_was = voice;
            if let Some(v) = shared.voice_log.lock().unwrap_or_else(|p| p.into_inner()).as_mut() {
                v.push((out0, voice));
            }
        }
        if let Some(r) = record.as_mut() {
            let room = r.capacity() - r.len();
            r.extend_from_slice(&audio_buf[..audio_buf.len().min(room)]);
        }
        if has_audio {
            let fill = audio::RING_CAP - producer.slots();
            if drift.avg_fill() > (4 * TARGET_FILL) as f64 && fill > 2 * TARGET_FILL {
                // The sink stalled: drop this block's audio to pull latency back.
                stats.audio_dropped.fetch_add(audio_buf.len() as u64, Ordering::Relaxed);
            } else {
                let (_, rest) = producer.push_partial_slice(&audio_buf);
                if !rest.is_empty() {
                    stats.audio_dropped.fetch_add(rest.len() as u64, Ordering::Relaxed);
                }
            }
            let now = Instant::now();
            let dt = (now - last_audio_update).as_secs_f64();
            last_audio_update = now;
            let fill = audio::RING_CAP - producer.slots();
            let trim = drift.update(fill, dt);
            if !fixed_rate {
                rx.set_resample_trim(trim);
            }
        }

        // Spectrum, at the display rate only.
        let n_fft = spectrum.size();
        if iq.len() < 2 * n_fft {
            let keep = 2 * n_fft - iq.len();
            if hist.len() > keep {
                let cut = hist.len() - keep;
                hist.copy_within(cut.., 0);
                hist.truncate(keep);
            }
            hist.extend_from_slice(iq);
        } else {
            hist.clear();
        }
        if quiet {
            hist.clear();
        } else if clock.tick(n) {
            let src: &[i8] = if hist.is_empty() { iq } else { &hist };
            spectrum.compute(src, &mut frame);
            // Sorveglianza: a jump moves the VFO like the Offset / Mode commands.
            if let Some(j) = watch.frame(&frame, center, rate, (first_sample + n) as f64 / rate as f64, stats.audio_out.load(Ordering::Relaxed), &shared) {
                rx.set_offset(j.offset);
                rx.set_mode(j.mode);
                rx.set_bandwidth(j.bandwidth);
                if width_kind.is_some() {
                    rx.set_width_tracking(width_kind);
                }
            }
            // Channel signal-to-noise for the readout (smoothed ~1 s).
            // The channel listened to: with the satellite follower's shift.
            let (off, bw) = (rx.offset() + rx.follow_shift(), rx.bandwidth() as f64);
            let (lo, hi) = match rx.mode() {
                etere_dsp::Mode::Usb => (off, off + bw),
                etere_dsp::Mode::Lsb => (off - bw, off),
                _ => (off - bw / 2.0, off + bw / 2.0),
            };
            let dt = last_frame_at.elapsed().as_secs_f32();
            last_frame_at = Instant::now();
            // The automatic level squelch follows the noise beside the channel.
            rx.spectrum_frame(&frame, dt as f64);
            match crate::snr::channel_measure(&frame, rate as f64, lo, hi, &mut snr_scratch) {
                Some(c) => {
                    stats.snr_db.set(snr_smooth.update(c.snr_db.max(crate::snr::MIN_SNR_DB), dt, 1.0));
                    activity.frame(c.channel_dbfs, c.noise_dbfs, dt as f64);
                    let nbw = if matches!(rx.mode(), etere_dsp::Mode::Usb | etere_dsp::Mode::Lsb) { bw - 100.0 } else { bw };
                    activity.noise_reference(
                        crate::activity::noise_in_channel_dbfs(c.noise_dbfs, rate as f64 / frame.len().max(1) as f64, nbw),
                        dt as f64,
                    );
                }
                None => stats.snr_db.set(f32::NAN),
            }
            {
                let mut slot = shared.lock_spectrum();
                std::mem::swap(&mut slot.bins, &mut frame);
                slot.seq += 1;
                slot.center_hz = center;
                slot.rate = rate;
            }
            notify();
        }
        }
        drop(block);
        // Test runs: the squelch transitions, placed in the recording.
        {
            let t0 = source.file_position_s().unwrap_or(first_sample as f64 / rate as f64);
            let ch_rate = rx.channel_rate();
            if sq_n > 0 {
                let mut l = shared.squelch_log.lock().unwrap_or_else(|p| p.into_inner());
                if let Some(v) = l.as_mut() {
                    for &(i, open) in &sq_ev[..sq_n] {
                        v.push((t0 + i.saturating_sub(ch0) as f64 / ch_rate, open));
                    }
                }
            }
        }
        if let Some(fp) = source.file_position_s() {
            // Sorveglianza's events of this block: their place in the recording.
            watch.stamp_file_time(fp + n as f64 / rate as f64, &shared);
            stats.file_pos_s.set(fp as f32);
            if scan.is_none() {
                if let Some(t) = shared.truth.lock().unwrap_or_else(|p| p.into_inner()).as_mut() {
                    let muted = (auto.as_ref().is_some_and(|a| a.muting()) || quiet_blocks > 0) && !(quiet_by_visit && matches!(rx.mode(), etere_dsp::Mode::Nfm | etere_dsp::Mode::Wfm));
                    t.account(fp, n as f64 / rate as f64, rx.squelch_open(), muted);
                }
            }
        }

        if let Some(s) = scan.as_mut() {
            if s.block(&work, first_sample, &mut source, &shared) {
                notify();
            }
            if s.finished() {
                if s.survey.is_some() {
                    survey = s.survey.take();
                }
                scan = None;
                snr_smooth.reset();
                activity.reset(None);
                if let Err(m) = restore_after_scan(&mut source, rate, center, filter, lna, vga, amp) {
                    fail(&shared, Failure::Lost(m));
                    break 'main;
                }
                clock = FrameClock::new(rate, fps);
                hist.clear();
                notify();
            }
        } else if let Some(a) = auto.as_mut() {
            let seq = shared.lock_auto().seq;
            a.block(&work, first_sample, rate, rx.offset(), &mut source, &shared);
            if shared.lock_auto().seq != seq {
                notify();
            }
            if a.finished() {
                if a.survey.is_some() {
                    survey = a.survey.take();
                }
                gain_shift = shared.lock_auto().noise_shift_db;
                // Auto may have concluded with the amplifier on (option).
                if let Some(on) = shared.lock_auto().amp_on {
                    amp = on;
                }
                let o = shared.lock_auto().outcome;
                if let Some(o) = o {
                    lna = o.gains.lna;
                    vga = o.gains.vga;
                }
                auto = None;
            }
        }

        let dropped = source.dropped();
        stats.dropped_blocks.store(dropped, Ordering::Relaxed);
        let total = stats.samples.fetch_add(n, Ordering::Relaxed) + n;
        *stats.last_block.lock().unwrap_or_else(|p| p.into_inner()) = (total, Some(t0));
        let busy = t0.elapsed();
        stats.busy_ns.fetch_add(busy.as_nanos() as u64, Ordering::Relaxed);
        window_busy += busy;
        window_samples += n;

        let wall = window_start.elapsed();
        if wall >= STATS_PERIOD {
            let secs = wall.as_secs_f64();
            if width_kind.is_some() {
                *shared.width.lock().unwrap_or_else(|p| p.into_inner()) = rx.width_estimate();
            }
            // RDS: the texts are copied only when they changed.
            rx.set_rds_frequency(center as f64 + rx.offset());
            {
                let mut slot = shared.rds.lock().unwrap_or_else(|p| p.into_inner());
                match rx.rds() {
                    None => *slot = None,
                    Some(d) => match slot.as_mut() {
                        Some(s) if rds_gen == d.generation() => {
                            s.good_blocks = d.good_blocks();
                            s.total_blocks = d.total_blocks();
                            s.clock = d.clock();
                        }
                        _ => {
                            *slot = Some(d.state());
                            rds_gen = d.generation();
                        }
                    },
                }
                if let Some(s) = slot.as_mut() {
                    let now = file_unix.map_or_else(super::items::unix_now, |u| u + n as f64 / rate as f64);
                    s.clock_ahead_min = s.clock.map(|c| super::clock_ahead(&c, now));
                }
            }
            stats.dsp_load_pct.set((window_busy.as_secs_f64() / secs * 100.0) as f32);
            // Rate from block arrival times over ~1-2 s (a 250 ms window is
            // too coarse with 6-16 ms blocks).
            match rate_ref {
                Some((n0, ta)) if t0 > ta && (t0 - ta) >= Duration::from_secs(1) => {
                    stats.rate_measured.set(((total - n0) as f64 / (t0 - ta).as_secs_f64()) as f32);
                    if t0 - ta >= Duration::from_secs(2) {
                        rate_ref = Some((total, t0));
                    }
                }
                Some(_) => {}
                None => {
                    rate_ref = Some((total, t0));
                    stats.rate_measured.set((window_samples as f64 / secs) as f32);
                }
            }
            stats.level_dbfs.set(rx.signal_level_dbfs());
            stats.squelch_open.store(rx.squelch_open(), Ordering::Relaxed);
            stats
                .audio_fill_ms
                .set((drift.avg_fill() * 1000.0 / AUDIO_RATE as f64) as f32);
            stats.trim.set(rx.resample_trim() as f32);
            if let Some(o) = source.device_overruns() {
                stats.device_overruns.store(o, Ordering::Relaxed);
            }
            let a = adc.reading();
            adc.reset();
            stats.adc_peak_dbfs.set(a.peak_dbfs);
            stats.adc_rms_dbfs.set(a.rms_dbfs);
            stats.adc_clip_fraction.set(a.clip_fraction);
            stats.adc_seq.fetch_add(1, Ordering::Relaxed);
            window_start = Instant::now();
            window_busy = Duration::ZERO;
            window_samples = 0;
        }
    }

    if let (Some(r), Ok(path)) = (record.as_ref(), std::env::var("ETERE_RECORD_WAV")) {
        let _ = std::fs::write(&path, crate::listen::wav_bytes(r, crate::audio::AUDIO_RATE));
    }
    // Audio first (stops the callback), then the source (stops USB).
    drop(output);
    drop(source);
    {
        let mut st = shared.lock_status();
        if st.state != RunState::Failed {
            st.state = RunState::Stopped;
            crate::applog!("ricezione fermata");
        }
    }
    notify();
}

/// The listening setting the activity tracker's history belongs to.
#[derive(Clone, Copy, PartialEq)]
struct Setting {
    centre: u64,
    offset: f64,
    mode: etere_dsp::Mode,
    bw: f32,
    gains: etere_dsp::Gains,
    amp: bool,
}

/// How much the channel noise moved from `a` to `b`, when it is known: a
/// width (or mode) change scales it by the width ratio, a retune within the
/// channel (a centring correction) leaves it, new gains move it by the shift
/// Auto measured (`gain_shift`). Otherwise `None` (history cleared).
fn setting_shift(a: &Setting, b: &Setting, gain_shift: Option<f32>) -> Option<f32> {
    let vfo = |s: &Setting| s.centre as f64 + s.offset;
    if (vfo(a) - vfo(b)).abs() > a.bw.min(b.bw) as f64 / 2.0 || a.mode.is_wide() != b.mode.is_wide() {
        return None;
    }
    let mut shift = 10.0 * (b.bw.max(1.0) / a.bw.max(1.0)).log10();
    if a.gains != b.gains || a.amp != b.amp {
        shift += gain_shift?;
    }
    Some(shift)
}

/// Back to normal reception after a scan: rate, filter, centre, and the
/// user's gains and amplifier state.
fn restore_after_scan(source: &mut Source, rate: u32, center: u64, filter: u32, lna: u8, vga: u8, amp: bool) -> Result<(), String> {
    source.set_lna(lna)?;
    source.set_vga(vga)?;
    source.set_amp(amp)?;
    source.set_small_blocks(false)?;
    if rate != super::SCAN_RATE {
        source.set_sample_rate(rate)?;
    }
    source.set_baseband_filter(filter)?;
    source.set_frequency(center)
}

fn stats_nan(shared: &Shared) {
    shared.stats.squelch_auto_dbfs.set(f32::NAN);
    shared.stats.follow_on.store(false, Ordering::Relaxed);
}

fn fail(shared: &Shared, f: Failure) {
    crate::applog!("ricezione interrotta: {}", f.message().replace('\n', " "));
    let mut st = shared.lock_status();
    st.state = RunState::Failed;
    st.failure = Some(f);
}

#[cfg(test)]
mod tests {
    use super::FrameClock;

    #[test]
    fn frame_clock_rate() {
        let mut c = FrameClock::new(10_000_000, 30);
        let mut frames = 0;
        for _ in 0..(10_000_000 / 131_072) {
            if c.tick(131_072) {
                frames += 1;
            }
        }
        assert!((29..=31).contains(&frames), "{frames}");
    }
}
