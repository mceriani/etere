//! The automatic-amplifier procedure shared by Auto and the scan (the option
//! "Auto/scansione provano l'AMP"; decisions in `crate::ampdecide`).
//!
//! 1. Survey of the FM broadcast band, unless a passed survey is cached for
//!    the session: at LNA 0 / VGA 10 (lower if it clips).
//! 2. Level of the tuning itself, at the working gains (lower if it clips).
//! 3. Safety check on all of them. Every level is read from two consecutive
//!    windows that must agree (`ampdecide::window_level`), after a real
//!    settling time following the last command; when in doubt: refuse.
//! 4. Trial. With a listened channel (Auto): first the gains Auto would end
//!    with when the amplifier is on, then off / on / off / on / off / on, each
//!    state at its own gains, measuring S/N in the channel with the noise
//!    taken right beside it (`ampdecide::decide_channel`): what the user
//!    will hear, also where the noise around the channel is the receiver's
//!    own and does not rise with the amplifier. Without a channel (the
//!    scan): the band-wide trial at equal gains (`ampdecide::decide_series`).
//!
//! The engine executes the returned `Next` steps; this module only decides.

use etere_dsp::{AutoGain, Gains, Measurement, Step};

use super::probe::ProbeResult;
use crate::ampdecide::{self, ChanMeas, LevelSample, Refusal, Safety, Site, TrialMeasure, TrialPair};

/// Gains of the FM band survey.
pub const SURVEY_GAINS: Gains = Gains { lna: ampdecide::LEVEL_GAINS.0, vga: ampdecide::LEVEL_GAINS.1 };
/// Windows tried before a level that will not settle is called unstable.
const MAX_TRIES: u32 = 4;

/// What the engine must do next.
#[derive(Clone, Debug, PartialEq)]
pub enum Next {
    /// Set `gains` and the amplifier, retune to `centre` if given (lowering
    /// gains before a retune, raising them after it), then measure: after
    /// the full settling (`fresh`, a command was sent) or in the very next
    /// window (`!fresh`, nothing changed).
    Measure { centre: Option<f64>, gains: Gains, amp: bool, fresh: bool },
    /// Finished: back to the working centre and gains, the amplifier as
    /// decided; `text` for the user (figures in brackets for the hover).
    Done { keep_on: bool, text: String, on_gains: Option<Gains> },
}

/// The listened channel, relative to the tuning's hardware centre.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Channel {
    pub offset_hz: f64,
    pub bw_hz: f64,
    pub rate: f64,
}

enum St {
    Survey { idx: usize, gains: Gains, first: Option<(f32, f32)>, tries: u32 },
    Here { gains: Gains, first: Option<(f32, f32)>, tries: u32 },
    Trial { carriers: Vec<usize>, pending_off: Option<(TrialMeasure, Vec<f32>)>, pairs: Vec<TrialPair> },
    /// Gains with the amplifier on (AutoGain from the working gains).
    GainOn { ag: AutoGain, current: Gains },
    /// Interleaved looks at the channel: off at `work`, on at `on_gains`.
    ChanPairs { on_gains: Gains, carriers: Vec<usize>, pending_off: Option<ChanMeas>, pairs: Vec<(ChanMeas, ChanMeas)> },
}

pub struct AmpProcedure {
    home: f64,
    work: Gains,
    centres: &'static [f64],
    survey: Vec<LevelSample>,
    cached: bool,
    st: St,
    notes: Vec<String>,
    /// A survey worth keeping for the session (complete, unclipped, passed).
    pub survey_to_cache: Option<Vec<LevelSample>>,
    tag: &'static str,
    channel: Option<Channel>,
    scratch: Vec<f32>,
    /// The channel looks of the last trial (test modes print them).
    pub last_pairs: Vec<(ChanMeas, ChanMeas)>,
    /// Only the safety check (survey, level here): `Done { keep_on: true }`
    /// means "passed, the amplifier may be switched on" (Auto's search
    /// measures the amplifier settings itself).
    pub check_only: bool,
}

fn tm(r: &ProbeResult) -> TrialMeasure {
    TrialMeasure { floor_dbfs: r.floor_dbfs, noise_lsb: r.noise_lsb, clip_fraction: r.reading.clip_fraction }
}

impl AmpProcedure {
    /// `home`: the tuning's hardware centre; `work`: its gains; `survey`:
    /// the session's passed survey, if any; `centres`: the FM survey centres.
    pub fn start(
        home: f64,
        work: Gains,
        survey: Option<Vec<LevelSample>>,
        centres: &'static [f64],
        channel: Option<Channel>,
        tag: &'static str,
    ) -> (AmpProcedure, Next) {
        let cached = survey.is_some();
        let mut p = AmpProcedure {
            home,
            work,
            centres,
            survey: survey.unwrap_or_default(),
            cached,
            st: St::Here { gains: work, first: None, tries: 0 },
            notes: Vec::new(),
            survey_to_cache: None,
            tag,
            channel,
            scratch: Vec::new(),
            last_pairs: Vec::new(),
            check_only: false,
        };
        let next = if cached || centres.is_empty() {
            Next::Measure { centre: None, gains: work, amp: false, fresh: true }
        } else {
            p.st = St::Survey { idx: 0, gains: SURVEY_GAINS, first: None, tries: 0 };
            Next::Measure { centre: Some(centres[0]), gains: SURVEY_GAINS, amp: false, fresh: true }
        };
        (p, next)
    }

    fn log(&self, what: &str, g: Gains, amp: bool, r: &ProbeResult, extra: &str) {
        crate::applog!(
            "[{} amp] {what}: LNA {} VGA {} amp {amp}: peak AC {:.1} dBFS, RMS AC {:.1} dBFS, clip {:.1e}, floor {:.1} dBFS, rumore {:.2} LSB{extra}",
            self.tag, g.lna, g.vga, r.reading.ac_peak_dbfs, r.reading.ac_rms_dbfs, r.reading.clip_fraction, r.floor_dbfs, r.noise_lsb
        );
    }

    fn chan_meas(&mut self, r: &ProbeResult, spectrum: &[f32], g: Gains, amp: bool, carriers: &[usize]) -> ChanMeas {
        let ch = self.channel.unwrap_or(Channel { offset_hz: 0.0, bw_hz: 12_500.0, rate: 1.0 });
        let (lo, hi) = (ch.offset_hz - ch.bw_hz / 2.0, ch.offset_hz + ch.bw_hz / 2.0);
        let c = crate::snr::channel_measure(spectrum, ch.rate, lo, hi, &mut self.scratch);
        ChanMeas {
            channel_dbfs: c.map_or(f32::NAN, |c| c.channel_dbfs),
            noise_dbfs: c.map_or(f32::NAN, |c| c.noise_dbfs),
            snr_db: c.map_or(f32::NAN, |c| c.snr_db),
            gain_db: (g.lna + g.vga) as f32,
            amp,
            clip_fraction: r.reading.clip_fraction,
            noise_lsb: r.noise_lsb,
            carriers_db: carriers.iter().map(|&i| ampdecide::carrier_level(spectrum, i)).collect(),
        }
    }

    fn refuse(&mut self, reason: Refusal, detail: String) -> Next {
        let text = self.with_notes(ampdecide::refusal_text(reason, &detail));
        crate::applog!("[{} amp] {text}", self.tag);
        Next::Done { keep_on: false, text, on_gains: None }
    }

    fn with_notes(&self, text: String) -> String {
        if self.notes.is_empty() {
            text
        } else {
            format!("{text} [{}]", self.notes.join("; "))
        }
    }

    /// Two-window level reading: `Ok(Some(level))` when stable, `Ok(None)`
    /// when one more window is needed, `Err(())` when it never settled.
    fn two_windows(first: &mut Option<(f32, f32)>, tries: &mut u32, r: &ProbeResult) -> Result<Option<f32>, ()> {
        let w = (r.reading.ac_peak_dbfs, r.reading.ac_rms_dbfs);
        match *first {
            None => {
                *first = Some(w);
                Ok(None)
            }
            Some(w1) => match ampdecide::window_level(w1, w) {
                Some(l) => Ok(Some(l)),
                None => {
                    *tries += 1;
                    if *tries >= MAX_TRIES {
                        Err(())
                    } else {
                        *first = Some(w);
                        Ok(None)
                    }
                }
            },
        }
    }

    /// Feeds the result of the measurement asked for (`spectrum`: the
    /// averaged spectrum of that window, dBFS per bin).
    pub fn feed(&mut self, r: &ProbeResult, spectrum: &[f32]) -> Next {
        let st = std::mem::replace(&mut self.st, St::Here { gains: self.work, first: None, tries: 0 });
        match st {
            St::Survey { idx, gains, mut first, mut tries } => {
                let c = self.centres[idx];
                self.log(&format!("FM band {:.1} MHz", c / 1e6), gains, false, r, "");
                if r.reading.clip_fraction != 0.0 {
                    if let Some((l, v)) = ampdecide::lower_gains_for_level(gains.lna, gains.vga) {
                        let g = Gains { lna: l, vga: v };
                        self.st = St::Survey { idx, gains: g, first: None, tries };
                        return Next::Measure { centre: None, gains: g, amp: false, fresh: true };
                    }
                    self.survey.push(LevelSample { level_dbfs: r.reading.ac_peak_dbfs, clip_fraction: r.reading.clip_fraction, lna: gains.lna, vga: gains.vga, site: Site::FmBand });
                } else {
                    match Self::two_windows(&mut first, &mut tries, r) {
                        Ok(None) => {
                            self.st = St::Survey { idx, gains, first, tries };
                            return Next::Measure { centre: None, gains, amp: false, fresh: false };
                        }
                        Ok(Some(level)) => {
                            let dbm = ampdecide::input_dbm(level, gains.lna, gains.vga, false);
                            self.notes.push(format!("FM band {:.1} MHz: {dbm:.0} dBm", c / 1e6));
                            self.survey.push(LevelSample { level_dbfs: level, clip_fraction: 0.0, lna: gains.lna, vga: gains.vga, site: Site::FmBand });
                        }
                        Err(()) => return self.refuse(Refusal::Unstable(Site::FmBand), format!("FM band {:.1} MHz: readings disagree", c / 1e6)),
                    }
                }
                if idx + 1 < self.centres.len() {
                    self.st = St::Survey { idx: idx + 1, gains: SURVEY_GAINS, first: None, tries: 0 };
                    return Next::Measure { centre: Some(self.centres[idx + 1]), gains: SURVEY_GAINS, amp: false, fresh: true };
                }
                // The survey alone already refuses: no need to go on.
                if let Safety::Fail { reason, detail } = ampdecide::safety_check(&self.survey) {
                    return self.refuse(reason, detail);
                }
                if ampdecide::survey_cacheable(&self.survey, self.centres.len()) {
                    self.survey_to_cache = Some(self.survey.clone());
                }
                self.st = St::Here { gains: self.work, first: None, tries: 0 };
                Next::Measure { centre: Some(self.home), gains: self.work, amp: false, fresh: true }
            }
            St::Here { gains, mut first, mut tries } => {
                self.log("here", gains, false, r, "");
                let here = if r.reading.clip_fraction != 0.0 {
                    if let Some((l, v)) = ampdecide::lower_gains_for_level(gains.lna, gains.vga) {
                        let g = Gains { lna: l, vga: v };
                        self.notes.push(format!("at LNA {} / VGA {} the converter saturated", gains.lna, gains.vga));
                        self.st = St::Here { gains: g, first: None, tries };
                        return Next::Measure { centre: None, gains: g, amp: false, fresh: true };
                    }
                    LevelSample { level_dbfs: r.reading.ac_peak_dbfs, clip_fraction: r.reading.clip_fraction, lna: gains.lna, vga: gains.vga, site: Site::Here }
                } else {
                    match Self::two_windows(&mut first, &mut tries, r) {
                        Ok(None) => {
                            self.st = St::Here { gains, first, tries };
                            return Next::Measure { centre: None, gains, amp: false, fresh: false };
                        }
                        Ok(Some(level)) => {
                            let dbm = ampdecide::input_dbm(level, gains.lna, gains.vga, false);
                            self.notes.push(format!("here: {dbm:.0} dBm (LNA {} / VGA {})", gains.lna, gains.vga));
                            LevelSample { level_dbfs: level, clip_fraction: 0.0, lna: gains.lna, vga: gains.vga, site: Site::Here }
                        }
                        Err(()) => return self.refuse(Refusal::Unstable(Site::Here), "readings disagree".into()),
                    }
                };
                let mut all = self.survey.clone();
                all.push(here);
                match ampdecide::safety_check(&all) {
                    Safety::Fail { reason, detail } => self.refuse(reason, detail),
                    Safety::Pass { worst_dbm, margin_db } => {
                        self.notes.push(format!(
                            "check passed: strongest signal estimated {worst_dbm:.0} dBm, allowed up to {:.0} dBm (margin {margin_db:.0} dB){}",
                            ampdecide::max_safe_input_dbm(),
                            if self.cached { ", FM band from the previous measurement" } else { "" }
                        ));
                        crate::applog!("[{} amp] {}", self.tag, self.notes.last().map(String::as_str).unwrap_or_default());
                        if self.check_only {
                            let text = self.with_notes("safety check passed".into());
                            return Next::Done { keep_on: true, text, on_gains: None };
                        }
                        if self.channel.is_some() {
                            // The gains Auto would end with, amplifier on.
                            let ag = AutoGain::starting_at(self.work);
                            let g = ag.first();
                            self.st = St::GainOn { ag, current: g };
                            return Next::Measure { centre: None, gains: g, amp: true, fresh: true };
                        }
                        // The second window at the working gains is the first
                        // "off" measurement of the trial.
                        if gains == self.work {
                            let carriers = ampdecide::pick_carriers(spectrum, r.floor_dbfs);
                            let lv = carriers.iter().map(|&i| ampdecide::carrier_level(spectrum, i)).collect();
                            self.st = St::Trial { carriers, pending_off: Some((tm(r), lv)), pairs: Vec::new() };
                            Next::Measure { centre: None, gains: self.work, amp: true, fresh: true }
                        } else {
                            self.st = St::Trial { carriers: Vec::new(), pending_off: None, pairs: Vec::new() };
                            Next::Measure { centre: None, gains: self.work, amp: false, fresh: true }
                        }
                    }
                }
            }
            St::GainOn { mut ag, current } => {
                self.log("gains with the amplifier", current, true, r, "");
                match ag.feed(Measurement::new(&r.reading, r.noise_lsb)) {
                    Step::Try(g) => {
                        self.st = St::GainOn { ag, current: g };
                        Next::Measure { centre: None, gains: g, amp: true, fresh: true }
                    }
                    Step::Done(o) => {
                        self.notes.push(format!(
                            "gains: LNA {} / VGA {} without, LNA {} / VGA {} with the amplifier",
                            self.work.lna, self.work.vga, o.gains.lna, o.gains.vga
                        ));
                        self.st = St::ChanPairs { on_gains: o.gains, carriers: Vec::new(), pending_off: None, pairs: Vec::new() };
                        Next::Measure { centre: None, gains: self.work, amp: false, fresh: true }
                    }
                }
            }
            St::ChanPairs { on_gains, mut carriers, pending_off, mut pairs } => {
                let on = pending_off.is_some();
                if !on && carriers.is_empty() && pairs.is_empty() {
                    carriers = ampdecide::pick_carriers(spectrum, r.floor_dbfs);
                }
                let g = if on { on_gains } else { self.work };
                let m = self.chan_meas(r, spectrum, g, on, &carriers);
                self.log(
                    if on { "channel, on" } else { "channel, off" },
                    g,
                    on,
                    r,
                    &format!(", channel {:.1} dBFS, nearby noise {:.1} dBFS, S/N {:.1} dB", m.channel_dbfs, m.noise_dbfs, m.snr_db),
                );
                match pending_off {
                    None => {
                        self.st = St::ChanPairs { on_gains, carriers, pending_off: Some(m), pairs };
                        Next::Measure { centre: None, gains: on_gains, amp: true, fresh: true }
                    }
                    Some(off) => {
                        let c = ampdecide::channel_change(&off, &m);
                        crate::applog!(
                            "[{} amp] confronto {}: S/R {:.1} -> {:.1} dB, rumore vicino {:+.1} dB, canale {:+.1} dB -> {}",
                            self.tag,
                            pairs.len() + 1,
                            off.snr_db,
                            m.snr_db,
                            m.noise_dbfs - off.noise_dbfs,
                            m.channel_dbfs - off.channel_dbfs,
                            match c {
                                Some((d, ampdecide::ChannelMethod::Direct)) => format!("{d:+.1} dB (trasmissione)"),
                                Some((d, ampdecide::ChannelMethod::Local)) => format!("{d:+.1} dB (rumore vicino e portanti)"),
                                None => format!("solo rumore: all'ingresso {:+.1} dB", ampdecide::input_noise_rise(&off, &m)),
                            }
                        );
                        if pairs.is_empty() {
                            // Lines of the band: those that rise with the
                            // amplifier (input-referred) are external, the
                            // others the receiver's own.
                            let ch = self.channel.unwrap_or(Channel { offset_hz: 0.0, bw_hz: 0.0, rate: 1.0 });
                            let n = spectrum.len().max(1) as f64;
                            let dg = m.gain_db - off.gain_db;
                            for ((&i, a), b) in carriers.iter().zip(&off.carriers_db).zip(&m.carriers_db) {
                                let f = self.home + (i as f64 - n / 2.0) * ch.rate / n;
                                let rise = b - a - dg;
                                crate::applog!(
                                    "[{} amp]   riga {:.4} MHz: {a:.1} -> {b:.1} dBFS, {rise:+.1} dB riferiti all'ingresso -> {}",
                                    self.tag,
                                    f / 1e6,
                                    if rise >= ampdecide::MIN_CARRIER_RISE_DB { "esterna" } else { "interna" }
                                );
                            }
                        }
                        pairs.push((off, m));
                        if pairs.len() < ampdecide::TRIAL_PAIRS {
                            self.st = St::ChanPairs { on_gains, carriers, pending_off: None, pairs };
                            return Next::Measure { centre: None, gains: self.work, amp: false, fresh: true };
                        }
                        let v = ampdecide::decide_channel(&pairs);
                        self.last_pairs = pairs;
                        let text = self.with_notes(v.text);
                        crate::applog!("[{} amp] {text}", self.tag);
                        Next::Done { keep_on: v.keep_on, text, on_gains: Some(on_gains) }
                    }
                }
            }
            St::Trial { mut carriers, pending_off, mut pairs } => {
                let on = pending_off.is_some();
                self.log(if on { "trial on" } else { "trial off" }, self.work, on, r, "");
                match pending_off {
                    None => {
                        if carriers.is_empty() && pairs.is_empty() {
                            carriers = ampdecide::pick_carriers(spectrum, r.floor_dbfs);
                        }
                        let lv = carriers.iter().map(|&i| ampdecide::carrier_level(spectrum, i)).collect();
                        self.st = St::Trial { carriers, pending_off: Some((tm(r), lv)), pairs };
                        Next::Measure { centre: None, gains: self.work, amp: true, fresh: true }
                    }
                    Some((off, lv_off)) => {
                        let lv_on: Vec<f32> = carriers.iter().map(|&i| ampdecide::carrier_level(spectrum, i)).collect();
                        let pair = TrialPair { off, on: tm(r), carriers_off: lv_off, carriers_on: lv_on };
                        let (d, refd) = ampdecide::pair_change(&pair);
                        crate::applog!(
                            "[{} amp] confronto {}: fondo {:+.1} dB, portanti {} -> S/R {d:+.1} dB ({})",
                            self.tag,
                            pairs.len() + 1,
                            pair.on.floor_dbfs - pair.off.floor_dbfs,
                            pair.carriers_off.len(),
                            if refd { "portanti" } else { "stima dal rumore" }
                        );
                        pairs.push(pair);
                        if pairs.len() < ampdecide::TRIAL_PAIRS {
                            self.st = St::Trial { carriers, pending_off: None, pairs };
                            return Next::Measure { centre: None, gains: self.work, amp: false, fresh: true };
                        }
                        let v = ampdecide::decide_series(&pairs);
                        let text = self.with_notes(v.text);
                        crate::applog!("[{} amp] {text}", self.tag);
                        Next::Done { keep_on: v.keep_on, text, on_gains: None }
                    }
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use etere_dsp::AdcReading;

    const CENTRES: &[f64] = &[91e6, 98e6];
    const WORK: Gains = Gains { lna: 40, vga: 8 };

    fn res(peak: f32, rms: f32, clip: f32, floor: f32) -> ProbeResult {
        ProbeResult {
            reading: AdcReading { peak_dbfs: peak, rms_dbfs: rms, clip_fraction: clip, samples: 65_536, dc_dbfs: -60.0, ac_peak_dbfs: peak, ac_rms_dbfs: rms },
            floor_dbfs: floor,
            noise_lsb: 2.0,
        }
    }

    fn spectrum(floor: f32, carriers: &[(usize, f32)]) -> Vec<f32> {
        let mut v = vec![floor; 1024];
        for &(i, l) in carriers {
            v[i] = l;
        }
        v
    }

    /// Drives a whole procedure: survey (2 centres), here, 3 pairs.
    fn run(survey_rms: f32, here_rms: f32, off_floor: f32, on_floor: f32, carrier_rise: f32) -> (Vec<Next>, AmpProcedure) {
        let (mut p, first) = AmpProcedure::start(98.5e6, WORK, None, CENTRES, None, "test");
        let mut steps = vec![first];
        let sp_off = spectrum(off_floor, &[(100, off_floor + 30.0), (300, off_floor + 25.0)]);
        let sp_on = spectrum(on_floor, &[(100, off_floor + 30.0 + carrier_rise), (300, off_floor + 25.0 + carrier_rise)]);
        loop {
            let next = match steps.last().unwrap() {
                Next::Done { .. } => break,
                Next::Measure { centre, gains, amp, .. } => {
                    let away = centre.is_some_and(|c| c != 98.5e6) || *gains == SURVEY_GAINS;
                    if away {
                        p.feed(&res(survey_rms + 10.0, survey_rms, 0.0, -90.0), &spectrum(-90.0, &[]))
                    } else if *amp {
                        p.feed(&res(here_rms + 10.0, here_rms, 0.0, on_floor), &sp_on)
                    } else {
                        p.feed(&res(here_rms + 10.0, here_rms, 0.0, off_floor), &sp_off)
                    }
                }
            };
            steps.push(next);
            assert!(steps.len() < 40, "runaway");
        }
        (steps, p)
    }

    #[test]
    fn full_run_measures_twice_and_interleaves_three_pairs() {
        // FM band: RMS -45 dBFS at 0/10 -> level -33 -> -51 dBm. Here at 40/8:
        // RMS -30 -> level -18 -> -74 dBm. Carriers rise 7 dB, floor 2: +5.
        let (steps, p) = run(-45.0, -30.0, -80.0, -78.0, 7.0);
        let measures: Vec<&Next> = steps.iter().filter(|n| matches!(n, Next::Measure { .. })).collect();
        // 2 survey centres x 2 windows, here 2 windows, then on, off, on, off, on.
        assert_eq!(measures.len(), 4 + 2 + 5, "{steps:?}");
        let amps: Vec<bool> = measures.iter().skip(6).map(|n| matches!(n, Next::Measure { amp: true, .. })).collect();
        assert_eq!(amps, [true, false, true, false, true]);
        match steps.last().unwrap() {
            Next::Done { keep_on, text, .. } => {
                assert!(*keep_on, "{text}");
                assert!(text.contains("reference carriers") && text.contains("check passed"), "{text}");
            }
            n => panic!("{n:?}"),
        }
        assert!(p.survey_to_cache.is_some());
    }

    #[test]
    fn amplifier_that_does_not_help_stays_off_every_time() {
        // The 173.825 MHz case: floor +4.5 dB, carriers +2.5 dB -> -2 dB.
        for _ in 0..10 {
            let (steps, _) = run(-45.0, -30.0, -80.0, -75.5, 2.5);
            match steps.last().unwrap() {
                Next::Done { keep_on, text, .. } => assert!(!*keep_on && text.contains("worsens by 2 dB"), "{text}"),
                n => panic!("{n:?}"),
            }
        }
    }

    #[test]
    fn strong_fm_band_refuses_and_is_not_cached() {
        // RMS -20 dBFS at 0/10 -> level -8 -> -26 dBm: over -30.
        let (steps, p) = run(-20.0, -30.0, -80.0, -78.0, 7.0);
        match steps.last().unwrap() {
            Next::Done { keep_on, text, .. } => {
                assert!(!*keep_on);
                assert!(text.contains("signal too strong in the FM band"), "{text}");
            }
            n => panic!("{n:?}"),
        }
        assert!(p.survey_to_cache.is_none(), "a refusal is never cached");
    }

    #[test]
    fn a_stray_peak_does_not_decide_the_level() {
        // One window with a transient peak at -2 dBFS (RMS normal) and one
        // without: the level stays RMS + 12.
        assert_eq!(ampdecide::window_level((-2.0, -45.0), (-35.0, -45.5)), Some(-33.0));
        // Windows that disagree: no level.
        assert_eq!(ampdecide::window_level((-30.0, -40.0), (-20.0, -30.0)), None);
        // A peak in both windows counts.
        assert_eq!(ampdecide::window_level((-10.0, -45.0), (-11.0, -45.0)), Some(-11.0));
    }
}
