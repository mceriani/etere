//! Auto on the UI side: start / cancel, following the engine's reports and
//! applying the results. The logic lives in `crate::autologic`.

use eframe::egui::{self, RichText, Ui};

use super::{theme, CtlSnap, EtereApp};
use crate::autologic::{self, AutoEvent, AutoView};
use crate::bandplan;
use crate::config;
use crate::engine::{AutoRequest, Command};

impl EtereApp {
    /// Starts Auto on the current VFO (starting reception if needed). The
    /// band-plan mode is applied at once so something sensible plays while
    /// the classifier waits.
    pub(super) fn start_auto(&mut self) {
        if self.scan.running() {
            return;
        }
        if !self.running() {
            // The engine queues the commands until the source is open.
            self.start_engine_now();
        }
        let hint = bandplan::mode_hint(self.tuning.vfo);
        // A new Auto starts the width over; meanwhile the width stays what it
        // was for the mode (the user's), the tuning step is never touched.
        self.stop_width_follow();
        self.auto_width_note = None;
        if let Some(m) = hint {
            if m != self.mode() {
                self.set_mode(m);
            }
        }
        let id = self.auto.start(true);
        self.auto_result_at = None;
        self.auto_started_at = Some(std::time::Instant::now());
        self.auto_search_sent = false;
        self.auto_gain_text = None;
        self.auto_amp_text = None;
        self.auto_amp_applied = None;
        self.auto_search_at = None;
        self.auto_end_at = None;
        self.auto_start_pos = self.file_pos();
        self.auto_result_pos = f32::NAN;
        // Auto manages the squelch threshold only if the squelch is on, and
        // until the user moves it.
        if let Some(old) = self.sq_auto.take() {
            if old.hyst != DEFAULT_HYST_DB {
                self.send(Command::SquelchHysteresis(DEFAULT_HYST_DB));
            }
        }
        self.sq_auto = auto_manages_squelch(self.settings.squelch_on, self.settings.squelch_auto).then(|| SqAuto {
            at_press: self.settings.squelch_db,
            bw_at_press: self.settings.bandwidth(),
            changed: false,
            last_change: None,
            hyst: DEFAULT_HYST_DB,
            classified: false,
            occupied_said: false,
        });
        self.send(Command::AutoStart(AutoRequest { id, hint, gains: true, try_amp: self.settings.amp_auto_allowed }));
        // Started together with reception, nothing is measured yet: no figures.
        let act = self.engine.as_ref().map(|e| e.shared.activity()).unwrap_or_default();
        let measured = if act.history_s >= 1.0 {
            format!(
                ", S/N {:.1} dB, channel level {:.1} dBFS, {}",
                act.snr_now_db,
                act.level_dbfs,
                if act.active { "station active" } else { "channel free" }
            )
        } else {
            ", S/N and level not measured yet".to_string()
        };
        crate::applog!(
            "Auto avviato: VFO {:.0} Hz, modo {}, larghezza {:.0} Hz, LNA {} VGA {} AMP {}, squelch {}{measured}, prova AMP {}",
            self.tuning.vfo,
            config::mode_name(self.mode()),
            self.settings.bandwidth(),
            self.settings.lna_db,
            self.settings.vga_db,
            if self.amp { "acceso" } else { "spento" },
            match (self.settings.squelch_on, self.settings.squelch_auto) {
                (true, true) => "automatico".to_string(),
                (on, _) => format!("{} a {:.0} dBFS", if on { "attivo" } else { "spento" }, self.settings.squelch_db),
            },
            if self.settings.amp_auto_allowed { "consentita" } else { "no" }
        );
        // The band-plan mode set here is Auto's, not the user's.
        self.ctl_snap = self.controls();
    }

    /// Cancels a running Auto (manual retune, mode change, "Ferma Auto").
    pub(super) fn cancel_auto(&mut self, why: &str) {
        // Every manual change of frequency or mode comes through here: the
        // user's choice wins over the width follower too.
        self.stop_width_follow();
        // After the classification its mode, centre and width stay; the
        // engine puts the user's gains back.
        let kept = if self.auto.found_text().is_some() { "\nmode, centre and width stay" } else { "" };
        if self.auto.cancel(&format!("Auto stopped:\n{why}{kept}")) {
            self.send(Command::AutoCancel);
            // Auto's squelch management ends here. The threshold in force
            // when Auto was pressed comes back at the end of the frame
            // (`settle_auto_squelch`), only if the user's input left the
            // channel as it was: a retune or a mode change that cancelled
            // Auto leaves the threshold where it is.
            if let Some(sa) = self.sq_auto.take() {
                if sa.hyst != DEFAULT_HYST_DB {
                    self.send(Command::SquelchHysteresis(DEFAULT_HYST_DB));
                }
                self.sq_restore = Some(sa);
            }
        }
    }

    /// End of each frame, with the controls before and after the user's
    /// input: settles a cancelled Auto's threshold, and ends Auto's squelch
    /// management when the user changed the channel (Auto's own centring,
    /// mode and width follower act before the snapshot and do not count).
    pub(super) fn settle_auto_squelch(&mut self, was: &CtlSnap, now: &CtlSnap) {
        let ended = user_channel_change(was, now);
        let sq_moved = now.sq_on != was.sq_on || now.sq_db != was.sq_db;
        if let Some(sa) = self.sq_restore.take() {
            if let Some(what) = ended.or(sq_moved.then_some("squelch changed")) {
                crate::applog!(
                    "[squelch] Auto fermato ({what}): soglia lasciata a {:.0} dBFS",
                    self.settings.squelch_db
                );
            } else if sa.changed && auto_manages_squelch(self.settings.squelch_on, self.settings.squelch_auto) {
                // For the width now in force.
                let old = self.settings.squelch_db;
                let bw = self.settings.bandwidth().max(1.0);
                self.settings.squelch_db = autologic::whole_db(sa.at_press + 10.0 * (bw / sa.bw_at_press.max(1.0)).log10());
                self.send(Command::Squelch(self.squelch()));
                // The restore is Auto's, not the user's.
                self.ctl_snap = self.controls();
                crate::applog!("[squelch] Auto fermato: soglia da {old:.0} a {:.0} dBFS (quella di prima di Auto)", self.settings.squelch_db);
            }
        }
        if let Some(what) = ended {
            self.end_auto_squelch(what);
        }
    }

    /// Auto stops managing the squelch; the threshold stays where it is.
    pub(super) fn end_auto_squelch(&mut self, why: &str) {
        if let Some(sa) = self.sq_auto.take() {
            crate::applog!(
                "[squelch] {why}: Auto non gestisce più lo squelch (soglia lasciata a {:.0} dBFS)",
                self.settings.squelch_db
            );
            if sa.hyst != DEFAULT_HYST_DB {
                self.send(Command::SquelchHysteresis(DEFAULT_HYST_DB));
            }
        }
    }

    /// The user moved a gain or the amplifier: while Auto searches, that
    /// ends the search (what Auto found stays).
    pub(super) fn gains_touched(&mut self) {
        if matches!(self.auto.view, AutoView::Searching { .. }) {
            self.cancel_auto("gains changed by hand");
        }
    }

    /// The user moved the squelch: from here on the threshold is theirs
    /// until the next Auto.
    pub(super) fn squelch_touched(&mut self) {
        if let Some(sa) = self.sq_auto.take() {
            crate::applog!("[squelch] l'utente ha mosso lo squelch: Auto non lo gestisce più");
            if sa.hyst != DEFAULT_HYST_DB {
                self.send(Command::SquelchHysteresis(DEFAULT_HYST_DB));
            }
        }
    }

    /// Sets Auto's threshold (whole dB) with the hysteresis that suits it,
    /// and logs why.
    fn set_auto_squelch(&mut self, t: f32, noise: f32, why: &str) {
        // The automatic squelch does not use the manual threshold.
        if !auto_manages_squelch(self.settings.squelch_on, self.settings.squelch_auto) {
            return;
        }
        let old = self.settings.squelch_db;
        let t = autologic::whole_db(t);
        if t == old {
            return;
        }
        self.settings.squelch_db = t;
        self.send(Command::Squelch(self.squelch()));
        let h = crate::activity::squelch_hysteresis(t, noise);
        if let Some(sa) = self.sq_auto.as_mut() {
            sa.changed = true;
            sa.last_change = Some(std::time::Instant::now());
            if sa.hyst != h {
                sa.hyst = h;
                self.send(Command::SquelchHysteresis(h));
            }
        }
        crate::applog!("[squelch] soglia da {old:.0} a {t:.0} dBFS (isteresi {h:.0} dB): {why}");
    }

    /// Auto's squelch, driven by the activity tracker (every frame while
    /// Auto manages it):
    /// * from the moment Auto is pressed: closed while the tracker sees a
    ///   transmission for `SQ_OPEN_AFTER_S` -> the threshold goes at once
    ///   under the station's level;
    /// * once the result is applied and the tracker has confirmed noise: the
    ///   target of `activity::squelch_target`, applied when it differs by
    ///   `SQ_MIN_STEP_DB` and not more often than every `SQ_MIN_INTERVAL_S`.
    pub(super) fn manage_squelch(&mut self) {
        let Some(sa) = self.sq_auto else { return };
        // Automatic squelch: its threshold is not the manual one; Auto
        // leaves the squelch alone (nothing set, nothing logged).
        if !auto_manages_squelch(self.settings.squelch_on, self.settings.squelch_auto) {
            return;
        }
        if self.scan.running() {
            self.end_auto_squelch("scan started");
            return;
        }
        let Some(e) = &self.engine else { return };
        if !self.settings.squelch_on {
            return;
        }
        let st = &e.shared.stats;
        if st.auto_quiet.load(std::sync::atomic::Ordering::Relaxed) {
            return;
        }
        let act = e.shared.activity();
        let open = st.squelch_open.load(std::sync::atomic::Ordering::Relaxed);
        let cur = self.settings.squelch_db;
        // The level itself must witness the station now (over the floor):
        // at the end of an over the tracker stays active for its OFF time
        // while the level is already back on the noise.
        // The floor is the noise only once the history holds some idle
        // time; before that (Auto pressed during an over) the spectral S/R
        // witnesses the station.
        let idle_s = act.history_s - act.active_s;
        let floor_known = act.floor_dbfs.is_finite() && idle_s >= (SQ_FLOOR_IDLE_FRACTION * act.history_s).max(1.0);
        let level_on = act.level_dbfs.is_finite()
            && ((floor_known && act.level_dbfs >= act.floor_dbfs + crate::activity::LEVEL_OVER_FLOOR_DB)
                || (act.station_p10_dbfs.is_finite() && act.level_dbfs >= act.station_p10_dbfs - crate::activity::VOICE_CLEARANCE_DB)
                || (!floor_known && act.snr_now_db >= crate::activity::SPECTRAL_ACTIVE_DB));
        if !open && act.active_at_least(SQ_OPEN_AFTER_S) && level_on && !act.paused {
            // The station's own 10th percentile once known (a fading tail
            // or a muted visit's edge is not the station), else the level.
            let station = if act.station_p10_dbfs.is_finite() { act.station_p10_dbfs } else { act.level_dbfs };
            let t = (station - crate::activity::VOICE_CLEARANCE_DB).floor();
            if t < cur {
                self.set_auto_squelch(
                    t,
                    act.noise_median_dbfs,
                    &format!(
                        "closed on a transmission (active for {:.1} s, level {:.1} dBFS, station p10 {:.1}, noise {:.1} dBFS)",
                        act.active_for_s, act.level_dbfs, act.station_p10_dbfs, act.noise_median_dbfs
                    ),
                );
                return;
            }
        }
        let applied = matches!(self.auto.view, AutoView::Searching { .. } | AutoView::Finished { .. });
        if !applied || sa.last_change.is_some_and(|t| t.elapsed().as_secs_f64() < SQ_MIN_INTERVAL_S) {
            return;
        }
        // A threshold Auto set, open with no station in the tracker: the
        // noise rose over it. Raised over the present noise at once (the
        // history's median below takes half a minute to follow).
        if open && sa.changed && !act.active && act.idle_for_s >= crate::activity::OPEN_ON_NOISE_S && !act.paused {
            if let Some((t, noise)) = crate::activity::open_on_noise_target(act.level_dbfs, act.noise_ref_dbfs, act.station_p10_dbfs) {
                if t > cur {
                    let why = format!(
                        "open on noise for {:.1} s: the noise rose (level {:.1} dBFS, beside the channel {:.1} dBFS, station p10 {:.1})",
                        act.idle_for_s, act.level_dbfs, act.noise_ref_dbfs, act.station_p10_dbfs
                    );
                    self.set_auto_squelch(t, noise, &why);
                    return;
                }
            }
        }
        // Noise: the confirmed noise (slots well away from any activity);
        // without enough of it (overs with short pauses), the level floor
        // (10th percentile of the history), once the history is long enough
        // to hold pauses.
        let (noise, from_floor) = if act.noise_s >= SQ_MIN_NOISE_S {
            (act.noise_median_dbfs, false)
        } else if act.history_s >= SQ_FLOOR_HISTORY_S
            && act.floor_dbfs.is_finite()
            && act.station_median_dbfs.is_finite()
            && (act.history_s - act.active_s >= SQ_FLOOR_IDLE_FRACTION * act.history_s
                || act.floor_dbfs <= act.station_p10_dbfs - SQ_FLOOR_UNDER_STATION_DB)
        {
            (act.floor_dbfs, true)
        } else {
            return;
        };
        // The history's "noise" against the noise beside the channel: a
        // station that never stops is not noise.
        let r = act.noise_ref_dbfs;
        let station_seen = sa.classified && !act.active;
        match crate::activity::occupied_squelch(noise, r, act.level_dbfs, station_seen) {
            crate::activity::Occupancy::Free => {}
            crate::activity::Occupancy::Occupied(t) => {
                if (t - cur).abs() >= SQ_MIN_STEP_DB {
                    let why = format!(
                        "channel always busy: the history's noise {noise:.1} dBFS is {:.1} dB above the one beside the channel ({r:.1} dBFS){}; threshold on the noise beside plus the margin, below the station (level {:.1} dBFS)",
                        noise - r,
                        if station_seen { ", the classifier found a station" } else { "" },
                        act.level_dbfs
                    );
                    self.set_auto_squelch(t, r, &why);
                    if let Some((_, d)) = self.auto_gain_text.as_mut() {
                        d.push_str(&format!("\nSquelch at {t:.0} dBFS: channel always busy, threshold on the noise beside the channel."));
                    }
                }
                return;
            }
            crate::activity::Occupancy::Untrusted => {
                if !sa.occupied_said {
                    crate::applog!(
                        "[squelch] lasciato com'era a {cur:.0} dBFS (canale sempre occupato): rumore della storia {noise:.1} dBFS, accanto al canale {r:.1} dBFS, livello {:.1} dBFS: nessuna soglia sicura tra i due",
                        act.level_dbfs
                    );
                    if let Some(s) = self.sq_auto.as_mut() {
                        s.occupied_said = true;
                    }
                    if let Some((_, d)) = self.auto_gain_text.as_mut() {
                        d.push_str("\nsquelch: left as it was (channel always busy)");
                    }
                }
                return;
            }
        }
        let Some((t, margin)) = crate::activity::squelch_target(noise, act.station_median_dbfs, act.station_p10_dbfs) else { return };
        // Never under the present noise, nor (no station seen yet) under the
        // user's own threshold.
        let t = crate::activity::guard_target(t, sa.at_press, act.level_dbfs, act.active, act.noise_ref_dbfs, act.station_p10_dbfs);
        if (t - cur).abs() >= SQ_MIN_STEP_DB {
            let why = if from_floor {
                format!(
                    "noise estimated from the floor {noise:.1} dBFS ({:.0} s of history, confirmed noise only {:.1} s), station {:.1} dBFS (p10 {:.1}), margin {margin:.1} dB",
                    act.history_s, act.noise_s, act.station_median_dbfs, act.station_p10_dbfs
                )
            } else {
                format!(
                    "confirmed noise {noise:.1} dBFS (p90 {:.1}, {:.1} s), station {:.1} dBFS (p10 {:.1}), margin {margin:.1} dB",
                    act.noise_p90_dbfs, act.noise_s, act.station_median_dbfs, act.station_p10_dbfs
                )
            };
            self.set_auto_squelch(t, noise, &why);
            if let Some((_, d)) = self.auto_gain_text.as_mut() {
                d.push_str(&format!("\nSquelch at {t:.0} dBFS: noise between transmissions {noise:.0} dBFS plus {margin:.1} dB."));
            }
        }
    }

    /// Starts the gain search once the classification is applied and the
    /// width rests on a solid figure (or there is none to wait for, or a
    /// minute passed): the search measures the channel as it will be heard.
    fn maybe_start_search(&mut self) {
        if self.auto_search_sent || !matches!(self.auto.view, AutoView::Searching { .. }) {
            return;
        }
        // At once after the classification: the gains are compared on the
        // transmissions that follow (waiting for the width's solid figure
        // kept the search from starting for a minute under ~13 dB, where
        // the width is never measured). The width follower is held during
        // the search's muted visits and its changes reach the search.
        if self.auto_result_at.is_some() {
            self.auto_search_sent = true;
            self.send(Command::AutoSearch);
        }
    }

    /// Starts measuring and following the listening width for the mode in
    /// use (after Auto's verdict and after the scan list's "listen").
    pub(super) fn start_width_follow(&mut self, settled: bool) {
        let m = self.mode();
        self.width_follow = autologic::WidthFollower::start(m, settled);
        self.send(Command::WidthTracking(autologic::width_kind(m)));
    }

    /// Stops following (the user touched width, mode or frequency).
    pub(super) fn stop_width_follow(&mut self) {
        if self.width_follow.active() {
            self.width_follow.stop();
            self.send(Command::WidthTracking(None));
        }
    }

    /// Follows the running width figure (the first solid figure in either
    /// direction, then widening only) and refines the centring once from
    /// the measured carrier; the Auto result's text and the squelch
    /// threshold follow.
    pub(super) fn poll_width(&mut self) {
        if !self.width_follow.active() {
            return;
        }
        let Some(est) = self.engine.as_ref().and_then(|e| e.shared.width_estimate()) else { return };
        let m = self.mode();
        let idx = config::mode_index(m);
        let present = self.settings.bandwidths[idx];
        let note = autologic::width_note(est.peak_deviation_hz, est.audio_top_hz, est.modulated_s, est.provisional);
        // Second centring correction, once, from the carrier averaged over
        // the transmission (FM), within the station's own channel.
        if !est.provisional && !self.width_follow.centred && m == etere_dsp::Mode::Nfm {
            self.width_follow.centred = true;
            if let Some(o) = autologic::centre_refinement(est.carrier_offset_hz, bandplan::channel_width_hz(self.tuning.vfo)) {
                let to = autologic::land_on_grid(self.tuning.vfo + o, autologic::centre_grid(self.tuning.vfo));
                crate::applog!("[centratura] portante misurata a {o:+.0} Hz: VFO da {:.0} a {to:.0} Hz", self.tuning.vfo);
                self.tune(to);
                self.auto_centre_note = Some(format!("centring refined by {o:+.0} Hz on the measured carrier"));
                if let AutoView::Finished { text } | AutoView::Searching { text, .. } = &mut self.auto.view {
                    *text = autologic::summary_with_centre(text, o);
                }
                // The tracker starts again after the retune: the figure
                // that follows rests on the centred filter.
                return;
            }
        }
        // Never wider than the widest emission plausible in this band.
        let cap = bandplan::max_emission_hz(self.tuning.vfo).map(|c| c as f32);
        let required = match (est.required_hz, cap) {
            (Some(r), Some(c)) if r > c => {
                crate::applog!("[larghezza] misura {r:.0} Hz oltre il massimo della banda: limitata a {c:.0} Hz");
                Some(c)
            }
            (r, _) => r,
        };
        let new = self.width_follow.update(required, est.modulated_s, est.provisional, present);
        if let Some(bw) = new {
            crate::applog!("[larghezza] {:.1} s di modulazione: larghezza da {present:.0} a {bw:.0} Hz ({note})", est.modulated_s);
            self.settings.bandwidths[idx] = bw;
            self.send(Command::Bandwidth(bw));
            // Auto's threshold moves with the noise of the new width; the
            // target rule refines it once the tracker has noise again.
            if self.sq_auto.is_some() && self.settings.squelch_on {
                let shift = 10.0 * (bw / present.max(1.0)).log10();
                let noise = self.engine.as_ref().map_or(f32::NAN, |e| e.shared.activity().noise_median_dbfs);
                self.set_auto_squelch(self.settings.squelch_db + shift, noise + shift, &format!("follows the width {bw:.0} Hz ({shift:+.1} dB of noise)"));
            }
            if let AutoView::Finished { text } | AutoView::Searching { text, .. } = &mut self.auto.view {
                *text = autologic::summary_with_width(text, bw);
            }
        } else if self.width_follow.settled && !est.provisional {
            // The figure confirmed the width in force: no longer "to be
            // measured".
            if let AutoView::Finished { text } | AutoView::Searching { text, .. } = &mut self.auto.view {
                if text.lines().any(|l| l.starts_with("width:")) {
                    *text = autologic::summary_with_width(text, present);
                }
            }
        }
        if self.auto_width_note.is_some() || new.is_some() {
            self.auto_width_note = Some(note);
        }
        if !self.width_follow.active() {
            self.send(Command::WidthTracking(None));
        }
    }

    pub(super) fn poll_auto(&mut self) {
        self.maybe_start_search();
        let report = match &self.engine {
            Some(e) if self.auto.running() => e.shared.lock_auto().clone(),
            _ => return,
        };
        if report.amp_text.is_some() {
            self.auto_amp_text = report.amp_text.clone();
        }
        // Only the amplifier option can switch it on (and only after the
        // safety check); show the state the hardware is in, once per verdict.
        if let Some(on) = autologic::amp_verdict_to_show(report.amp_on, &mut self.auto_amp_applied) {
            self.amp = on;
        }
        let events = self.auto.on_report(&report);
        // The search's first visit (test report).
        if self.auto_search_at.is_none() && matches!(self.auto.view, AutoView::Searching { search: Some((_, t, false)), .. } if t > 0) {
            self.auto_search_at = Some(self.auto_moment());
        }
        for ev in events {
            match ev {
                AutoEvent::Gains(o) => {
                    self.auto_gain_text = Some(match &report.search_text {
                        Some((t, d)) => (t.clone(), d.clone()),
                        None => autologic::gains_label(&o, self.amp),
                    });
                    // Auto's threshold moves with the channel noise, so the
                    // new gains neither chop speech nor open on noise; the
                    // target rule refines it afterwards.
                    if let Some(sh) = report.noise_shift_db.filter(|s| s.is_finite() && s.abs() >= 0.5) {
                        if self.sq_auto.is_some() && self.settings.squelch_on {
                            let noise = self.engine.as_ref().map_or(f32::NAN, |e| e.shared.activity().noise_median_dbfs);
                            self.set_auto_squelch(self.settings.squelch_db + sh, noise + sh, &format!("follows the channel noise with the new gains ({sh:+.1} dB)"));
                        }
                    }
                    if o.gains.lna != self.settings.lna_db {
                        self.settings.lna_db = o.gains.lna;
                    }
                    if o.gains.vga != self.settings.vga_db {
                        self.settings.vga_db = o.gains.vga;
                    }
                    // Keeps the engine's idea of the user gains in step.
                    self.send(Command::Lna(o.gains.lna));
                    self.send(Command::Vga(o.gains.vga));
                    // The search was the last step.
                    if let Some(t) = self.auto.found_text().map(str::to_string) {
                        self.auto.finish(t);
                    }
                    self.auto_end_at = Some(self.auto_moment());
                }
                AutoEvent::Result { c, noise_dbfs_per_hz, offset_hz } => {
                    let vfo = self.tuning.center + offset_hz;
                    let plan = autologic::plan_apply(&c, vfo, autologic::centre_grid(vfo), noise_dbfs_per_hz);
                    if let Some(m) = plan.mode {
                        // Measured width (not provisional); otherwise the
                        // band's standard channel until the follower has a
                        // solid figure: a width carried over from before
                        // never survives an Auto.
                        let bw = plan.bandwidth_hz.unwrap_or_else(|| autologic::standard_bandwidth(m, plan.vfo_hz));
                        self.settings.bandwidths[config::mode_index(m)] = bw;
                        if m != self.mode() {
                            self.set_mode(m);
                        } else {
                            self.send(Command::Bandwidth(self.settings.bandwidth()));
                        }
                    }
                    if (plan.vfo_hz - self.tuning.vfo).abs() > 0.5 {
                        self.tune(plan.vfo_hz);
                    }
                    // The squelch keeps the threshold in force until the
                    // activity tracker has read the noise between overs
                    // (`manage_squelch`): the noise estimated beside the
                    // channel can be several dB off what the detector reads.
                    crate::applog!(
                        "[auto] verdetto {:?} ({:.2}), larghezza {} ({}), VFO {:.0} Hz",
                        c.kind,
                        c.confidence,
                        plan.bandwidth_hz.map_or("invariata".to_string(), |b| format!("{b:.0} Hz applicata")),
                        plan.width_note,
                        plan.vfo_hz
                    );
                    // A modulation measured on the channel: a station is
                    // there even if the activity tracker sees none (one
                    // that never stops; see `manage_squelch`).
                    if let Some(sa) = self.sq_auto.as_mut() {
                        sa.classified = plan.mode.is_some() && !c.decided_by_hint && c.confidence >= 0.6;
                    }
                    self.auto_width_note = (!plan.width_note.is_empty()).then(|| plan.width_note.clone());
                    let settled = plan.bandwidth_hz.is_some();
                    let mut summary = if settled || autologic::width_kind(self.mode()).is_none() {
                        plan.summary
                    } else {
                        format!("{}\nwidth: measured when it transmits", plan.summary)
                    };
                    // The automatic squelch stays automatic: Auto writes no
                    // threshold (see `auto_manages_squelch`).
                    if self.settings.squelch_on && self.settings.squelch_auto {
                        summary.push_str("\nsquelch: stays automatic");
                    }
                    self.auto_centre_note = None;
                    // Applied at once; the gain search follows.
                    self.auto.searching(summary);
                    self.auto_result_at = Some(std::time::Instant::now());
                    self.auto_result_pos = self.file_pos();
                    self.auto_search_sent = false;
                    // Then keep measuring while listening: the first solid
                    // width either way, then widening if needed.
                    self.start_width_follow(settled);
                }
            }
        }
    }

    /// Auto button and its status, in a box of fixed height under it, so
    /// nothing below moves when Auto starts, progresses or ends. Plain words
    /// in the box; technical figures in its hover text.
    pub(super) fn auto_controls(&mut self, ui: &mut Ui) {
        ui.horizontal(|ui| {
            if self.auto.running() {
                if ui
                    .add(egui::Button::new(RichText::new("Stop Auto").strong()).fill(egui::Color32::from_rgb(110, 60, 20)))
                    .clicked()
                {
                    self.cancel_auto("stopped by the user");
                }
            } else if ui
                .add_enabled(!self.scan.running(), egui::Button::new(RichText::new("Auto").strong()))
                .on_hover_text(
                    "Sets the gains and recognises the signal type on the VFO. It keeps listening until \
                     it hears a signal (even for minutes); it stops with «Stop Auto» or by changing \
                     frequency or mode. It tries the RF amplifier only if the option is on.",
                )
                .on_disabled_hover_text("Not available during the scan")
                .clicked()
            {
                self.start_auto();
            }
        });
        // Lines in display order with a priority: when more than AUTO_LINES
        // are wanted, the least important go (they stay in the hover text).
        // Kept first: the state, the amplifier outcome (always shown), the
        // gains; then the second state line; last the gains note.
        let mut lines: Vec<(String, egui::Color32, bool, u8)> = Vec::with_capacity(8);
        let (status, color) = match &self.auto.view {
            AutoView::Idle => ("Auto: gains and signal type\non the VFO, with one click".to_string(), theme::AXIS_TEXT),
            AutoView::Gains { step, search } => (autologic::search_status(*step, *search), theme::ACCENT),
            AutoView::Waiting => {
                let m = config::mode_name(self.mode());
                (format!("Auto: waiting for a signal\nmeanwhile {m}, chosen from the band"), theme::ACCENT)
            }
            AutoView::Collecting { progress } => {
                (format!("Auto: signal present, analysis {:.0}%", progress * 100.0), theme::ACCENT)
            }
            AutoView::Searching { text, search } => {
                // Never "waiting for a transmission" while one is heard.
                let active = self.engine.as_ref().is_some_and(|e| e.shared.activity().active);
                (format!("{text}\n{}", autologic::search_line_heard(*search, active)), theme::ACCENT)
            }
            AutoView::Finished { text } => (text.clone(), theme::OK),
            AutoView::Cancelled { text } => (text.clone(), theme::WARN),
            AutoView::Failed { text } => (text.clone(), theme::ERROR),
        };
        for (i, l) in status.lines().enumerate() {
            lines.push((l.to_string(), color, false, if i == 0 { 9 } else { 3 }));
        }
        let mut hover = status.replace('\n', " ");
        if let Some(n) = &self.auto_width_note {
            hover.push_str(&format!("\n\n{n}"));
        }
        if let Some(n) = &self.auto_centre_note {
            hover.push_str(&format!("\n{n}"));
        }
        let mut note: Option<String> = None;
        if !matches!(self.auto.view, AutoView::Idle) {
            if let Some((g, detail)) = &self.auto_gain_text {
                let mut gl = g.lines();
                if let Some(first) = gl.next() {
                    lines.push((first.to_string(), theme::AXIS_TEXT, true, 7));
                }
                note = gl.next().map(str::to_string);
                hover.push_str(&format!("\n\n{}\n{detail}", g.replace('\n', ", ")));
            }
            if let Some(a) = &self.auto_amp_text {
                for l in autologic::amp_short(a).lines() {
                    // Switched on: in the warning colour, like the checkbox's
                    // own note, so the choice is seen at a glance.
                    let colour = if l.starts_with("Amplifier on") || l.starts_with("Warning") { theme::WARN } else { theme::AXIS_TEXT };
                    lines.push((l.to_string(), colour, true, 8));
                }
                hover.push_str(&format!("\n\nAmplifier: {a}"));
            }
        }
        if let Some(n) = note {
            lines.push((n, theme::AXIS_TEXT, true, 1));
        }
        while lines.len() > AUTO_LINES {
            // Drop the last line among those of lowest priority.
            let min = lines.iter().map(|l| l.3).min().unwrap_or(0);
            if let Some(i) = lines.iter().rposition(|l| l.3 == min) {
                lines.remove(i);
            }
        }        let line_h = ui.text_style_height(&egui::TextStyle::Body).max(15.0) + 1.0;
        let h = AUTO_LINES as f32 * line_h;
        let w = ui.available_width();
        let r = ui
            .allocate_ui_with_layout(egui::vec2(w, h), egui::Layout::top_down(egui::Align::Min), |ui| {
                ui.set_min_size(egui::vec2(w, h));
                ui.spacing_mut().item_spacing.y = 1.0;
                for (text, color, weak, _) in &lines {
                    let t = RichText::new(text).size(12.0).color(*color);
                    ui.add(egui::Label::new(if *weak { t.weak() } else { t }).wrap_mode(egui::TextWrapMode::Extend));
                }
            })
            .response;
        if !matches!(self.auto.view, AutoView::Idle) {
            r.on_hover_text(hover);
        }
    }
}

/// Auto's squelch (see `manage_squelch`): closed on a transmission the
/// tracker has seen this long -> lowered at once; the target needs this much
/// confirmed noise, a difference this large, and this long since the last
/// change.
const SQ_OPEN_AFTER_S: f32 = 0.3;
const SQ_MIN_NOISE_S: f32 = 1.0;
/// Without confirmed noise, the level floor stands for it after this much
/// history (s).
const SQ_FLOOR_HISTORY_S: f32 = 5.0;
/// ... and when at least this fraction of the history was idle (the floor is
/// the 10th percentile: with less idle time it is the station's level).
const SQ_FLOOR_IDLE_FRACTION: f32 = 0.15;
/// ... or when the floor lies this far under the station's 10th percentile
/// (overs with short pauses: the floor is then the pauses, not the station).
const SQ_FLOOR_UNDER_STATION_DB: f32 = 6.0;
const SQ_MIN_STEP_DB: f32 = 2.0;
const SQ_MIN_INTERVAL_S: f64 = 2.0;
/// The demodulator's own squelch hysteresis.
pub(super) const DEFAULT_HYST_DB: f32 = 3.0;

/// What in the user's input of one frame ends Auto's squelch management:
/// frequency, mode or (same mode) width; `None` = the channel is the same.
fn user_channel_change(was: &CtlSnap, now: &CtlSnap) -> Option<&'static str> {
    if now.vfo != was.vfo {
        Some("tuning changed by hand")
    } else if now.mode != was.mode {
        Some("mode changed by hand")
    } else if now.bw != was.bw {
        Some("width changed by hand")
    } else {
        None
    }
}

/// Auto manages the squelch threshold (from the press until the user moves
/// the squelch, changes the channel or the next Auto).
#[derive(Clone, Copy, Debug)]
pub(super) struct SqAuto {
    /// Threshold and width when Auto was pressed (restored by "Ferma Auto").
    pub at_press: f32,
    pub bw_at_press: f32,
    pub changed: bool,
    pub last_change: Option<std::time::Instant>,
    /// Hysteresis sent to the demodulator, dB.
    pub hyst: f32,
    /// Auto's classifier found a modulated station on the channel.
    pub classified: bool,
    /// "Channel always occupied" already said (said once).
    pub occupied_said: bool,
}

/// Auto adjusts the manual squelch threshold only when the squelch is on
/// and manual: the automatic squelch never uses that threshold, so Auto
/// leaves it (and the saved value) alone.
pub(super) fn auto_manages_squelch(squelch_on: bool, squelch_auto: bool) -> bool {
    squelch_on && !squelch_auto
}

/// Height of Auto's status box, in lines.
const AUTO_LINES: usize = 4;

#[cfg(test)]
mod tests {
    use super::*;
    use etere_dsp::Mode;

    fn snap() -> CtlSnap {
        CtlSnap { vfo: 145_500_000.0, mode: Mode::Nfm, bw: 12_500.0, sq_on: true, sq_db: -60.0, lna: 16, vga: 20, amp: false }
    }

    /// Auto touches the manual threshold only with the manual squelch on:
    /// in automatic mode `manage_squelch`, `set_auto_squelch` and the
    /// restore after a cancelled Auto all stop at this gate (and no
    /// `SqAuto` is created when Auto starts), so nothing is set or logged.
    #[test]
    fn automatic_squelch_is_left_alone() {
        assert!(auto_manages_squelch(true, false));
        assert!(!auto_manages_squelch(true, true));
        assert!(!auto_manages_squelch(false, false));
        assert!(!auto_manages_squelch(false, true));
    }

    #[test]
    fn only_the_channel_ends_autos_squelch() {
        let was = snap();
        assert_eq!(user_channel_change(&was, &was), None);
        // Gains, amplifier and the squelch itself are not the channel.
        let other = CtlSnap { lna: 24, vga: 10, amp: true, sq_db: -50.0, ..was };
        assert_eq!(user_channel_change(&was, &other), None);
        let retuned = CtlSnap { vfo: 145_512_500.0, ..was };
        assert_eq!(user_channel_change(&was, &retuned), Some("tuning changed by hand"));
        let mode = CtlSnap { mode: Mode::Am, bw: 10_000.0, ..was };
        assert_eq!(user_channel_change(&was, &mode), Some("mode changed by hand"));
        let width = CtlSnap { bw: 15_000.0, ..was };
        assert_eq!(user_channel_change(&was, &width), Some("width changed by hand"));
        // A favourite: frequency, mode and width at once -> the retune.
        let fav = CtlSnap { vfo: 433_500_000.0, mode: Mode::Am, bw: 10_000.0, ..was };
        assert_eq!(user_channel_change(&was, &fav), Some("tuning changed by hand"));
    }
}
