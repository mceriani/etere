//! The window: top bar (frequency, Avvia/Ferma, device), side panel
//! (controls), centre (spectrum + waterfall), status bar.

mod adsbpanel;
mod autoui;
pub(crate) mod basemap;
mod digipanel;
mod fmt;
mod freq;
mod dabpanel;
mod gsmpanel;
pub(crate) mod geo;
mod hfpanel;
mod keys;
pub mod script;
mod plot;
mod rdspanel;
mod recui;
mod right;
mod scan;
mod scanplot;
mod sondepanel;
mod meteorpanel;
mod faxpanel;
pub mod hfdlpanel;
pub mod lorapanel;
pub mod vorpanel;
mod sstvpanel;
mod side;
mod status;
mod theme;
mod trackmap;
mod waterfall;
mod watch;

use std::path::PathBuf;
use std::process::ExitCode;
use std::sync::atomic::{AtomicU8, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};

use eframe::egui::{self, Align, Layout, RichText};
use etere_dsp::Mode;

use crate::audio::AudioSink;
use crate::config::{self, Settings};
use crate::engine::{Command, Engine, EngineParams, Failure, RunState};
use crate::source::{SourceKind, SourceParams};
use crate::tuning::Tuning;

pub struct UiArgs {
    pub kind: SourceKind,
    /// File playback: the recording whose rate, centre and VFO the window
    /// starts on (not saved).
    pub recording: Option<crate::source::file::Recording>,
    /// `--amp-on` (simulator / recordings only, checked in `main`): as if
    /// the user ticked AMP before starting.
    pub amp_on: bool,
    pub screenshot: Option<PathBuf>,
    /// Seconds of reception before the screenshot.
    pub delay_s: f64,
    /// Start Auto / a scan as soon as reception runs (window modes).
    pub start_auto: bool,
    pub start_scan: Option<(f64, f64)>,
    /// Screenshot runs: after the first PNG, tune the n-th visible scan row
    /// and save a second one (`<file>_scelta.png`).
    pub scan_pick: Option<usize>,
    /// Screenshot runs: after the first PNG, press "Applica correzione" (if
    /// offered; the settings are not saved in screenshot runs) and save
    /// another one (`<file>_applicata.png`).
    pub scan_apply: bool,
    pub rate: Option<u32>,
    pub mode: Option<Mode>,
    pub vfo_hz: Option<u64>,
    pub autostart: bool,
    pub size: Option<[f32; 2]>,
    /// `--allow-amp` with the window: the amplifier option on for this run
    /// only (not saved).
    pub allow_amp: bool,
    /// Test runs: starting width (Hz), squelch threshold (on), gains.
    pub bw_hz: Option<f32>,
    pub squelch: Option<f32>,
    /// `--squelch auto`: squelch on, automatic, not saved.
    pub squelch_auto: bool,
    pub volume: Option<f32>,
    pub lna: Option<u8>,
    pub vga: Option<u8>,
    /// `--denoise`: noise reduction for this run (not saved).
    pub denoise: Option<Option<etere_dsp::DenoiseMethod>>,
    /// `--truth <overs.txt>`: ground truth of the recording's overs for the
    /// final report (times from the start of the recording).
    pub truth: Option<Vec<(f64, f64)>>,
    /// `--auto-after`: with `--auto` and `--iq-file`, Auto starts once the
    /// recording has played this many seconds.
    pub auto_after_s: f32,
    /// `--retune-after`: (seconds after Auto's press, Hz; 0 = "Ferma Auto"),
    /// done as the user's input.
    pub retune_after: Vec<(f32, f64)>,
    /// `--digital`: digital decoding for this run (not saved).
    pub digital: Option<crate::engine::digital::DigitalSetting>,
    /// `--right-tab`: screenshot runs, the right-hand panel's tab.
    pub right_tab: Option<u8>,
    /// `--watch` (screenshot runs): these channels are the favourites shown
    /// (never saved); `--watch-on`: Sorveglianza on once reception runs.
    pub watch: Vec<crate::engine::watch::WatchTarget>,
    pub watch_on: bool,
    /// `--keys` (screenshot runs): key presses and pointer actions injected
    /// once reception has run `keys_after_s` seconds, one every few frames;
    /// the screenshot waits for the last one.
    pub keys: Vec<script::ScriptStep>,
    pub keys_after_s: f32,
    /// Screenshot runs: the receiver position for the map (`--rx-pos`),
    /// the "Digitale" panel open or closed at the start (`--digital-panel`)
    /// and synthetic items (`--test-items`); never saved.
    pub rx_pos: Option<(f64, f64)>,
    /// `--cartina`: the base map forced on or off for this run (not saved).
    pub base_map: Option<bool>,
    pub digital_panel: Option<bool>,
    pub test_items: usize,
    /// `--export-dir`: where "Esporta" writes in automated runs.
    pub export_dir: Option<std::path::PathBuf>,
    /// `--adsb-pick`: the n-th row of the aircraft table is chosen.
    pub adsb_pick: Option<usize>,
    /// `--hfdl-pick`: the n-th row of the HFDL table is chosen.
    pub hfdl_pick: Option<usize>,
    /// `--lora-pick`: the n-th row of the LoRa tables is chosen.
    pub lora_pick: Option<usize>,
    /// `--dab-pick`: row n of the DAB+ station table is chosen (as a click).
    pub dab_pick: Option<usize>,
}

/// `--keys`: the scripted input of an automated run.
#[derive(Default)]
struct KeyScript {
    actions: std::collections::VecDeque<script::Action>,
    after_s: f32,
    /// Frames since the last injected action.
    frames: u32,
    running_since: Option<Instant>,
    wait_until: Option<Instant>,
    /// Steps done.
    pressed: usize,
}

/// Frames between two scripted actions.
const KEY_SCRIPT_GAP: u32 = 3;

/// Screenshot mode: 0 pending, 1 saved, 2 failed, 3/4 saved/failed and reported.
struct ScreenshotJob {
    path: PathBuf,
    delay: Duration,
    started: Option<Instant>,
    requested: bool,
    result: Arc<AtomicU8>,
    /// `--scan-pick`: the row to tune after the first PNG.
    pick: Option<usize>,
    /// `--scan-apply`: press "Applica correzione" after the first PNG.
    apply: bool,
}

/// Specified range of the HackRF One, as shown in the UI.
const RANGE_TEXT: &str = "1 MHz – 6 GHz";

/// Decision log: Auto's status line period while it runs, seconds.
const AUTO_STATUS_S: f64 = 5.0;

pub fn run(args: UiArgs) -> ExitCode {
    let automated = args.screenshot.is_some();
    // Automated runs use defaults and never touch the user's settings file;
    // command-line overrides are not saved either.
    // ETERE_SETTINGS_FILE (screenshot runs only): start from that settings
    // file instead of the defaults; it is read, never written.
    let mut settings = if automated {
        match test_run_env(automated, "ETERE_SETTINGS_FILE") {
            Some(p) => {
                let mut s = std::fs::read_to_string(&p).ok().and_then(|t| serde_json::from_str::<Settings>(&t).ok()).unwrap_or_default();
                s.sanitize();
                s
            }
            None => Settings::default(),
        }
    } else {
        config::load()
    };
    let persist = !automated
        && args.rate.is_none()
        && args.mode.is_none()
        && args.vfo_hz.is_none()
        && !args.allow_amp
        && !args.start_auto
        && args.start_scan.is_none()
        && args.size.is_none()
        && args.bw_hz.is_none()
        && args.squelch.is_none()
        && !args.squelch_auto
        && args.lna.is_none()
        && args.vga.is_none()
        && args.recording.is_none()
        && args.denoise.is_none()
        && args.digital.is_none()
        && !args.amp_on
        && crate::freqcorr::cli_override().is_none();
    if let Some([w, h]) = args.size {
        settings.window_w = w.max(config::MIN_WINDOW[0]);
        settings.window_h = h.max(config::MIN_WINDOW[1]);
    }
    if args.allow_amp {
        settings.amp_auto_allowed = true;
    }
    if let Some(v) = args.vfo_hz {
        settings.vfo_hz = v as f64;
    }
    if let Some(r) = args.rate {
        settings.sample_rate = r;
    }
    if let Some(m) = args.mode {
        settings.mode = config::mode_name(m).to_string();
    }
    if let Some(bw) = args.bw_hz {
        let i = config::mode_index(settings.mode());
        settings.bandwidths[i] = bw;
    }
    if let Some(sq) = args.squelch {
        settings.squelch_on = true;
        settings.squelch_db = sq;
        settings.squelch_auto = false;
    }
    if args.squelch_auto {
        settings.squelch_on = true;
        settings.squelch_auto = true;
    }
    if let Some(v) = args.volume {
        settings.volume = v;
    }
    if let Some(p) = crate::freqcorr::cli_override() {
        settings.freq_correction_ppm = p;
    }
    crate::freqcorr::set_ppm(settings.freq_correction_ppm);
    if let Some(d) = args.denoise {
        settings.denoise = config::denoise_key(d).to_string();
    }
    if let Some(d) = args.digital {
        settings.digital = d.key().to_string();
    }
    if let Some(l) = args.lna {
        settings.lna_db = l;
    }
    if let Some(v) = args.vga {
        settings.vga_db = v;
    }
    if let Some(r) = &args.recording {
        settings.sample_rate = r.rate;
        settings.center_hz = r.centre_hz as f64;
        settings.vfo_hz = args.vfo_hz.unwrap_or(r.default_vfo()) as f64;
        settings.bb_filter_hz = 0;
    }
    // Screenshot runs only: the right panel's width (ETERE_RIGHT_PANEL_W,
    // points), to check the narrowest layout. Never saved.
    if automated {
        if let Some(w) = std::env::var("ETERE_RIGHT_PANEL_W").ok().and_then(|v| v.parse::<f32>().ok()) {
            settings.right_panel_w = w.clamp(config::RIGHT_PANEL_MIN, config::RIGHT_PANEL_MAX);
        }
        match args.right_tab {
            Some(u8::MAX) => settings.right_panel_open = false,
            Some(t) => settings.right_tab = t,
            None => {}
        }
        if let Some((a, o)) = args.rx_pos {
            (settings.receiver_lat, settings.receiver_lon) = (Some(a), Some(o));
        }
        if let Some(open) = args.digital_panel {
            settings.digital_panel_open = open;
        }
        if let Some(on) = args.base_map {
            settings.base_map = on;
        }
    }
    crate::applog!(
        "finestra: sorgente {}, campionamento {} MS/s, VFO {:.6} MHz, modo {}, impostazioni {}",
        args.kind.label(),
        settings.sample_rate as f64 / 1e6,
        settings.vfo_hz / 1e6,
        settings.mode,
        if automated { "predefinite (prova automatica)" } else if persist { "salvate" } else { "non salvate (opzioni di prova)" }
    );
    let autostart = args.autostart || automated;
    let result = Arc::new(AtomicU8::new(0));
    let delay = Duration::from_secs_f64(args.delay_s);
    let job = args.screenshot.map(|path| ScreenshotJob { path, delay, started: None, requested: false, result: result.clone(), pick: args.scan_pick, apply: args.scan_apply });
    let pending = PendingStart { auto: args.start_auto, scan: args.start_scan, auto_after_s: args.auto_after_s };

    let mut wgpu_options = eframe::egui_wgpu::WgpuConfiguration::default();
    if let eframe::egui_wgpu::WgpuSetup::CreateNew(c) = &mut wgpu_options.wgpu_setup {
        // The drawing load is trivial: stay on the integrated GPU unless the
        // user overrides it with WGPU_POWER_PREF / WGPU_BACKEND.
        use eframe::wgpu;
        let user_pref = std::env::var_os("WGPU_POWER_PREF").is_some();
        let user_backend = std::env::var_os("WGPU_BACKEND").is_some();
        if !user_pref {
            c.power_preference = wgpu::PowerPreference::LowPower;
        }
        if !user_backend {
            // Vulkan when it is available (measured here: about half the
            // resident memory of DX12 for the same frames); otherwise DX12.
            // Initializing both backends costs ~50 MB more, so pick one.
            c.instance_descriptor.backends =
                if has_vulkan_adapter() { wgpu::Backends::VULKAN } else { wgpu::Backends::DX12 };
        }
        if !user_pref && !user_backend {
            // Integrated GPU first (the drawing load is trivial).
            c.native_adapter_selector = Some(Arc::new(|adapters, surface| {
                if std::env::var_os("ETERE_GPU_DEBUG").is_some() {
                    for a in adapters {
                        let i = a.get_info();
                        eprintln!("adapter: {:?} {:?} {}", i.backend, i.device_type, i.name);
                    }
                }
                adapters
                    .iter()
                    .filter(|a| surface.is_none_or(|s| a.is_surface_supported(s)))
                    .min_by_key(|a| {
                        let i = a.get_info();
                        (i.device_type != wgpu::DeviceType::IntegratedGpu, i.backend != wgpu::Backend::Vulkan)
                    })
                    .cloned()
                    .ok_or_else(|| "no compatible graphics card".to_string())
            }));
        }
        // Small GPU memory blocks: the drawing needs only a few MB.
        let base = c.device_descriptor.clone();
        c.device_descriptor = Arc::new(move |a| {
            let mut d = base(a);
            d.memory_hints = wgpu::MemoryHints::MemoryUsage;
            d
        });
    }
    let options = eframe::NativeOptions {
        viewport: egui::ViewportBuilder::default()
            .with_title("Etere")
            .with_app_id("etere")
            .with_inner_size([settings.window_w, settings.window_h])
            .with_min_inner_size(config::MIN_WINDOW),
        renderer: eframe::Renderer::Wgpu,
        wgpu_options,
        ..Default::default()
    };
    let (kind, amp_on) = (args.kind, args.amp_on);
    let truth = args.truth;
    let retune_after = args.retune_after;
    let (watch, watch_on) = (args.watch, args.watch_on);
    let test_items = args.test_items;
    let mut key_script = KeyScript { after_s: args.keys_after_s, ..Default::default() };
    for s in &args.keys {
        script::actions(s, &mut key_script.actions);
    }
    let export_dir = args.export_dir.clone();
    let adsb_pick = args.adsb_pick;
    let hfdl_pick = args.hfdl_pick;
    let lora_pick = args.lora_pick;
    let dab_pick = args.dab_pick;
    let r = eframe::run_native(
        "Etere",
        options,
        Box::new(move |cc| {
            let mut app = EtereApp::new(cc, settings, kind, amp_on, job, persist, false, pending);
            app.truth = truth;
            app.retune_after = retune_after;
            if automated && !watch.is_empty() {
                // Rate, gains and filter of this run (a recording's own rate):
                // recalling one in a test run must not change the source.
                let base = app.settings.clone();
                app.favorites.list = watch
                    .iter()
                    .map(|t| {
                        let mut s = Settings { vfo_hz: t.freq_hz, mode: config::mode_name(t.mode).to_string(), ..base.clone() };
                        s.bandwidths[config::mode_index(t.mode)] = t.bandwidth_hz;
                        let mut f = crate::favorites::Favorite::from_settings(t.name.clone(), &s, false);
                        f.watch_ignored = t.ignored;
                        f
                    })
                    .collect();
            }
            app.watch_ui.pending_on = watch_on;
            if automated {
                app.key_script = key_script;
                app.digi.export_dir = export_dir;
                app.adsb.pick = adsb_pick;
                app.hfdl.pick = hfdl_pick;
                app.lora.pick = lora_pick;
                app.dab.pick = dab_pick;
                if test_items > 0 {
                    app.digi.add_test_items(test_items);
                }
            }
            app.retune_from_start = !pending.auto;
            if autostart || pending.any() {
                app.start(&cc.egui_ctx);
            }
            Ok(Box::new(app))
        }),
    );
    if let Err(e) = r {
        eprintln!("etere: cannot open the window: {e}");
        return ExitCode::from(1);
    }
    match result.load(Ordering::Acquire) {
        0 if automated => ExitCode::from(1),
        2 | 4 => ExitCode::from(1),
        _ => ExitCode::SUCCESS,
    }
}

pub struct EtereApp {
    settings: Settings,
    persist: bool,
    tuning: Tuning,
    source_kind: SourceKind,
    engine: Option<Engine>,
    /// Engines asked to stop, waiting for their thread to finish.
    stopping: Vec<Engine>,
    failure: Option<Failure>,
    /// Last device description / warning reported by the engine.
    device_text: String,
    warning: Option<String>,
    amp: bool,
    plot: plot::Plot,
    readout: freq::FreqReadout,
    screenshot: Option<ScreenshotJob>,
    last_saved: Settings,
    last_save_check: Instant,
    favorites: crate::favorites::Favorites,
    right: right::RightState,
    auto: crate::autologic::AutoController,
    /// Last gain-search result, shown under the Auto status.
    /// Auto's gains: plain text and technical detail (hover).
    auto_gain_text: Option<(String, String)>,
    auto_amp_text: Option<String>,
    /// Auto's amplifier verdict already shown in the checkbox (see `poll_auto`).
    auto_amp_applied: Option<bool>,
    /// Width figures for the Auto box's hover text.
    auto_width_note: Option<String>,
    /// The second centring correction, for the hover text.
    auto_centre_note: Option<String>,
    /// Test runs (`--truth`): the overs of the recording.
    truth: Option<Vec<(f64, f64)>>,
    auto_started_at: Option<Instant>,
    /// File position (s) when Auto started, and (time, file position) when
    /// the result was applied, the search first visited, the search ended.
    auto_start_pos: f32,
    auto_result_pos: f32,
    auto_search_at: Option<(Instant, f32)>,
    auto_end_at: Option<(Instant, f32)>,
    /// Auto: when the classification was applied, and whether the gain
    /// search was started after it.
    auto_result_at: Option<Instant>,
    auto_search_sent: bool,
    /// Auto manages the squelch threshold (see `manage_squelch`).
    sq_auto: Option<autoui::SqAuto>,
    /// Auto cancelled this frame: its threshold comes back at the end of the
    /// frame only if the user's input left the channel as it was.
    sq_restore: Option<autoui::SqAuto>,
    /// `--retune-after` actions still to do.
    retune_after: Vec<(f32, f64)>,
    /// Follows the measured listening width after Auto / "listen".
    width_follow: crate::autologic::WidthFollower,
    sat: status::SatIndicator,
    ctx: egui::Context,
    scan: scan::ScanUi,
    /// Auto / scan requested on the command line, started once running.
    pending: PendingStart,
    /// Tuning steps from the arrow keys, collected before the frame.
    key_steps: i64,
    /// List move from Up / Down / PageUp / PageDown / Home / End, collected
    /// before the frame (the last one of the frame).
    key_row: Option<keys::RowMove>,
    /// The list moved through last (click or keys): the target of the
    /// keys when the right panel shows neither list.
    last_list: right::ListKind,
    key_script: KeyScript,
    /// The "Digitale" panel under the waterfall (see `digipanel`).
    digi: digipanel::DigiPanel,
    /// Aircraft (ADS-B) in the same panel (see `adsbpanel`).
    adsb: adsbpanel::AdsbUi,
    /// GSM cell information in the same panel (see `gsmpanel`).
    gsm: gsmpanel::GsmUi,
    /// DAB+ stations in the same panel (see `dabpanel`).
    dab: dabpanel::DabUi,
    /// The FM station's own data in the same panel (see `rdspanel`).
    rds: rdspanel::RdsUi,
    sonde: sondepanel::SondeUi,
    /// FT8, telegraphy, teleprinter in the same panel (see `hfpanel`).
    hf: hfpanel::HfUi,
    sstv: sstvpanel::SstvUi,
    fax: faxpanel::FaxUi,
    hfdl: hfdlpanel::HfdlUi,
    lora: lorapanel::LoraUi,
    vor: vorpanel::VorUi,
    meteor: meteorpanel::MeteorUi,
    /// "Cartina" under the radar-style maps (reader created on first use).
    basemap: basemap::BaseMap,
    /// `--retune-after` without `--auto`: times count from the start of
    /// reception (`rx_running_since`).
    retune_from_start: bool,
    rx_running_since: Option<Instant>,
    /// Shown near AMP after recalling a favourite saved with the amp on.
    amp_reminder: bool,
    /// Screenshot mode: no settings or favourites are read or written.
    automated: bool,
    /// Screenshot mode: every tuning (position in the recording, s; VFO,
    /// Hz), for the summary.
    tune_log: Vec<(f32, f64)>,
    /// AMP was switched on by `--amp-on` (test runs): it goes off if the
    /// source is changed to the board.
    amp_test: bool,
    /// Decision log: the controls as they were before the user's input of
    /// this frame, the rate limit of the user's changes, Auto's last logged
    /// view and the last periodic status line.
    ctl_snap: CtlSnap,
    log_throttle: crate::applog::Throttle,
    auto_log_key: (u8, u8),
    auto_status_at: Instant,
    /// Audio recording and playback (see `recui`).
    rec: recui::RecUi,
    watch_ui: watch::WatchUi,
}

/// The controls whose changes by the user are logged.
#[derive(Clone, Copy, PartialEq)]
struct CtlSnap {
    vfo: f64,
    mode: Mode,
    bw: f32,
    sq_on: bool,
    sq_db: f32,
    lna: u8,
    vga: u8,
    amp: bool,
}

/// Example favourites shown in screenshot mode (the user's file is not read).
fn demo_favorites() -> crate::favorites::Favorites {
    use crate::favorites::Favorite;
    let base = Settings::default();
    let mk = |name: &str, vfo: f64, mode: &str, step: f64, amp: bool| {
        let mut s = base.clone();
        s.vfo_hz = vfo;
        s.mode = mode.into();
        s.step_hz = step;
        Favorite::from_settings(name.into(), &s, amp)
    };
    crate::favorites::Favorites {
        list: vec![
            mk("Example: FM station", 100_000_000.0, "WFM", 100_000.0, false),
            mk("Example: NFM city repeater", 99_550_000.0, "NFM", 12_500.0, false),
            mk(
                "Example with a very long name: airport, control tower and approach",
                118_008_333.333_333_33,
                "AM",
                config::STEP_8_33,
                true,
            ),
        ],
    }
}

#[derive(Clone, Copy, Default)]
struct PendingStart {
    auto: bool,
    scan: Option<(f64, f64)>,
    auto_after_s: f32,
}

impl PendingStart {
    fn any(&self) -> bool {
        self.auto || self.scan.is_some()
    }
}

/// `--keys`: the script of an automated run (see `script`).
pub fn parse_keys(s: &str) -> Result<Vec<script::ScriptStep>, String> {
    script::parse_script(s)
}

pub fn fmt_hz_short(hz: f64) -> String {
    fmt::hz_short(hz)
}

/// Formats Hz as MHz with Italian decimal comma (used outside the UI module).
pub fn fmt_mhz_auto(hz: f64) -> String {
    fmt::mhz_auto(hz)
}

impl EtereApp {
    #[allow(clippy::too_many_arguments)]
    fn new(
        cc: &eframe::CreationContext<'_>,
        settings: Settings,
        source_kind: SourceKind,
        amp_on: bool,
        screenshot: Option<ScreenshotJob>,
        persist: bool,
        autostart: bool,
        pending: PendingStart,
    ) -> EtereApp {
        theme::setup(&cc.egui_ctx);
        // Screenshot runs never read or write the user's favourites.
        let automated = screenshot.is_some();
        let tuning = Tuning { vfo: settings.vfo_hz, center: settings.center_hz };
        let mut app = EtereApp {
            plot: plot::Plot::new(settings.vfo_hz, settings.view_span_hz),
            last_saved: settings.clone(),
            settings,
            persist,
            tuning,
            source_kind,
            engine: None,
            stopping: Vec::new(),
            failure: None,
            device_text: String::new(),
            warning: None,
            // Never with the board (refused in `main`).
            amp: amp_on && source_kind != SourceKind::HackRf,
            readout: freq::FreqReadout::default(),
            screenshot,
            last_save_check: Instant::now(),
            favorites: if automated { demo_favorites() } else { crate::favorites::load() },
            right: right::RightState::default(),
            key_steps: 0,
            key_row: None,
            last_list: right::ListKind::default(),
            key_script: KeyScript::default(),
            digi: Default::default(),
            adsb: Default::default(),
            gsm: Default::default(),
            dab: Default::default(),
            rds: Default::default(),
            sonde: Default::default(),
            hf: Default::default(),
            sstv: Default::default(),
            fax: Default::default(),
            hfdl: Default::default(),
            lora: Default::default(),
            vor: Default::default(),
            meteor: Default::default(),
            basemap: Default::default(),
            retune_from_start: false,
            rx_running_since: None,
            amp_reminder: false,
            auto: Default::default(),
            auto_gain_text: None,
            auto_amp_text: None,
            auto_amp_applied: None,
            auto_width_note: None,
            auto_centre_note: None,
            truth: None,
            auto_started_at: None,
            auto_start_pos: f32::NAN,
            auto_result_pos: f32::NAN,
            auto_search_at: None,
            auto_end_at: None,
            auto_result_at: None,
            auto_search_sent: false,
            sq_auto: None,
            sq_restore: None,
            retune_after: Vec::new(),
            width_follow: crate::autologic::WidthFollower::idle(),
            sat: Default::default(),
            ctx: cc.egui_ctx.clone(),
            scan: Default::default(),
            pending,
            automated,
            tune_log: Vec::new(),
            amp_test: amp_on && source_kind != SourceKind::HackRf,
            ctl_snap: CtlSnap { vfo: 0.0, mode: Mode::Nfm, bw: 0.0, sq_on: false, sq_db: 0.0, lna: 0, vga: 0, amp: false },
            log_throttle: Default::default(),
            auto_log_key: (0, 0),
            auto_status_at: Instant::now(),
            rec: Default::default(),
            watch_ui: Default::default(),
        };
        app.enforce_rate_for_source();
        app.fix_tuning();
        app.ctl_snap = app.controls();
        app.plot.clamp_view(app.tuning.center, app.rate());
        if autostart {
            app.start(&cc.egui_ctx);
        }
        app
    }

    fn rate(&self) -> f64 {
        self.settings.sample_rate as f64
    }

    fn mode(&self) -> Mode {
        self.settings.mode()
    }

    /// Half the channel width as seen by the tuning logic.
    fn half_bw(&self) -> f64 {
        let bw = self.settings.bandwidth() as f64;
        match self.mode() {
            Mode::Usb | Mode::Lsb => bw,
            _ => bw / 2.0,
        }
    }

    fn running(&self) -> bool {
        self.engine.is_some()
    }

    fn send(&self, c: Command) {
        if let Some(e) = &self.engine {
            e.send(c);
        }
    }

    fn denoise(&self) -> Option<etere_dsp::DenoiseMethod> {
        config::denoise_method(&self.settings.denoise).flatten()
    }

    fn volume_gain(&self) -> f32 {
        self.settings.volume * self.settings.volume
    }

    fn squelch(&self) -> Option<f32> {
        self.settings.squelch_on.then_some(self.settings.squelch_db)
    }

    /// The level threshold to mark on the level bar and the spectrum: the
    /// automatic one once measured (none in NFM, where the automatic
    /// squelch listens to the noise), else the manual one.
    fn squelch_mark(&self) -> Option<f32> {
        if !self.settings.squelch_auto {
            return self.squelch();
        }
        if !self.settings.squelch_on || self.mode() == Mode::Nfm {
            return None;
        }
        self.engine.as_ref().map(|e| e.shared.stats.squelch_auto_dbfs.get()).filter(|t| t.is_finite())
    }

    /// Makes sure the centre suits the VFO; pushes changes to the engine.
    fn fix_tuning(&mut self) {
        let moved = self.place_vfo(self.tuning.vfo);
        self.after_tuning(moved);
    }

    /// Moves the VFO by the tuning rules; returns true if the centre moved.
    /// Recordings: the centre is always a recorded one (the nearest that
    /// covers the VFO), the VFO is clamped inside its band.
    fn place_vfo(&mut self, hz: f64) -> bool {
        let (rate, half) = (self.rate(), self.half_bw());
        match crate::source::file::catalog().filter(|_| self.source_kind == SourceKind::File) {
            Some(c) => self.tuning.set_vfo_fixed(hz, rate, half, &c.centres_at(self.settings.sample_rate)),
            None => self.tuning.set_vfo(hz, rate, half),
        }
    }

    fn tune(&mut self, hz: f64) {
        let moved = self.place_vfo(hz);
        self.after_tuning(moved);
        self.plot.ensure_visible(self.tuning.vfo, self.tuning.center, self.rate());
    }

    /// Arrow keys: `steps` tuning steps on the step grid. The view scrolls
    /// along with the VFO; the hardware moves only by the tuning rules.
    fn tune_steps(&mut self, steps: i64) {
        let f = crate::tuning::step_from(self.tuning.vfo, self.settings.step_hz, steps);
        let moved = self.place_vfo(f);
        self.after_tuning(moved);
        self.plot.follow(self.tuning.vfo, self.tuning.center, self.rate());
    }

    /// The real board is not used below 8 MS/s (aliasing through the 1.75 MHz
    /// minimum analog filter); the simulator may keep the low rates.
    /// Recordings: only the recorded rates.
    fn enforce_rate_for_source(&mut self) {
        if self.source_kind == SourceKind::HackRf && self.settings.sample_rate < config::HW_MIN_RATE {
            self.set_sample_rate(config::HW_MIN_RATE);
        }
        if self.source_kind == SourceKind::File {
            if let Some(c) = crate::source::file::catalog() {
                if !c.has_rate(self.settings.sample_rate) {
                    let r = c.pick(Some(self.tuning.vfo));
                    self.tuning.center = r.centre_hz as f64;
                    self.set_sample_rate(r.rate);
                }
                self.fix_tuning();
            }
        }
    }

    fn rate_choices(&self) -> &'static [u32] {
        match self.source_kind {
            SourceKind::HackRf => &config::HW_SAMPLE_RATES,
            SourceKind::Simulator => &config::SAMPLE_RATES,
            SourceKind::File => crate::source::file::catalog().map_or(&[], |c| c.rates.as_slice()),
        }
    }

    /// Sample-rate change (side panel and favourites): one safe path.
    fn set_sample_rate(&mut self, rate: u32) {
        if rate == self.settings.sample_rate {
            return;
        }
        self.settings.sample_rate = rate;
        self.send(Command::Rate(rate));
        let f = config::sanitize_filter(self.settings.bb_filter_hz, rate);
        if f != self.settings.bb_filter_hz {
            self.settings.bb_filter_hz = f;
        }
        // The source re-applies a still-valid manual filter after the rate
        // change; send it anyway so both sides agree.
        self.send(Command::BasebandFilter(self.settings.bb_filter_hz));
        self.plot.clear();
        self.fix_tuning();
        self.plot.ensure_visible(self.tuning.vfo, self.tuning.center, self.rate());
    }

    fn set_filter(&mut self, hz: u32) {
        let hz = config::sanitize_filter(hz, self.settings.sample_rate);
        if hz != self.settings.bb_filter_hz {
            self.settings.bb_filter_hz = hz;
            self.send(Command::BasebandFilter(hz));
        }
    }

    fn set_mode(&mut self, m: Mode) {
        if m != self.mode() {
            self.settings.mode = config::mode_name(m).to_string();
            self.send(Command::Mode(m, self.settings.bandwidth()));
            self.fix_tuning();
        }
    }

    /// Recalls a favourite. AMP is not part of it and is left untouched.
    fn recall(&mut self, f: &crate::favorites::Favorite) {
        crate::applog!("preferito richiamato: «{}» ({:.0} Hz, {})", f.name, f.vfo_hz, f.mode);
        let m = config::mode_from_name(&f.mode).unwrap_or(Mode::Nfm);
        self.settings.bandwidths[config::mode_index(m)] = f.bandwidth_hz;
        if m != self.mode() {
            self.set_mode(m);
        } else {
            self.send(Command::Bandwidth(f.bandwidth_hz));
        }
        self.settings.squelch_on = f.squelch_on;
        self.settings.squelch_db = f.squelch_db;
        self.send(Command::Squelch(self.squelch()));
        if f.lna_db != self.settings.lna_db {
            self.settings.lna_db = f.lna_db;
            self.send(Command::Lna(f.lna_db));
        }
        if f.vga_db != self.settings.vga_db {
            self.settings.vga_db = f.vga_db;
            self.send(Command::Vga(f.vga_db));
        }
        self.settings.step_hz = f.step_hz;
        let rate = if self.rate_choices().contains(&f.sample_rate) { f.sample_rate } else { config::HW_MIN_RATE };
        self.set_sample_rate(rate);
        self.set_filter(f.bb_filter_hz);
        self.tune(f.vfo_hz);
        // AMP is never switched on here; only a reminder.
        self.amp_reminder = f.amp_was_on && !self.amp;
    }

    fn after_tuning(&mut self, center_moved: bool) {
        if center_moved {
            self.send(Command::Center(self.tuning.center as u64));
            self.plot.clamp_view(self.tuning.center, self.rate());
        }
        self.send(Command::Offset(self.tuning.offset()));
        self.settings.vfo_hz = self.tuning.vfo;
        self.settings.center_hz = self.tuning.center;
    }

    fn start(&mut self, ctx: &egui::Context) {
        if self.engine.is_some() {
            return;
        }
        self.failure = None;
        self.warning = None;
        self.enforce_rate_for_source();
        let s = &self.settings;
        let params = EngineParams {
            kind: self.source_kind,
            source: SourceParams {
                center_hz: self.tuning.center as u64,
                rate: s.sample_rate,
                lna_db: s.lna_db,
                vga_db: s.vga_db,
                amp: self.amp,
                bb_filter_hz: s.bb_filter_hz,
            },
            offset: self.tuning.offset(),
            mode: s.mode(),
            bandwidth: s.bandwidth(),
            squelch: self.squelch(),
            fft_size: s.fft_size,
            fps: s.fps,
            volume: self.volume_gain(),
            digital: s.digital(),
            first: [
                Some(Command::SquelchAuto(self.settings.squelch_auto)),
                Some(Command::Denoise(self.denoise())),
                Some(Command::FmAudio(self.settings.nfm_deemphasis, self.settings.fm_declick)),
                None,
                None,
                None,
            ],
        };
        let c = ctx.clone();
        let repaint: crate::engine::RepaintFn = Arc::new(move || c.request_repaint());
        let e = Engine::start(params, AudioSink::Device, Some(repaint));
        #[cfg(feature = "tetra-voice")]
        e.shared.digital.tetra.slot_choice.store(self.settings.tetra_slot, Ordering::Relaxed);
        if self.automated {
            // Test runs: where the decoded voice starts and stops.
            *e.shared.voice_log.lock().unwrap_or_else(|p| p.into_inner()) = Some(Vec::new());
        }
        self.digi.on_engine_start();
        if let Some(overs) = &self.truth {
            *e.shared.truth.lock().unwrap_or_else(|p| p.into_inner()) = Some(crate::engine::Truth { overs: overs.clone(), ..Default::default() });
        }
        self.engine = Some(e);
    }

    /// Now, and the position in the recording (NaN with other sources).
    fn auto_moment(&self) -> (Instant, f32) {
        (Instant::now(), self.file_pos())
    }

    fn file_pos(&self) -> f32 {
        match (&self.engine, self.source_kind) {
            (Some(e), SourceKind::File) => e.shared.stats.file_pos_s.get(),
            _ => f32::NAN,
        }
    }

    fn start_engine_now(&mut self) {
        let c = self.ctx.clone();
        self.start(&c);
    }

    fn stop(&mut self) {
        self.auto.abort("reception stopped");
        self.scan.on_engine_stopped();
        if let Some(e) = self.engine.take() {
            e.request_stop();
            self.stopping.push(e);
        }
        self.save_settings();
    }

    /// Reads the engine state; handles failures and finished stops.
    fn poll_engine(&mut self, ctx: &egui::Context) {
        self.stopping.retain(|e| !e.is_finished());
        if let Some(e) = &self.engine {
            let st = e.shared.status();
            self.device_text = st.description.clone();
            self.warning = st.warning.clone();
            if st.state == RunState::Failed || st.state == RunState::Stopped {
                self.failure = st.failure;
                if let Some(e) = self.engine.take() {
                    self.stopping.push(e);
                }
                self.amp = false;
                self.auto.abort("reception stopped");
                self.scan.on_engine_stopped();
            }
        }
        if let Some(e) = &self.engine {
            let s = &self.settings;
            self.plot.take_frame(ctx, &e.shared, s.averaging, s.db_min, s.db_max);
            let (seq, clip, peak) = (
                e.shared.stats.adc_seq.load(Ordering::Relaxed),
                e.shared.stats.adc_clip_fraction.get(),
                e.shared.stats.adc_peak_dbfs.get(),
            );
            self.sat.update(seq, clip, peak, ctx.input(|i| i.time));
        }
        self.poll_auto();
        self.manage_squelch();
        self.poll_width();
        self.poll_scan();
        self.poll_recording(ctx);
        self.poll_watch();
        self.sync_tetra_slot();
        if self.automated && self.tune_log.last().is_none_or(|l| l.1 != self.tuning.vfo) {
            let at = self.file_pos();
            self.tune_log.push((at, self.tuning.vfo));
        }
        // Waiting for a thread to start or stop: poll a little, otherwise
        // repaints come only from new spectrum frames or user input.
        let starting = self.engine.as_ref().is_some_and(|e| e.shared.state() == RunState::Starting);
        if starting || !self.stopping.is_empty() {
            ctx.request_repaint_after(Duration::from_millis(50));
        }
    }

    /// Source chosen in the side panel or the failure dialog. An amplifier
    /// switched on by `--amp-on` never reaches the board.
    fn set_source_kind(&mut self, kind: SourceKind) {
        if kind == self.source_kind {
            return;
        }
        self.source_kind = kind;
        if kind == SourceKind::HackRf && self.amp_test {
            self.amp_test = false;
            self.amp = false;
        }
        crate::applog!("sorgente scelta: {}", kind.label());
        self.enforce_rate_for_source();
    }

    fn controls(&self) -> CtlSnap {
        CtlSnap {
            vfo: self.tuning.vfo,
            mode: self.mode(),
            bw: self.settings.bandwidth(),
            sq_on: self.settings.squelch_on,
            sq_db: self.settings.squelch_db,
            lna: self.settings.lna_db,
            vga: self.settings.vga_db,
            amp: self.amp,
        }
    }

    /// Decision log: what the user changed in this frame's input (compared
    /// with the snapshot taken after the engine's and Auto's updates),
    /// one line per control and second at most, the final value always.
    fn log_user_changes(&mut self) {
        let now = self.controls();
        let was = std::mem::replace(&mut self.ctl_snap, now);
        self.settle_auto_squelch(&was, &now);
        if now == was {
            self.log_throttle.poll();
            return;
        }
        let t = &mut self.log_throttle;
        if now.vfo != was.vfo {
            t.note("vfo", format!("user: VFO {:.0} Hz (centre {:.0} Hz)", now.vfo, self.tuning.center));
        }
        if now.mode != was.mode {
            t.note("mode", format!("user: mode {}", config::mode_name(now.mode)));
        }
        if now.bw != was.bw && now.mode == was.mode {
            t.note("width", format!("user: width {:.0} Hz", now.bw));
        }
        if now.sq_on != was.sq_on || now.sq_db != was.sq_db {
            t.note("squelch", format!("user: squelch {} at {:.0} dBFS", if now.sq_on { "on" } else { "off" }, now.sq_db));
        }
        if now.lna != was.lna {
            t.note("lna", format!("user: LNA {} dB", now.lna));
        }
        if now.vga != was.vga {
            t.note("vga", format!("user: VGA {} dB", now.vga));
        }
        if now.amp != was.amp {
            t.note("amp", format!("user: amplifier {}", if now.amp { "on" } else { "off" }));
        }
        t.poll();
    }

    /// Decision log: every change of Auto's view, and while Auto runs a
    /// status line every `AUTO_STATUS_S`.
    fn log_auto(&mut self) {
        use crate::autologic::AutoView;
        let flag = |s: &Option<(usize, usize, bool)>| match s {
            None => 0,
            Some((_, _, false)) => 1,
            Some((_, _, true)) => 2,
        };
        let key = match &self.auto.view {
            AutoView::Idle => (0, 0),
            AutoView::Gains { search, .. } => (1, flag(search)),
            AutoView::Waiting => (2, 0),
            AutoView::Collecting { .. } => (3, 0),
            AutoView::Searching { search, .. } => (4, flag(search)),
            AutoView::Finished { .. } => (5, 0),
            AutoView::Cancelled { .. } => (6, 0),
            AutoView::Failed { .. } => (7, 0),
        };
        if key != self.auto_log_key {
            let prev = self.auto_log_key;
            self.auto_log_key = key;
            let one = |t: &str| t.replace('\n', " | ");
            let s = &self.settings;
            let line = match &self.auto.view {
                AutoView::Idle => None,
                AutoView::Gains { step, search } => Some(format!("Auto: {}", one(&crate::autologic::search_status(*step, *search)))),
                AutoView::Waiting => Some(format!("Auto: waiting for a signal (meanwhile {})", config::mode_name(self.mode()))),
                AutoView::Collecting { .. } => Some("Auto: signal present, collecting for the classification".into()),
                AutoView::Searching { text, search } => Some(if prev.0 != 4 {
                    format!(
                        "Auto: result «{}» applied: VFO {:.0} Hz, mode {}, width {:.0} Hz, squelch {}",
                        one(text),
                        self.tuning.vfo,
                        config::mode_name(self.mode()),
                        s.bandwidth(),
                        squelch_text(s)
                    )
                } else {
                    format!("Auto: {}", crate::autologic::search_line(*search))
                }),
                AutoView::Finished { text } => Some(format!(
                    "Auto: search finished: «{}»; LNA {} VGA {} AMP {}, squelch {}",
                    one(text),
                    s.lna_db,
                    s.vga_db,
                    if self.amp { "on" } else { "off" },
                    squelch_text(s)
                )),
                AutoView::Cancelled { text } => Some(format!("Auto cancelled: {}", one(text))),
                AutoView::Failed { text } => Some(format!("Auto failed: {}", one(text))),
            };
            if let Some(l) = line {
                crate::applog!("{l}");
            }
        }
        if self.auto.running() && self.auto_status_at.elapsed().as_secs_f64() >= AUTO_STATUS_S {
            self.auto_status_at = Instant::now();
            if let Some(e) = &self.engine {
                let st = &e.shared.stats;
                let search = match &self.auto.view {
                    AutoView::Gains { search: Some((d, t, w)), .. } | AutoView::Searching { search: Some((d, t, w)), .. } => {
                        format!(", search {d} of {t}{}", if *w { " (waits for a transmission)" } else { "" })
                    }
                    _ => String::new(),
                };
                crate::applog!(
                    "Auto in corso ({}): S/R {:.1} dB, livello canale {:.1} dBFS, squelch {} a {:.0} dBFS, {}{search}",
                    match &self.auto.view {
                        AutoView::Gains { .. } => "guadagni",
                        AutoView::Waiting => "attesa",
                        AutoView::Collecting { .. } => "raccolta",
                        AutoView::Searching { .. } => "ricerca dei guadagni",
                        _ => "-",
                    },
                    st.snr_db.get(),
                    st.level_dbfs.get(),
                    if self.settings.squelch_on { "attivo" } else { "spento" },
                    self.settings.squelch_db,
                    if st.squelch_open.load(Ordering::Relaxed) { "aperto" } else { "chiuso" }
                );
            }
        }
    }

    /// The TETRA timeslot chosen in the Digitale tab (the engine's atomic is
    /// written by the tab) goes into the settings, saved with them.
    fn sync_tetra_slot(&mut self) {
        #[cfg(feature = "tetra-voice")]
        if let Some(e) = &self.engine {
            let v = e.shared.digital.tetra.slot_choice.load(Ordering::Relaxed);
            if v != self.settings.tetra_slot && v <= 4 {
                self.settings.tetra_slot = v;
            }
        }
    }

    fn save_settings(&mut self) {
        if self.persist && self.settings != self.last_saved {
            config::save(&self.settings);
            self.last_saved = self.settings.clone();
        }
    }

    fn top_bar(&mut self, ui: &mut egui::Ui) {
        ui.horizontal(|ui| {
            ui.add_space(4.0);
            ui.label(RichText::new("Etere").size(20.0).strong().color(theme::ACCENT));
            ui.add_space(12.0);
            let out_of_range = !crate::tuning::in_device_range(self.tuning.vfo);
            if let Some(f) = self.readout.show(ui, self.tuning.vfo, out_of_range) {
                self.cancel_auto("tuning changed by hand");
                self.tune(f);
            }
            self.range_warning(ui);
            ui.add_space(8.0);
            ui.vertical(|ui| {
                ui.add_space(2.0);
                let (follow, second) = self.header_lines();
                ui.horizontal(|ui| {
                    ui.label(RichText::new(config::mode_name(self.mode())).strong().size(15.0));
                    if let Some(f) = follow {
                        ui.label(RichText::new(f).size(13.0).color(theme::ACCENT))
                            .on_hover_text("The receiver is following the signal's frequency shift (satellite pass); the dial stays on the nominal frequency");
                    }
                });
                ui.label(RichText::new(second).size(12.0).weak());
            });
            ui.add_space(16.0);
            let running = self.running();
            let (text, fill) = if running {
                ("Stop reception", egui::Color32::from_rgb(120, 40, 40))
            } else {
                ("Start reception", egui::Color32::from_rgb(30, 100, 60))
            };
            let busy = !running && !self.stopping.is_empty();
            let btn = egui::Button::new(RichText::new(text).size(16.0).strong())
                .fill(fill)
                .min_size(egui::vec2(170.0, 34.0));
            if ui.add_enabled(!busy, btn).clicked() {
                if running {
                    self.stop();
                } else {
                    self.start(ui.ctx());
                }
            }
            self.rds_line(ui);
            ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                ui.add_space(4.0);
                let open = self.settings.right_panel_open;
                if ui
                    .selectable_label(open, RichText::new("Favourites / Scan").size(14.0))
                    .on_hover_text("Show or hide the right panel")
                    .clicked()
                {
                    self.settings.right_panel_open = !open;
                }
                ui.add_space(10.0);
                let (txt, color) = self.device_status();
                // Never over the start/stop button: the longest form of the
                // status that fits in the room left (parts dropped from the
                // end at " · "), the full text on hover.
                let room = ui.available_width() - 12.0;
                let font = egui::TextStyle::Body.resolve(ui.style());
                let fits = |s: &str| ui.painter().layout_no_wrap(s.to_string(), font.clone(), color).size().x <= room;
                let mut shown = txt.clone();
                while !fits(&shown) {
                    match shown.rfind(" · ") {
                        Some(i) => shown.truncate(i),
                        None => {
                            shown.clear();
                            break;
                        }
                    }
                }
                if !shown.is_empty() {
                    ui.label(RichText::new(shown).color(color)).on_hover_text(txt);
                }
            });
        });
    }

    /// RDS of the station (WFM, while the decoder is synchronised): one line
    /// in the room after the start button, at most half of it, truncated;
    /// PI and block count on hover. Nothing at all otherwise.
    fn rds_line(&self, ui: &mut egui::Ui) {
        if self.mode() != Mode::Wfm || !self.running() {
            return;
        }
        let Some(r) = self.rds.state() else { return };
        let ps = r.ps.as_deref().map(str::trim).unwrap_or_default();
        if !r.synced || (ps.is_empty() && r.text.is_empty()) {
            return;
        }
        let text = match (ps.is_empty(), r.text.is_empty()) {
            (false, false) => format!("RDS  {ps}  -  {}", r.text),
            (false, true) => format!("RDS  {ps}"),
            _ => format!("RDS  -  {}", r.text),
        };
        let mut hover = match r.pi {
            Some(pi) => format!("RDS · PI code {pi:04X}"),
            None => "RDS".to_string(),
        };
        hover.push_str(&format!(" · valid blocks {} of {}", r.good_blocks, r.total_blocks));
        if !r.text.is_empty() {
            hover.push_str(&format!("
{}", r.text));
        }
        ui.add_space(14.0);
        let room = (ui.available_width() * 0.5).max(0.0);
        ui.scope(|ui| {
            ui.set_max_width(room);
            ui.add(egui::Label::new(RichText::new(text).size(14.0).color(theme::ACCENT)).truncate()).on_hover_text(hover);
        });
    }

    /// Warning shown next to the readout when the VFO is outside 1 MHz - 6 GHz.
    fn range_warning(&self, ui: &mut egui::Ui) {
        if crate::tuning::in_device_range(self.tuning.vfo) {
            return;
        }
        ui.vertical(|ui| {
            ui.add_space(2.0);
            ui.label(RichText::new("Out of range").strong().color(theme::WARN));
            ui.label(RichText::new(format!("the HackRF covers {RANGE_TEXT}")).size(11.5).color(theme::WARN));
        })
        .response
        .on_hover_text(
            "The frequency set is outside the declared range of the HackRF One: \
             reception may be very weak or absent.",
        );
    }

    fn device_status(&self) -> (String, egui::Color32) {
        if let Some(e) = &self.engine {
            match e.shared.state() {
                RunState::Starting => return ("Starting…".into(), theme::WARN),
                RunState::Running => {
                    let range = match self.source_kind {
                        SourceKind::HackRf => format!(" · {RANGE_TEXT}"),
                        SourceKind::File => format!(" · centre {}", fmt::mhz_auto(self.tuning.center)),
                        SourceKind::Simulator => String::new(),
                    };
                    return (format!("Receiving · {}{range}", self.device_text), theme::OK);
                }
                _ => {}
            }
        }
        if !self.stopping.is_empty() {
            return ("Stopping…".into(), theme::WARN);
        }
        match (&self.failure, self.source_kind) {
            (Some(Failure::NotFound), _) => ("No HackRF connected".into(), theme::ERROR),
            (Some(_), _) => ("Source error".into(), theme::ERROR),
            (None, SourceKind::Simulator) => ("Stopped · simulation".into(), theme::AXIS_TEXT),
            (None, SourceKind::File) => (
                format!("Stopped · Recording: {}", crate::source::file::catalog().map_or("", |c| c.name.as_str())),
                theme::AXIS_TEXT,
            ),
            (None, SourceKind::HackRf) => (format!("Stopped · HackRF One · {RANGE_TEXT}"), theme::AXIS_TEXT),
        }
    }

    fn failure_dialog(&mut self, ctx: &egui::Context) {
        let Some(f) = self.failure.clone() else { return };
        if self.screenshot.is_some() {
            return;
        }
        let modal = egui::Modal::new(egui::Id::unique("etere-failure")).show(ctx, |ui| {
            ui.set_max_width(420.0);
            let title = match f {
                Failure::NotFound => "HackRF not found",
                Failure::Busy(_) => "HackRF not available",
                Failure::Lost(_) => "Reception interrupted",
                Failure::Other(_) => "Error",
            };
            ui.heading(title);
            ui.add_space(6.0);
            ui.label(f.message());
            ui.add_space(10.0);
            ui.horizontal(|ui| {
                if self.source_kind == SourceKind::HackRf && ui.button("Retry").clicked() {
                    self.failure = None;
                    self.start(ui.ctx());
                }
                if ui.button("Use the simulation").clicked() {
                    self.failure = None;
                    self.set_source_kind(SourceKind::Simulator);
                    self.start(ui.ctx());
                }
                if ui.button("Close").clicked() {
                    self.failure = None;
                }
            });
        });
        if modal.should_close() {
            self.failure = None;
        }
    }

    /// Starts Auto / scan requested on the command line once reception runs.
    fn start_pending(&mut self) {
        if !self.pending.any() || !self.engine.as_ref().is_some_and(|e| e.shared.state() == RunState::Running) {
            return;
        }
        if self.pending.auto && self.pending.auto_after_s > 0.0 && (self.file_pos().is_nan() || self.file_pos() < self.pending.auto_after_s) {
            return;
        }
        let p = std::mem::take(&mut self.pending);
        if p.auto {
            self.start_auto();
        }
        if let Some((a, b)) = p.scan {
            self.scan.set_range(a, b);
            self.start_scan();
        }
    }

    /// `--retune-after`: the user's retune (or "Ferma Auto" for 0 Hz) at the
    /// given time after Auto's press, through the same path as the controls.
    fn scripted_retune(&mut self) {
        if self.rx_running_since.is_none() && self.engine.as_ref().is_some_and(|e| e.shared.state() == RunState::Running) {
            self.rx_running_since = Some(Instant::now());
        }
        let base = if self.retune_from_start { self.rx_running_since } else { self.auto_started_at };
        let Some(t0) = base else { return };
        let Some(&(s, hz)) = self.retune_after.first() else { return };
        if t0.elapsed().as_secs_f32() < s {
            return;
        }
        self.retune_after.remove(0);
        if hz > 0.0 {
            crate::applog!("[prova] risintonizzo a {hz:.0} Hz come l'utente ({s:.1} s dopo {})", if self.retune_from_start { "l'avvio" } else { "Auto" });
            self.cancel_auto("tuning changed by hand");
            self.tune(hz);
        } else {
            crate::applog!("[prova] premo \"Ferma Auto\" ({s:.1} s dopo Auto)");
            self.cancel_auto("stopped by the user");
        }
    }

    /// The phase of the test for the ground-truth accounting (see
    /// `engine::Truth::phase`).
    fn truth_phase(&self) -> usize {
        use crate::autologic::AutoView;
        match (self.auto_started_at, &self.auto.view) {
            (None, _) => 0,
            (Some(t), v) if v.running() => {
                if t.elapsed().as_secs_f64() < 2.0 {
                    1
                } else {
                    2
                }
            }
            (Some(_), AutoView::Idle) => 0,
            _ => 3,
        }
    }

    /// `--keys`: once reception has run the requested time, one action
    /// (key press and release, pointer move, button, wheel, text) every
    /// `KEY_SCRIPT_GAP` frames, as the window would receive it.
    fn inject_scripted_key(&mut self, raw: &mut egui::RawInput) {
        let ks = &mut self.key_script;
        if ks.actions.is_empty() {
            return;
        }
        let running = self.engine.as_ref().is_some_and(|e| e.shared.state() == RunState::Running);
        if !running {
            return;
        }
        let since = *ks.running_since.get_or_insert_with(Instant::now);
        if since.elapsed().as_secs_f32() < ks.after_s {
            return;
        }
        if ks.wait_until.is_some_and(|t| Instant::now() < t) {
            return;
        }
        ks.wait_until = None;
        ks.frames += 1;
        if ks.frames < KEY_SCRIPT_GAP {
            return;
        }
        ks.frames = 0;
        while let Some(a) = ks.actions.pop_front() {
            match a {
                script::Action::Events(e) => {
                    raw.events.extend(e);
                    break;
                }
                script::Action::Wait(ms) => {
                    ks.wait_until = Some(Instant::now() + std::time::Duration::from_millis(ms as u64));
                    break;
                }
                script::Action::StepDone => ks.pressed += 1,
            }
        }
        // A step's end right after its last frame counts it at once.
        while ks.actions.front() == Some(&script::Action::StepDone) {
            ks.actions.pop_front();
            ks.pressed += 1;
        }
    }

    /// The header beside the frequency: the satellite follower's text for
    /// the first line (after the mode name), and the second line (width,
    /// then the satellite's name or the service of the band).
    fn header_lines(&self) -> (Option<String>, String) {
        let follow = self.engine.as_ref().filter(|e| e.shared.stats.follow_on.load(Ordering::Relaxed)).map(|e| {
            let khz = e.shared.stats.follow_hz.get() as f64 / 1e3;
            let v = format!("{:.1}", khz.abs());
            // Sign always; U+2212 for minus.
            let sign = if v == "0.0" || khz >= 0.0 { '+' } else { '\u{2212}' };
            format!("following {sign}{v} kHz")
        });
        let bw = fmt::hz_short(self.settings.bandwidth() as f64);
        let name = crate::satnames::lookup(self.tuning.vfo).or_else(|| crate::bandplan::service_name(self.tuning.vfo));
        let service = name.map(|s| format!(" · {s}")).unwrap_or_default();
        (follow, format!("{bw}{service}"))
    }

    /// The test run's final line (see `screenshot_step`).
    fn final_summary(&self) -> String {
        use crate::autologic::AutoView;
        let secs = |a: Option<(Instant, f32)>| match (a, self.auto_started_at) {
            (Some((t, p)), Some(t0)) => format!("{:.1} s (recording {:.1} s)", t.duration_since(t0).as_secs_f64(), p),
            _ => "never".to_string(),
        };
        let result = match (self.auto_started_at, self.auto_result_at) {
            (Some(a), Some(b)) => format!("{:.1} s (recording {:.1} s)", b.duration_since(a).as_secs_f64(), self.auto_result_pos),
            _ => "never".to_string(),
        };
        let act = self.engine.as_ref().map(|e| e.shared.activity()).unwrap_or_default();
        let mut out = format!(
            "final state: VFO {:.0} Hz, mode {}, width {:.0} Hz, LNA {} VGA {} AMP {}, squelch {}, level {:.1} dBFS; Auto started at recording {:.1} s; result applied after {result}; gain search started after {}, finished after {}; activity: {} (S/N {:.1} dB), confirmed noise {:.1} dBFS (p90 {:.1}, {:.1} s), station {:.1} dBFS (p10 {:.1}), typical S/N in transmission {:.1} dB, active {:.1} s in the last minute, onsets {}; Auto: {}",
            self.tuning.vfo,
            config::mode_name(self.mode()),
            self.settings.bandwidth(),
            self.settings.lna_db,
            self.settings.vga_db,
            self.amp,
            squelch_text(&self.settings),
            act.level_dbfs,
            self.auto_start_pos,
            secs(self.auto_search_at),
            secs(self.auto_end_at),
            if act.active { "station active" } else { "channel free" },
            act.snr_now_db,
            act.noise_median_dbfs,
            act.noise_p90_dbfs,
            act.noise_s,
            act.station_median_dbfs,
            act.station_p10_dbfs,
            act.snr_active_db,
            act.active_s,
            act.onsets,
            match &self.auto.view {
                AutoView::Finished { text } | AutoView::Searching { text, .. } => text.replace('\n', " | "),
                v => format!("{v:?}"),
            }
        );
        let (follow, second) = self.header_lines();
        out.push_str(&format!(
            "\nheader: {}{} | {second}",
            config::mode_name(self.mode()),
            follow.map(|f| format!(" {f}")).unwrap_or_default()
        ));
        if let Some(t) = self.engine.as_ref().and_then(|e| e.shared.truth.lock().unwrap_or_else(|p| p.into_inner()).clone()) {
            use crate::engine::truth_cat::*;
            let names = ["before Auto", "Auto, first 2 s", "Auto running", "after Auto"];
            for (ph, a) in t.secs.iter().enumerate() {
                if a[OVER] + a[NOISE] + a[NOISE_MUTED] <= 0.0 {
                    continue;
                }
                let pct = |x: f64, of: f64| if of > 0.0 { format!("{:.1} %", 100.0 * x / of) } else { "-".into() };
                let usable = a[OVER] - a[OVER_MUTED];
                out.push_str(&format!(
                    "\ntruth, {}: transmissions {:.1} s, audible {} (of the time not muted), squelch closed {:.0} ms, muted for the trials {:.0} ms; noise {:.1} s, squelch closed {} (open {:.0} ms); final silence {:.1} s, open {}",
                    names[ph],
                    a[OVER],
                    pct(a[OVER_AUDIBLE], usable),
                    a[OVER_CLOSED] * 1e3,
                    a[OVER_MUTED] * 1e3,
                    a[NOISE],
                    pct(a[NOISE] - a[NOISE_OPEN], a[NOISE]),
                    a[NOISE_OPEN] * 1e3,
                    a[SILENCE],
                    pct(a[SILENCE_OPEN], a[SILENCE]),
                ));
            }
        }
        out
    }

    fn screenshot_step(&mut self, ctx: &egui::Context) {
        if let Some(e) = &self.engine {
            let ph = self.truth_phase();
            if let Some(t) = e.shared.truth.lock().unwrap_or_else(|p| p.into_inner()).as_mut() {
                t.phase = ph;
            }
        }
        let summary = if self.screenshot.as_ref().is_some_and(|j| j.result.load(Ordering::Acquire) == 1) { self.final_summary() } else { String::new() };
        let mut keys_line = if self.key_script.pressed > 0 && !summary.is_empty() {
            format!("keys: {} steps done; {}\n", self.key_script.pressed, self.list_position_text())
        } else {
            String::new()
        };
        if !summary.is_empty() {
            let state = |o: bool| if o { "open" } else { "closed" };
            keys_line.push_str(&format!(
                "digital panel: {} at start, {} at the end; header: «{}»; first DMR/TETRA: {}\ndata per frequency ({} rows in memory): {}",
                state(self.digi.open_at_start.unwrap_or(self.settings.digital_panel_open)),
                state(self.settings.digital_panel_open),
                self.digi.last_head,
                match &self.digi.first_badge {
                    Some((pos, t)) => format!("«{t}» at recording {pos:.2} s"),
                    None => "never".to_string(),
                },
                self.digi.item_count(),
                self.digi.per_frequency_text()
            ));
            keys_line.push_str(&format!("\ndigital panel, at recording {:.2} s: {}", self.file_pos(), self.digi.test_report(self.settings.digital_panel_h)));
            keys_line.push_str(&format!("\n{}", self.adsb_test_report()));
            keys_line.push_str(&format!("\n{}", self.gsm_test_report()));
            keys_line.push_str(&format!("\n{}", self.dab_test_report()));
            keys_line.push_str(&format!("\n{}", self.rds_test_report()));
            keys_line.push_str(&format!("\n{}", self.sonde_test_report()));
            keys_line.push_str(&format!("\n{}", self.hf_test_report()));
            keys_line.push_str(&format!("\n{}", self.sstv_test_report()));
            keys_line.push_str(&format!("\n{}", self.fax_test_report()));
            keys_line.push_str(&format!("\n{}", self.hfdl_test_report()));
            keys_line.push_str(&format!("\n{}", self.lora_test_report()));
            keys_line.push_str(&format!("\n{}", self.vor_test_report()));
            keys_line.push_str(&format!("\n{}", self.meteor_test_report()));
            if let Some(r) = &self.right.digital {
                keys_line.push_str(&format!("\nDigital tab: status line «{}»; log ({} rows): {}", r.status_line(), r.events.len(), r.events.iter().rev().take(6).map(|e| format!("{} {}", e.clock, e.text)).collect::<Vec<_>>().join(" / ")));
                if let Some((sys, id, call)) = &self.right.shown_rows {
                    keys_line.push_str(&format!("\nDigital tab shown: System «{sys}»; Identity «{id}»; Call row: {}", if *call { "shown" } else { "hidden" }));
                }
            }
        }
        let Some(job) = &mut self.screenshot else { return };
        match job.result.load(Ordering::Acquire) {
            0 => {}
            3 | 4 => return, // already reported, window closing
            r => {
                if r == 1 && std::mem::take(&mut job.apply) {
                    // Another picture after "Applica correzione".
                    println!("screenshot saved: {}", job.path.display());
                    let stem = job.path.file_stem().map(|s| s.to_string_lossy().into_owned()).unwrap_or_default();
                    job.path = job.path.with_file_name(format!("{stem}_applied.png"));
                    job.result.store(0, Ordering::Release);
                    job.requested = false;
                    job.started = Some(Instant::now());
                    job.delay = Duration::from_secs(2);
                    let offer = self.scan.offer().map(|(v, m, n)| crate::freqcal::offer_text(&v, m, n));
                    match self.apply_scan_correction() {
                        Some(v) => println!("correction applied: {} ppm ({})", crate::freqcal::ppm_text(v as f64), offer.unwrap_or_default()),
                        None => println!("correction applied: none (not offered)"),
                    }
                    ctx.request_repaint();
                    return;
                }
                if r == 1 {
                    if let Some(n) = job.pick.take() {
                        // Second picture: the n-th visible row tuned.
                        println!("screenshot saved: {}", job.path.display());
                        let stem = job.path.file_stem().map(|s| s.to_string_lossy().into_owned()).unwrap_or_default();
                        job.path = job.path.with_file_name(format!("{stem}_chosen.png"));
                        job.result.store(0, Ordering::Release);
                        job.requested = false;
                        job.started = Some(Instant::now());
                        job.delay = Duration::from_secs(2);
                        let ok = self.tune_visible_row(n);
                        println!("chosen row {n}: {}", if ok { "tuned" } else { "not there" });
                        if let Some((m, _)) = self.scan.tune_note_text().filter(|_| ok) {
                            println!("message: {m}");
                        }
                        ctx.request_repaint();
                        return;
                    }
                }
                job.result.store(if r == 1 { 3 } else { 4 }, Ordering::Release);
                if r == 1 {
                    println!("screenshot saved: {}", job.path.display());
                    println!("{summary}");
                    if !keys_line.is_empty() {
                        println!("{keys_line}");
                    }
                    if let Some(t) = self.basemap.frame_report() {
                        println!("{t}");
                    }
                    // Automated runs never write the user's settings: what
                    // would be saved (and, with ETERE_SETTINGS_OUT, the
                    // whole file written there for a later run).
                    println!("settings to save (automatic test, user's file not written): TETRA timeslot {}", tetra_slot_name(self.settings.tetra_slot));
                    for (at, hz) in &self.tune_log {
                        println!("tuning: {:.4} MHz at recording {at:.3} s", hz / 1e6);
                    }
                    if let Some(e) = &self.engine {
                        // The Digitale tab's log, as the window holds it.
                        let rep = e.shared.digital.report();
                        println!(
                            "digital log: rows {} (in memory {}), TETRA PDU encrypted {}, SDS {}, status {}",
                            rep.events_total,
                            rep.events.len(),
                            rep.counts.tetra_encrypted,
                            rep.counts.tetra_sds,
                            rep.counts.tetra_status
                        );
                        for ev in &rep.events {
                            println!("  [digital log {:7.2} s] {}", ev.t, ev.text);
                        }
                    }
                    if let Some(e) = &self.engine {
                        let v = e.shared.voice_log.lock().unwrap_or_else(|p| p.into_inner()).clone().unwrap_or_default();
                        let mut from = None;
                        for (i, on) in v {
                            match (on, from) {
                                (true, None) => from = Some(i),
                                (false, Some(a)) => {
                                    println!("  [voice played] {:.3} - {:.3} s of the output", a as f64 / crate::audio::AUDIO_RATE as f64, i as f64 / crate::audio::AUDIO_RATE as f64);
                                    from = None;
                                }
                                _ => {}
                            }
                        }
                        if let Some(a) = from {
                            println!("  [voice played] {:.3} - end s of the output", a as f64 / crate::audio::AUDIO_RATE as f64);
                        }
                    }
                    if let Some(p) = test_run_env(self.automated, "ETERE_SETTINGS_OUT") {
                        let text = serde_json::to_string_pretty(&self.settings).unwrap_or_default();
                        match std::fs::write(&p, text) {
                            Ok(()) => println!("settings written to {}", std::path::Path::new(&p).display()),
                            Err(e) => eprintln!("settings not written to {}: {e}", std::path::Path::new(&p).display()),
                        }
                    }
                    if let Some(e) = &self.engine {
                        let s = &e.shared.stats;
                        let ovr = s.device_overruns.load(Ordering::Relaxed);
                        println!(
                            "lost blocks: {}, device overruns: {}, DSP load: {:.1} %, samples/s: {:.0}",
                            s.dropped_blocks.load(Ordering::Relaxed),
                            if ovr == u64::MAX { "n/a".to_string() } else { ovr.to_string() },
                            s.dsp_load_pct.get(),
                            s.rate_measured.get()
                        );
                    }
                } else {
                    eprintln!("screenshot failed: {}", job.path.display());
                }
                ctx.send_viewport_cmd(egui::ViewportCommand::Close);
                return;
            }
        }
        let running = self.engine.as_ref().is_some_and(|e| e.shared.state() == RunState::Running);
        if self.failure.is_some() || (self.engine.is_none() && self.stopping.is_empty()) {
            eprintln!(
                "screenshot: reception did not start ({})",
                self.failure.as_ref().map(|f| f.message()).unwrap_or_default()
            );
            job.result.store(2, Ordering::Release);
            ctx.request_repaint();
            return;
        }
        if running && job.started.is_none() {
            job.started = Some(Instant::now());
        }
        // `--sstv-save`: "Save image" pressed once, a second before the picture.
        let save_due = job.started.is_some_and(|t| !job.requested && t.elapsed() + Duration::from_secs(1) >= job.delay);
        if let Some(t) = job.started {
            if !job.requested && t.elapsed() >= job.delay && self.key_script.actions.is_empty() {
                job.requested = true;
                let path = job.path.clone();
                let result = job.result.clone();
                let c = ctx.clone();
                ctx.request_screenshot(move |img| {
                    let ok = save_png(&path, &img).is_ok();
                    result.store(if ok { 1 } else { 2 }, Ordering::Release);
                    c.request_repaint();
                });
            }
        }
        if save_due && crate::engine::sstv::take_test_save() {
            self.sstv_save();
        }
        if save_due && crate::engine::meteor::take_test_save() {
            self.meteor_save();
        }
        ctx.request_repaint_after(Duration::from_millis(100));
    }
}

/// True if a Vulkan driver exposes at least one GPU.
fn has_vulkan_adapter() -> bool {
    use eframe::wgpu;
    let inst = wgpu::Instance::new(wgpu::InstanceDescriptor {
        backends: wgpu::Backends::VULKAN,
        ..wgpu::InstanceDescriptor::new_without_display_handle()
    });
    let adapters = block_on(inst.enumerate_adapters(wgpu::Backends::VULKAN));
    adapters.iter().any(|a| a.get_info().device_type != wgpu::DeviceType::Cpu)
}

/// Minimal executor for futures that complete without real waiting.
fn block_on<F: std::future::Future>(f: F) -> F::Output {
    let mut f = std::pin::pin!(f);
    let mut cx = std::task::Context::from_waker(std::task::Waker::noop());
    loop {
        if let std::task::Poll::Ready(v) = f.as_mut().poll(&mut cx) {
            return v;
        }
        std::thread::yield_now();
    }
}

fn save_png(path: &std::path::Path, img: &egui::ColorImage) -> Result<(), Box<dyn std::error::Error>> {
    let [w, h] = img.resolution();
    let file = std::io::BufWriter::new(std::fs::File::create(path)?);
    let mut enc = png::Encoder::new(file, w as u32, h as u32);
    enc.set_color(png::ColorType::Rgba);
    enc.set_depth(png::BitDepth::Eight);
    let mut writer = enc.write_header()?;
    let bytes: Vec<u8> = img.pixels().iter().flat_map(|c| c.to_srgba_unmultiplied()).collect();
    writer.write_image_data(&bytes)?;
    Ok(())
}

impl eframe::App for EtereApp {
    fn ui(&mut self, ui: &mut egui::Ui, _frame: &mut eframe::Frame) {
        let ctx = ui.ctx().clone();
        self.poll_engine(&ctx);
        self.poll_rds();
        self.log_auto();
        // What changes from here to `log_user_changes` is the user's input.
        self.ctl_snap = self.controls();
        let steps = std::mem::take(&mut self.key_steps);
        if steps != 0 {
            self.cancel_auto("tuning changed by hand");
            self.tune_steps(steps);
        }
        if let Some(mv) = self.key_row.take() {
            self.list_move(mv);
        }

        egui::Panel::top("top")
            .frame(egui::Frame::side_top_panel(ui.style()).inner_margin(egui::Margin::symmetric(8, 8)))
            .show(ui, |ui| self.top_bar(ui));
        egui::Panel::bottom("status")
            .frame(egui::Frame::side_top_panel(ui.style()).inner_margin(egui::Margin::symmetric(8, 4)))
            .show(ui, |ui| self.status_bar(ui));
        let side = egui::Panel::left("side_v2")
            .resizable(true)
            .default_size(self.settings.side_panel_w)
            .size_range(config::SIDE_PANEL_MIN..=config::SIDE_PANEL_MAX)
            .show(ui, |ui| self.side_panel(ui));
        self.settings.side_panel_w = side.response.rect.width().round();
        if self.settings.right_panel_open {
            let right = egui::Panel::right("right_v2")
                .resizable(true)
                .default_size(self.settings.right_panel_w)
                .size_range(config::RIGHT_PANEL_MIN..=config::RIGHT_PANEL_MAX)
                .show(ui, |ui| self.right_panel(ui));
            self.settings.right_panel_w = right.response.rect.width().round();
        }
        self.start_pending();
        self.scripted_retune();
        egui::CentralPanel::no_frame().show(ui, |ui| {
            self.digital_panel(ui);
            if self.scan.showing() {
                self.scan_plot(ui);
                return;
            }
            let inp = plot::PlotInput {
                vfo: self.tuning.vfo,
                center: self.tuning.center,
                rate: self.rate(),
                mode: self.mode(),
                bandwidth: self.settings.bandwidth() as f64,
                db_min: self.settings.db_min,
                db_max: self.settings.db_max,
                step_hz: self.settings.step_hz,
                running: self.running(),
                squelch: self.squelch_mark(),
            };
            let out = self.plot.show(ui, &inp, &mut self.settings.spectrum_frac);
            if let Some(f) = out.tune_to {
                self.cancel_auto("tuning changed by hand");
                self.tune(f);
            }
            self.settings.view_span_hz =
                if self.plot.view_span >= self.rate() * 0.999 { 0.0 } else { self.plot.view_span };
        });
        self.failure_dialog(&ctx);
        self.log_user_changes();
        self.screenshot_step(&ctx);

        if let Some(r) = ctx.input(|i| i.viewport().inner_rect) {
            self.settings.window_w = r.width().round();
            self.settings.window_h = r.height().round();
        }
        // Occasional save so a crash or power loss keeps recent settings.
        if self.last_save_check.elapsed() > Duration::from_secs(10) {
            self.last_save_check = Instant::now();
            self.save_settings();
        }
    }

    fn raw_input_hook(&mut self, ctx: &egui::Context, raw_input: &mut egui::RawInput) {
        self.inject_scripted_key(raw_input);
        let k = keys::hook(ctx, raw_input, self.readout.rect);
        self.key_steps += k.steps;
        if k.row.is_some() {
            self.key_row = k.row;
        }
    }

    fn on_exit(&mut self) {
        if let Some(e) = self.engine.take() {
            e.join();
        }
        for e in self.stopping.drain(..) {
            e.join();
        }
        self.log_throttle.flush();
        if self.auto.running() {
            crate::applog!("Auto interrotto: finestra chiusa");
        }
        crate::applog!("finestra chiusa");
        self.save_settings();
    }
}

/// An environment variable of the automated (screenshot) runs
/// (`ETERE_SETTINGS_FILE`, `ETERE_SETTINGS_OUT`): a normal start of the
/// program never reads it.
fn test_run_env(automated: bool, name: &str) -> Option<std::ffi::OsString> {
    if automated { std::env::var_os(name) } else { None }
}

/// "auto" / "2" for the TETRA timeslot setting.
fn tetra_slot_name(v: u8) -> String {
    if v == 0 {
        "auto".to_string()
    } else {
        v.to_string()
    }
}

/// The squelch for Auto's log and result lines: "attivo a -60 dBFS" in
/// manual; in automatic "attivo, automatico" (Auto never writes a threshold
/// then: the manual one is not in use and stays as it was).
fn squelch_text(s: &Settings) -> String {
    match (s.squelch_on, s.squelch_auto) {
        (true, true) => "on, automatic (left automatic by Auto)".to_string(),
        (false, true) => "off (automatic)".to_string(),
        (on, false) => format!("{} at {:.0} dBFS", if on { "on" } else { "off" }, s.squelch_db),
    }
}

#[cfg(test)]
mod test_run_env_tests {
    #[test]
    fn settings_variables_only_in_automated_runs() {
        // Test-only variable name, read by no other test.
        std::env::set_var("ETERE_SETTINGS_TEST_ONLY", "x");
        assert_eq!(super::test_run_env(false, "ETERE_SETTINGS_TEST_ONLY"), None);
        assert_eq!(super::test_run_env(true, "ETERE_SETTINGS_TEST_ONLY").as_deref(), Some(std::ffi::OsStr::new("x")));
    }
}
