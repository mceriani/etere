//! Etere: SDR receiver for the HackRF One.
#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

mod activity;
mod adsbtest;
mod ampcompare;
mod ampdecide;
mod applog;
mod audio;
mod autologic;
mod bandplan;
mod config;
mod console;
mod cwtest;
mod datatest;
mod dstartest;
mod rdstest;
mod vortest;
mod ysftest;
mod p25test;
mod dpmrtest;
mod dmrtest;
mod nxtest;
mod picturetest;
mod engine;
mod favorites;
mod dabtest;
mod gsmtest;
mod freqcal;
mod freqcorr;
mod ft8test;
mod gainsearch;
mod ismtest;
mod listen;
mod maptest;
#[cfg(test)]
mod realcheck;
mod recorder;
mod rectest;
mod rttytest;
mod satnames;
mod scancheck;
mod scanfmt;
#[cfg(test)]
mod scan_alias_tests;
#[cfg(test)]
mod scan_dmr_tests;
#[cfg(test)]
mod scan_tlm_tests;
mod snr;
mod sondetest;
mod sstvtest;
mod faxtest;
mod hfdltest;
mod loratest;
mod meteortest;
mod selftest;
mod source;
mod testmodes;
mod tetratest;
mod tonetest;
mod tuning;
mod ui;
mod watchtest;

use std::path::PathBuf;
use std::process::ExitCode;

const USAGE: &str = "\
Usage: etere [options]

  --simulate                 use the simulated source instead of the HackRF
  --iq-file <file|folder>    play recordings of --capture-iq (.iq with .meta) instead of the HackRF:
                             window, --selftest, --auto-test, --scan-test, --listen-test; sample rate
                             and centre come from the recording (not saved)
  --amp-on                   tests: start with the RF amplifier on (only with --simulate or --iq-file)
  --no-log                   do not write the log (registro.txt in the settings folder)
  --selftest <seconds>       test without a window: source -> DSP -> audio, then report
  --screenshot <file.png>    open the window, receive, save a PNG and exit
  --delay <seconds>          wait before the screenshot (default 3)
  --auto                     with the window: start Auto as soon as reception starts
  --scan <start> <end>       with the window: start the scan (MHz)
  --scan-pick <n>            with --scan and --screenshot: after the first PNG tune the n-th visible
                             row and save a second PNG (<file>_chosen.png)
  --scan-apply               with --scan and --screenshot: after the first PNG press «Apply correction»
                             (if offered; not saved) and save another PNG (<file>_applied.png)
  --autostart                start reception when the window opens
  --rate <MS/s>              sample rate (2-20); not saved
  --mode <WFM|NFM|AM|USB|LSB> demodulation mode; not saved
  --freq <MHz>               centre frequency (selftest with the HackRF)
  --vfo <MHz>                frequency listened to (not saved)
  --filter <MHz>             baseband filter for the selftest (default: automatic)
  --cycle-test <n>           test: n cycles of start / rate change / stop
  --auto-test                test of Auto on the VFO (--vfo, --freq for the centre, --seconds, --simulate)
  --seconds <s>              maximum duration of --auto-test (default 60)
  --scan-test <start> <end>  test of the scan (MHz; --passes, --threshold, --csv)
  --passes <n>               passes of --scan-test (default 3)
  --threshold <dB>           threshold over the noise (default 10)
  --csv <file>               write the results of --scan-test as CSV
  --scan-dump <file>         --scan-test: record every block given to the scanner (for offline replay)
  --capture-iq <file>        capture raw IQ (--freq or --vfo, --rate, --lna/--vga, --seconds) with metadata in <file>.meta
  --settle-test <strong> <empty> measure the stale samples after a retune (MHz)
  --dmr-test                 DMR decoding of a recording: --wav <discriminator> [--wav-scale <Hz>]
                             or --iq-file <file.iq> --vfo <MHz> [--seconds N]; --frames lists the AMBE
                             frames, --wav-out <file> writes the clear voice (if built with the vocoder)
  --data-test                data decoding of a recording: --iq-file <file.iq> --vfo <MHz>
                             --system <aprs|vdl2|acars|pocsag|flex|tlm|ais|dsc> [--seconds N]; with tlm also
                             --synth [--trials N] (synthetic table) or --noise <s> (noise only, with dsc too);
                             with ais also --make-iq <file.iq> [--ebn0 dB] [--offset Hz] [--count N]
                             [--first K] [--gap s] [--seconds s] (synthetic recording)
  --dstar-test               D-STAR (amateur digital voice) of a recording: --iq-file <file.iq>
                             --vfo <MHz> [--start s] [--seconds N]; or --make-iq <file.iq> [--count N]
                             [--ebn0 dB] [--offset Hz] [--seconds-each s] [--gap s] [--late] [--first K]
                             [--seconds s] [--centre MHz] [--vfo MHz] (synthetic recording)
  --ysf-test                 YSF (System Fusion, amateur digital voice) of a recording:
                             --iq-file <file.iq> --vfo <MHz> [--start s] [--seconds N] [--wav-out f.wav]
                             [--dump-voice]; or --make-iq <file.iq> [--count N] [--ebn0 dB] [--offset Hz]
                             [--seconds-each s] [--gap s] [--late] [--mode dn|vd1|vw|data] [--narrow]
                             [--voice random|tone|<f.wav>] [--squelch N] [--first K] [--seconds s]
                             [--centre MHz] [--vfo MHz] [--voice-ref f.wav] (synthetic recording)
  --p25-test                 P25 phase 1 (digital voice, control channels) of a recording: --iq-file <file.iq>
                             --vfo <MHz> [--start s] [--seconds N] [--wav-out f.wav] [--dump-voice]
  --dpmr-test                dPMR (digital radios at 446 MHz) of a recording: --iq-file <file.iq>
                             --vfo <MHz> [--start s] [--seconds N] [--wav-out f.wav] [--dump-voice]; or
                             --make-iq <file.iq> [--count N] [--ebn0 dB] [--offset Hz] [--seconds-each s] [--gap s]
                             [--late] [--group a|b] [--channel n] [--mode voice|slow|data1|data2|connection|mixed]
                             [--text T] [--status N] [--voice random|tone|<f.wav>] [--first K] [--seconds s]
                             [--centre MHz] [--vfo MHz] [--voice-ref f.wav] (synthetic recording)
  --nx-test                  NXDN of a recording: --iq-file <file.iq> --vfo <MHz>
                             [--start s] [--seconds N] [--analyse] (measurements per transmission) [--frames]
  --adsb-test                ADS-B / Mode S at 1090 MHz of a recording: --iq-file <file.iq> [--vfo 1090]
                             [--seconds N] [--rx-pos lat,lon] [--frames] [--ac] (one line per clean Mode A/C reply)
                             [--fix1]; or --synth [--rates 2/12.5] [--count N] (synthetic measurement),
                             --noise <s> --rate <MS/s> (false frames in noise)
  --gsm-test                 GSM cell information (timeslot 0 of the cell's information carrier) of a recording:
                             --iq-file <file.iq> [--vfo MHz] [--seconds N] [--blocks] [--full] [--chunk N];
                             or --noise <s> --rate <MS/s> (noise)
  --dab-test                 DAB+ multiplex of a recording (stations, one station's audio and text):
                             --iq-file <file.iq> [--vfo MHz] [--seconds N] [--dab-station <sub-channel id>]
                             [--aus out.bin] [--wav out.wav] [--pictures <dir>] (the pictures it sends); --dab-synth <out.iq> --rate <S/s> --seconds <n>
                             [--centre-mhz 227.360] [--offset-hz n] [--snr-db x] [--rs-errors k] [--noise-only]
                             (synthetic recording of an invented multiplex)
  --ism-test                 small devices at 169/433/868 MHz of a recording: --iq-file <file.iq> [--analyse]
                             [--seconds N] [--from S] [--timeline] (decoded messages, bursts, emitters);
                             or --noise <s> --rate <MS/s> [--centre <MHz>] (false bursts in noise); --synthetic <format|all>
                             [--frames N] [--snr 6,9,12] [--verbose] [--tuned <kHz from the VFO>] (synthetic table); --protocols
  --tone-test                selective tones (CTCSS, DCS, DTMF, 5-tone, 1750 Hz) of a recording:
                             --iq-file <file.iq> --vfo <MHz> [--start s] [--seconds N] [--analyse] (measurements
                             per transmission); or --iq-file <file.iq> --survey [--seconds N] [--min-db dB] (channels);
                             or --iq-file <file.iq> --detect --vfo <MHz,MHz,...> (detectors, events); or
                             --synth [--trials N] (synthetic table); or --cpu (CPU of the detectors)
  --sonde-test               RS41 radiosondes of a recording: --iq-file <file.iq> [--vfo <MHz>] [--seconds N]
                             (without --vfo it looks for sondes over the whole recorded band); or --noise <s>
                             --rate <MS/s> (noise); --synth <snr|errors|bad|all> [--rates 2/8/12.5/20]
                             [--frames N] (synthetic measurements)
  --ft8-test                 FT8 of a recording: --iq-file <file.iq> --dial <MHz> (e.g. 14.074)
                             [--start-utc <unix|YYYY-MM-DDTHH:MM:SS>] [--seconds N] [--ppm x]; or --synth
                             [--rates 2/12.5] [--per-row N] [--drift] (synthetic table), --noise <slot> (noise)
  --cw-test                  Morse (CW) of a recording: --iq-file <file.iq> --vfo <MHz> [--window Hz]
                             [--start s] [--seconds N] (one signal; tone search within +-400 Hz); or
                             --iq-file <file.iq> --survey <MHz> <MHz> (all keyed signals between two frequencies);
                             --synth [table|speed|all] [--chars N] (synthetic table); --noise <s> (noise)
  --rtty-test                RTTY (ITA2) of a recording: --iq-file <file.iq> --vfo <MHz>
                             [--start s] [--seconds N] [--reverse] (mark on the low tone) [--usos]; or
                             --synth [table|fade|all] [--chars N] (synthetic table); --noise <s> (noise)
  --listen-test              listening test on the VFO (--vfo, --seconds, --wav); writes a WAV
  --wav <file>               WAV file of the listening test
  --dmr-hint                 with --listen-test: the channel is DMR as after a click on a DMR row of the
                             scan (analogue audio paused until a DMR sync arrives)
  --dab-station <n>          with --listen-test: the DAB+ station of sub-channel n is chosen, as a click on
                             its row does (VFO in a band III block, Decoding on Automatic)
  --lna <dB> / --vga <dB>    fixed gains for the test modes (otherwise those of Auto)
  --squelch <dBFS|auto>      squelch on for this run (window, --listen-test): manual with a threshold
                             in dBFS, or «auto» (also «hiss»): automatic, in NFM on the hiss, in the
                             other modes with the threshold from the noise beside the channel
  --bw <kHz>                 listening width (window, --listen-test)
  --allow-amp                let the tests try the RF amplifier (option)
  --scan-rate <MS/s> / --scan-fft <n> / --scan-frames <n>  parameters of the test scan
                             (rate and FFT also with --screenshot and --scan, e.g. on 2 MS/s recordings)
  --amp-compare              amplifier trial on real transmissions at the VFO (--vfo, --allow-amp,
                             --seconds; WAV in --wav <folder>, default listening)
  --force-stall <s>          tests: simulate a stall of the board after s seconds (test of the automatic restart)
  --iq-start <s>             with --iq-file: playback starts s seconds into the recording
  --search                   with --auto-test: after the classification also the gain search
  --auto-after <s>          with --auto and --iq-file: start Auto after s seconds of recording
  --retune-after <s> <MHz>   tests, with --auto: s seconds after Auto retune as the user would
                             (MHz 0 = press \"Stop Auto\"); twice for two actions; with the window without
                             --auto: s seconds after reception starts. With --listen-test:
                             s seconds after the test starts the VFO goes to MHz (also several times)
  --truth <file.overs.txt>   with the window and --iq-file: start and end of the transmissions in the
                             recording (s); the final report counts the squelch against them
  --volume <0-100>           with the window: starting volume (0 = silent test); not saved
  --denoise <method>         noise reduction on speech: off, light, medium, strong, neural, or
                             spectral with strength 0-100 (window, --listen-test, --selftest); not saved
  --digital <mode>           digital decoding of the channel: auto, off, dmr, tetra, dstar, ysf, dpmr, p25, aprs,
                             vdl2, acars, pocsag, flex, telemetry, ais, dsc, ft8, ft4, wspr, psk31, cw, rtty,
                             sstv, fax, hfdl, lora, vor
                             (window, --listen-test, --selftest); not saved
  --right-tab <tab>          with --screenshot: tab of the right-hand panel (favourites, scan, digital;
                             closed: right-hand panel closed)
  --keys <steps>             with --screenshot: keys and mouse actions as from the user, separated by commas:
                             up, down, pageup, pagedown, home, end, left, right, tab, enter, escape, backspace,
                             click@x,y, dclick@x,y, move@x,y, drag@x1,y1>x2,y2, wheel@x,y,n, text:..., wait:ms
                             (coordinates in window points); one every 3 frames; the PNG waits for the last
  --keys-after <s>           with --keys: seconds of reception before the first key (default 1)
  --no-chan-gate             with --listen-test: digital decoders on every block, also on an empty channel
  --ism-two-centres          with --scan-test on recordings: the passes count alternately from the first and
                             the second listening centre of the small devices (the recording has only one)
  --shared-front             with --listen-test: the digital channel always goes through the small devices'
                             slice (433/868 MHz) and the second decimation, on every frequency (test)
  --digital-panel <state>    with --screenshot: Digital panel under the waterfall open or closed at start
  --rx-pos <lat>,<lon>       with --screenshot: position of the receiver for the map (decimal degrees; not saved)
  --base-map <state>         with --screenshot: base map under the maps on or off (not saved)
  --map-test --pos <lat>,<lon> --radius <km> --side <px>
                             building of the base map for a view: level, sections, points, times, memory
  --test-items <n>           with --screenshot: n fake messages in the Digital panel (memory measurement)
  --adsb-pick <n>            with --screenshot: the n-th row of the aircraft table is chosen (1 = first row)
  --hfdl-pick <n>            with --screenshot: the n-th row of the HFDL table is chosen (1 = first row)
  --lora-pick <n>            with --screenshot: the n-th row of the LoRa tables is chosen (1 = first row)
  --dab-pick <n>             with --screenshot: row n of the DAB+ station table is chosen as a click would (1 = first row)
  --export-dir <folder>      with --screenshot: where «Export» of the Digital panel writes the CSV (without: no write)
                             and «Save image» the SSTV picture
  --sstv-test                SSTV pictures of an audio file: --wav <mono 16-bit WAV> --out <prefix> (PPM and PNG
                             per picture)
  --fax-test                 weather faxes of an audio file: --wav <mono 16-bit WAV> --out <folder> (fax_<n>.pgm
                             per picture)
  --hfdl-test                HFDL aircraft messages of a recording: --iq-file <f.iq> --vfo <MHz> (e.g. 17.967), every
                             published channel within 100 kHz [--seconds s] [--ppm x]
  --lora-test                LoRa packets of a recording: --iq-file <f.iq> --vfo <MHz> (e.g. 433.775), the known channels
                             within 350 kHz [--full: also the octets and the window's rows] [--seconds s] [--ppm x]
  --rds-test                 what an FM station of a recording says of itself (RDS), as fast as it can:
                             --iq-file <f.iq> --vfo <MHz> [--seconds s]
  --picture-test <file> <out.rgb>  decodes one JPEG or PNG picture as the DAB+ ones are; writes 24-bit RGB
  --vor-test                 radio beacons (VOR) of a recording: --iq-file <f.iq> --vfo <MHz>[,<MHz>...] (played once for
                             each, the list goes on) [--seconds s] [--ppm x] [--rx-pos <lat>,<lon>]
  --sstv-synth <out.wav>     SSTV test transmitter: --sstv-mode <M1|M2|S1|S2|SDX|R36|R72|PD50|PD90|PD120|PD160|
                             PD180|PD240|PD290> --ref <ref.ppm> [--offset-hz f] [--clock-ppm p] [--snr-db s]
                             [--skip-s t] [--no-header]
  --meteor-test              Meteor-M (LRPT) pictures of a recording: --iq-file <f.iq> --signal-mhz <MHz> --out <prefix>
                             (one PGM per channel and the colour PNG per pass) [--chunk n] [--seconds s]
  --sstv-out <prefix>        with --listen-test: the SSTV pictures as <prefix>_<n>.ppm / .png, one line each,
                             and the weather faxes as <prefix>/fax_<n>.pgm
  --sstv-show <n>            with --screenshot: the n-th earlier SSTV picture shown large (1 = newest)
  --sstv-save                with --screenshot: «Save image» of the SSTV panel pressed once before the picture
  --meteor-out <prefix>      with --listen-test: the Meteor-M passes as <prefix>_<n>_<apid>.pgm / <prefix>_<n>.png
                             (without --wav the audio goes to <prefix>_audio.wav)
  --meteor-view <v>          with --screenshot: the Meteor-M view shown (colour, 1-6 = channel)
  --meteor-show <n>          with --screenshot: the n-th earlier Meteor-M pass shown large (1 = newest)
  --meteor-save              with --screenshot: «Save image» of the Meteor-M panel pressed once before the picture
  --watch-test <s> --watch <MHz>:<mode>:<kHz>[,...]  test of Watch without a window
                             (--simulate or --iq-file, --freq, --rate; --sim-watch: test signals);
                             --watch also with --listen-test (audio, squelch, digital) and with the window
                             (--watch-on: Watch on at start on the favourites or on the channels of --watch)
  --size <WxH>               size of the window (points), e.g. 1600x900; not saved
  --ppm <x>                  frequency correction of the board (ppm) for this run; not saved
  --sim-ppm <x>              with --simulate: the simulated board has its oscillator x ppm fast
  --record-test <s>          test of the audio recording (--simulate or --iq-file, --vfo, --wav-dir)
  --wav-dir <folder>         folder of the WAVs of --record-test
  --tetra-test               TETRA recognition on the VFO of a recording (--iq-file, --vfo, --seconds);
                             with the tetra-voice feature: clear traffic, --tch-bits <file> (frames for the
                             reference voice decoder), --tch-soft <file>, --tch-slot <1-4>,
                             --tch-decl <file> (allocations and encryption declarations)
  --tetra-slot <1-4>         with --listen-test and the tetra-voice feature: TETRA timeslot of the voice
                             (otherwise automatic)
  --tetra-hint               with --listen-test and the tetra-voice feature: the channel is TETRA as after a
                             click on a TETRA row of the scan (analogue audio paused at once)
  --help                     this message
";

struct Args {
    simulate: bool,
    selftest: Option<f64>,
    screenshot: Option<PathBuf>,
    delay_s: f64,
    auto: bool,
    auto_after_s: f32,
    retune_after: Vec<(f32, f64)>,
    scan: Option<(f64, f64)>,
    scan_pick: Option<usize>,
    scan_apply: bool,
    rate: Option<u32>,
    freq_hz: Option<u64>,
    vfo_hz: Option<u64>,
    mode: Option<etere_dsp::Mode>,
    autostart: bool,
    cycle_test: Option<u32>,
    filter_hz: u32,
    auto_test: bool,
    seconds: f64,
    scan_test: Option<(f64, f64)>,
    passes: u32,
    threshold: f32,
    csv: Option<PathBuf>,
    settle_test: Option<(f64, f64)>,
    listen_test: bool,
    wav: Option<PathBuf>,
    lna: Option<u8>,
    vga: Option<u8>,
    /// Window test runs: starting listening width (kHz on the command line)
    /// and squelch threshold (dBFS, squelch on).
    bw_hz: Option<f32>,
    squelch: Option<f32>,
    /// `--squelch auto` (or `hiss`; `fruscio` of the earlier versions): the automatic squelch for this run.
    squelch_auto: bool,
    /// Window test runs: volume, percent (0 keeps a long unattended run
    /// silent; not saved).
    volume: Option<f32>,
    allow_amp: bool,
    scan_rate: Option<u32>,
    scan_fft: Option<usize>,
    scan_frames: Option<u32>,
    size: Option<[f32; 2]>,
    force_stall: Option<f64>,
    amp_compare: bool,
    gain_grid: bool,
    after_auto: bool,
    scan_dump: Option<PathBuf>,
    capture_iq: Option<PathBuf>,
    iq_file: Option<PathBuf>,
    amp_on: bool,
    no_log: bool,
    /// `--denoise`: Some(None) = off, Some(Some(m)) = on with method m.
    denoise: Option<Option<etere_dsp::DenoiseMethod>>,
    truth: Option<PathBuf>,
    search: bool,
    iq_start: Option<f64>,
    help: bool,
    tetra_test: bool,
    /// `--tch-*`: traffic options of `--tetra-test`.
    tch: tetratest::TchOptions,
    /// `--digital`: digital decoding for this run (not saved).
    digital: Option<engine::digital::DigitalSetting>,
    dmr_hint: bool,
    /// `--dab-station <sub-channel id>` (`--listen-test`): the DAB+ station chosen.
    dab_station: Option<u8>,
    /// `--tetra-slot <1-4>` (`--listen-test`, feature `tetra-voice`).
    #[cfg(feature = "tetra-voice")]
    tetra_slot: u8,
    #[cfg(feature = "tetra-voice")]
    tetra_hint: bool,
    /// `--right-tab`: screenshot runs, the right-hand panel's tab.
    right_tab: Option<u8>,
    /// `--keys`, `--keys-after`: scripted key presses (screenshot runs).
    keys: Vec<ui::script::ScriptStep>,
    keys_after_s: f32,
    rx_pos: Option<(f64, f64)>,
    /// `--base-map` (`--cartina` of the earlier versions): screenshot runs, the base map forced on or off.
    base_map: Option<bool>,
    digital_panel: Option<bool>,
    test_items: usize,
    export_dir: Option<std::path::PathBuf>,
    adsb_pick: Option<usize>,
    hfdl_pick: Option<usize>,
    lora_pick: Option<usize>,
    /// `--dab-pick`: screenshot runs, row n of the DAB+ table chosen.
    dab_pick: Option<usize>,
    watch_test: Option<f64>,
    watch: Option<String>,
    sim_watch: bool,
    /// `--no-chan-gate`: with --listen-test, decoders fed on every block.
    no_chan_gate: bool,
    /// `--shared-front`: with --listen-test, the small devices' shared front
    /// end on every frequency.
    shared_front: bool,
    /// `--ism-two-centres`: with --scan-test, the second listening centre
    /// emulated on recordings.
    ism_two_centres: bool,
    /// `--watch-on` (window): Watch on once reception runs.
    watch_on: bool,
}

/// `--denoise` value to its settings key: the English names, and the
/// Italian keys of the earlier versions as they are.
fn denoise_key_of(v: &str) -> &str {
    match v.to_ascii_lowercase().as_str() {
        "light" => "leggera",
        "medium" => "media",
        "strong" => "forte",
        "neural" => "neurale",
        _ => v,
    }
}

fn mhz(v: &str) -> Result<f64, String> {
    let mhz: f64 = v.replace(',', ".").parse().map_err(|_| format!("invalid frequency: {v}"))?;
    if !(0.0..=7250.0).contains(&mhz) {
        return Err("frequency outside the range 0-7250 MHz".into());
    }
    Ok(mhz * 1e6)
}

fn parse_args() -> Result<Args, String> {
    let mut a = Args {
        simulate: false,
        selftest: None,
        screenshot: None,
        delay_s: 3.0,
        auto: false,
        auto_after_s: 0.0,
        retune_after: Vec::new(),
        scan: None,
        scan_pick: None,
        scan_apply: false,
        rate: None,
        freq_hz: None,
        vfo_hz: None,
        mode: None,
        autostart: false,
        cycle_test: None,
        filter_hz: 0,
        auto_test: false,
        seconds: 60.0,
        scan_test: None,
        passes: 3,
        threshold: 10.0,
        csv: None,
        settle_test: None,
        listen_test: false,
        wav: None,
        lna: None,
        vga: None,
        bw_hz: None,
        squelch: None,
        squelch_auto: false,
        volume: None,
        allow_amp: false,
        scan_rate: None,
        scan_fft: None,
        scan_frames: None,
        size: None,
        force_stall: None,
        amp_compare: false,
        gain_grid: false,
        after_auto: false,
        scan_dump: None,
        capture_iq: None,
        iq_file: None,
        amp_on: false,
        no_log: false,
        denoise: None,
        truth: None,
        search: false,
        iq_start: None,
        digital: None,
        dmr_hint: false,
        dab_station: None,
        #[cfg(feature = "tetra-voice")]
        tetra_slot: 0,
        #[cfg(feature = "tetra-voice")]
        tetra_hint: false,
        right_tab: None,
        keys: Vec::new(),
        keys_after_s: 1.0,
        rx_pos: None,
        base_map: None,
        digital_panel: None,
        test_items: 0,
        export_dir: None,
        adsb_pick: None,
        hfdl_pick: None,
        lora_pick: None,
        dab_pick: None,
        help: false,
        tetra_test: false,
        tch: tetratest::TchOptions::default(),
        watch_test: None,
        watch: None,
        sim_watch: false,
        no_chan_gate: false,
        shared_front: false,
        ism_two_centres: false,
        watch_on: false,
    };
    let mut it = std::env::args().skip(1);
    while let Some(arg) = it.next() {
        let mut value = |name: &str| it.next().ok_or_else(|| format!("missing value of {name}"));
        match arg.as_str() {
            "--simulate" => a.simulate = true,
            "--autostart" => a.autostart = true,
            "--auto" => a.auto = true,
            "--auto-after" => a.auto_after_s = value("--auto-after")?.parse().map_err(|_| "--auto-after: invalid seconds".to_string())?,
            "--retune-after" => {
                let s = value("--retune-after")?.replace(',', ".").parse().map_err(|_| "--retune-after: invalid seconds".to_string())?;
                let mhz: f64 = value("--retune-after")?.replace(',', ".").parse().map_err(|_| "--retune-after: invalid MHz".to_string())?;
                a.retune_after.push((s, mhz * 1e6));
            }
            "--auto-test" => a.auto_test = true,
            "--search" => a.search = true,
            "--iq-start" => a.iq_start = Some(value("--iq-start")?.replace(',', ".").parse().map_err(|_| "--iq-start: invalid seconds".to_string())?),
            "--amp-compare" => a.amp_compare = true,
            "--gain-grid" => a.gain_grid = true,
            "--after-auto" => a.after_auto = true,
            "--listen-test" => a.listen_test = true,
            "--dmr-hint" => a.dmr_hint = true,
            "--dab-station" => {
                let v = value("--dab-station")?;
                a.dab_station = Some(v.parse().ok().filter(|&n: &u8| n < 64).ok_or(format!("--dab-station: invalid sub-channel: {v} (0-63)"))?);
            }
            #[cfg(feature = "tetra-voice")]
            "--tetra-hint" => a.tetra_hint = true,
            #[cfg(feature = "tetra-voice")]
            "--tetra-slot" => {
                let v = value("--tetra-slot")?;
                a.tetra_slot = v.parse().ok().filter(|s| (1..=4).contains(s)).ok_or_else(|| format!("--tetra-slot: invalid timeslot: {v} (1-4)"))?;
            }
            "--allow-amp" => a.allow_amp = true,
            "--amp-on" => a.amp_on = true,
            "--no-log" => a.no_log = true,
            "--iq-file" => a.iq_file = Some(PathBuf::from(value("--iq-file")?)),
            "--truth" => a.truth = Some(PathBuf::from(value("--truth")?)),
            "--size" => {
                let v = value("--size")?;
                let (w, h) = v.split_once('x').ok_or("size: WIDTHxHEIGHT, e.g. 1600x900")?;
                let (w, h): (f32, f32) = (w.parse().map_err(|_| "invalid width")?, h.parse().map_err(|_| "invalid height")?);
                a.size = Some([w, h]);
            }
            "--wav" => a.wav = Some(PathBuf::from(value("--wav")?)),
            "--bw" => {
                let v = value("--bw")?;
                let k: f32 = v.replace(',', ".").parse().map_err(|_| format!("invalid width: {v}"))?;
                a.bw_hz = Some(k * 1000.0);
            }
            "--squelch" => {
                let v = value("--squelch")?;
                if v.eq_ignore_ascii_case("auto") || v.eq_ignore_ascii_case("hiss") || v.eq_ignore_ascii_case("fruscio") {
                    a.squelch_auto = true;
                } else {
                    a.squelch = Some(v.replace(',', ".").parse().map_err(|_| format!("invalid threshold: {v}"))?);
                }
            }
            "--volume" => {
                let v = value("--volume")?;
                let pct: f32 = v.replace(',', ".").parse().map_err(|_| format!("invalid volume: {v}"))?;
                a.volume = Some((pct / 100.0).clamp(0.0, 1.0));
            }
            "--denoise" => {
                let v = value("--denoise")?;
                a.denoise = Some(if v.eq_ignore_ascii_case("off") {
                    None
                } else if let Some(m) = config::denoise_method(denoise_key_of(&v)) {
                    m
                } else {
                    let pct: f32 = v
                        .replace(',', ".")
                        .parse()
                        .ok()
                        .filter(|p: &f32| (0.0..=100.0).contains(p))
                        .ok_or(format!("invalid noise reduction (off, light, medium, strong, neural or 0-100): {v}"))?;
                    Some(etere_dsp::DenoiseMethod::Spectral(pct / 100.0))
                });
            }
            "--lna" | "--vga" => {
                let v = value(&arg)?;
                let db: u8 = v.parse().map_err(|_| format!("invalid gain: {v}"))?;
                if arg == "--lna" {
                    if db > 40 || !db.is_multiple_of(8) {
                        return Err("LNA: 0-40 dB in steps of 8".into());
                    }
                    a.lna = Some(db);
                } else {
                    if db > 62 || !db.is_multiple_of(2) {
                        return Err("VGA: 0-62 dB in steps of 2".into());
                    }
                    a.vga = Some(db);
                }
            }
            "--scan-rate" => {
                let v = value("--scan-rate")?;
                let ms: f64 = v.replace(',', ".").parse().map_err(|_| format!("invalid rate: {v}"))?;
                let hz = (ms * 1e6).round() as u32;
                // 2 MS/s: only for scans of 2 MS/s recordings (measurements).
                if !config::HW_SAMPLE_RATES.contains(&hz) && hz != 2_000_000 {
                    return Err("scan rates allowed: 8, 10, 12.5, 16, 20 (MS/s; 2 for 2 MS/s recordings)".into());
                }
                a.scan_rate = Some(hz);
            }
            "--scan-fft" => {
                let v = value("--scan-fft")?;
                // A frame must fit in one 64 KiB scan transfer (32768 complex samples).
                let n: usize = v.parse().ok().filter(|n: &usize| config::FFT_SIZES.contains(n) && *n <= 32_768).ok_or(format!("invalid FFT (1024-32768): {v}"))?;
                a.scan_fft = Some(n);
            }
            "--scan-frames" => {
                let v = value("--scan-frames")?;
                a.scan_frames = Some(v.parse().ok().filter(|&n: &u32| (1..=256).contains(&n)).ok_or(format!("invalid averages: {v}"))?);
            }
            "--force-stall" => {
                let v = value("--force-stall")?;
                a.force_stall = Some(v.replace(',', ".").parse().ok().filter(|s: &f64| *s >= 0.0).ok_or(format!("invalid duration: {v}"))?);
            }
            "--scan" => {
                let s = mhz(&value("--scan")?)?;
                let e = mhz(&value("--scan")?)?;
                a.scan = Some((s, e));
            }
            "--scan-pick" => {
                let v = value("--scan-pick")?;
                a.scan_pick = Some(v.parse().ok().filter(|&n: &usize| n >= 1).ok_or(format!("invalid row: {v}"))?);
            }
            "--scan-apply" => a.scan_apply = true,
            "--scan-test" => {
                let s = mhz(&value("--scan-test")?)?;
                let e = mhz(&value("--scan-test")?)?;
                a.scan_test = Some((s, e));
            }
            "--settle-test" => {
                let s = mhz(&value("--settle-test")?)?;
                let e = mhz(&value("--settle-test")?)?;
                a.settle_test = Some((s, e));
            }
            "--seconds" | "--delay" => {
                let v = value(&arg)?;
                let s: f64 = v.replace(',', ".").parse().map_err(|_| format!("invalid duration: {v}"))?;
                if !(0.5..=36_000.0).contains(&s) {
                    return Err("duration out of range".into());
                }
                if arg == "--delay" {
                    a.delay_s = s;
                } else {
                    a.seconds = s;
                }
            }
            "--passes" => {
                let v = value("--passes")?;
                a.passes = v.parse().ok().filter(|&p| p >= 1).ok_or(format!("invalid number of passes: {v}"))?;
            }
            "--threshold" => {
                let v = value("--threshold")?;
                a.threshold = v.replace(',', ".").parse().map_err(|_| format!("invalid threshold: {v}"))?;
            }
            "--csv" => a.csv = Some(PathBuf::from(value("--csv")?)),
            "--scan-dump" => a.scan_dump = Some(PathBuf::from(value("--scan-dump")?)),
            "--capture-iq" => a.capture_iq = Some(PathBuf::from(value("--capture-iq")?)),
            "--filter" => {
                let v = value("--filter")?;
                let mhz: f64 = v.replace(',', ".").parse().map_err(|_| format!("invalid filter: {v}"))?;
                let hz = (mhz * 1e6).round() as u32;
                if !config::BASEBAND_FILTERS.contains(&hz) {
                    return Err("filters allowed (MHz): 1.75 2.5 3.5 5 5.5 6 7 8 9 10 12 14 15 20 24 28".into());
                }
                a.filter_hz = hz;
            }
            "--cycle-test" => {
                let v = value("--cycle-test")?;
                a.cycle_test = Some(v.parse().map_err(|_| format!("invalid number of cycles: {v}"))?);
            }
            "--help" | "-h" | "/?" => a.help = true,
            "--tetra-test" => a.tetra_test = true,
            "--tch-bits" => a.tch.bits = Some(PathBuf::from(value("--tch-bits")?)),
            "--tch-soft" => a.tch.soft = Some(PathBuf::from(value("--tch-soft")?)),
            "--tch-wav" => a.tch.wav = Some(PathBuf::from(value("--tch-wav")?)),
            "--tch-decl" => a.tch.decl = Some(PathBuf::from(value("--tch-decl")?)),
            "--tch-slot" => {
                let v = value("--tch-slot")?;
                a.tch.slot = Some(v.parse().ok().filter(|s| (1..=4).contains(s)).ok_or_else(|| format!("--tch-slot: invalid timeslot: {v} (1-4)"))?);
            }
            "--digital" => {
                let v = value("--digital")?;
                a.digital = Some(engine::digital::DigitalSetting::from_cli(&v).ok_or_else(|| format!("--digital: invalid value: {v} (auto, off, dmr, tetra, dstar, ysf, dpmr, p25, aprs, vdl2, acars, pocsag, flex, telemetry, ais, dsc, ft8, ft4, wspr, psk31, cw, rtty, sstv, fax, hfdl, lora, vor)"))?);
            }
            "--right-tab" => {
                let v = value("--right-tab")?;
                a.right_tab = Some(match v.to_lowercase().as_str() {
                    "favourites" | "preferiti" => 0,
                    "scan" | "scansione" => 1,
                    "digital" | "digitale" => 2,
                    "closed" | "chiuso" => u8::MAX,
                    _ => return Err(format!("--right-tab: invalid value: {v} (favourites, scan, digital, closed)")),
                });
            }
            "--keys" => a.keys = ui::parse_keys(&value("--keys")?)?,
            "--rx-pos" => {
                let v = value("--rx-pos")?;
                let p: Vec<Option<f64>> = v.split(',').map(|x| x.trim().parse().ok()).collect();
                a.rx_pos = match p.as_slice() {
                    [Some(la), Some(lo)] if config::valid_position(*la, *lo) => Some((*la, *lo)),
                    _ => return Err(format!("--rx-pos: invalid position: {v} (e.g. 45.4642,9.19)")),
                };
            }
            "--base-map" | "--cartina" => {
                let v = value(&arg)?;
                a.base_map = Some(match v.to_lowercase().as_str() {
                    "accesa" | "on" => true,
                    "spenta" | "off" => false,
                    _ => return Err(format!("{arg}: invalid value: {v} (on, off)")),
                });
            }
            "--digital-panel" => {
                let v = value("--digital-panel")?;
                a.digital_panel = Some(match v.to_lowercase().as_str() {
                    "aperto" | "open" => true,
                    "chiuso" | "closed" => false,
                    _ => return Err(format!("--digital-panel: invalid value: {v} (open, closed)")),
                });
            }
            "--export-dir" => a.export_dir = Some(std::path::PathBuf::from(value("--export-dir")?)),
            "--sstv-out" => engine::sstv::set_test_out(std::path::PathBuf::from(value("--sstv-out")?)),
            "--sstv-show" => {
                let v = value("--sstv-show")?;
                engine::sstv::set_test_show(v.parse().ok().filter(|&n: &usize| n >= 1).ok_or(format!("--sstv-show: invalid picture: {v}"))?);
            }
            "--sstv-save" => engine::sstv::set_test_save(),
            "--meteor-out" => engine::meteor::set_test_out(std::path::PathBuf::from(value("--meteor-out")?)),
            "--meteor-view" => {
                let v = value("--meteor-view")?;
                let n = match v.to_ascii_lowercase().as_str() {
                    "colour" | "color" => Some(0),
                    x => x.parse().ok().filter(|n: &usize| (1..=6).contains(n)),
                };
                engine::meteor::set_test_view(n.ok_or(format!("--meteor-view: invalid view: {v} (colour, 1-6)"))?);
            }
            "--meteor-show" => {
                let v = value("--meteor-show")?;
                engine::meteor::set_test_show(v.parse().ok().filter(|&n: &usize| n >= 1).ok_or(format!("--meteor-show: invalid pass: {v}"))?);
            }
            "--meteor-save" => engine::meteor::set_test_save(),
            "--hfdl-pick" => {
                let v = value("--hfdl-pick")?;
                a.hfdl_pick = Some(v.parse().ok().filter(|&n: &usize| n >= 1).ok_or(format!("--hfdl-pick: invalid row: {v}"))?);
            }
            "--lora-pick" => {
                let v = value("--lora-pick")?;
                a.lora_pick = Some(v.parse().ok().filter(|&n: &usize| n >= 1).ok_or(format!("--lora-pick: invalid row: {v}"))?);
            }
            "--adsb-pick" => {
                let v = value("--adsb-pick")?;
                a.adsb_pick = Some(v.parse().ok().filter(|&n: &usize| n >= 1).ok_or(format!("--adsb-pick: invalid row: {v}"))?);
            }
            "--dab-pick" => {
                let v = value("--dab-pick")?;
                a.dab_pick = Some(v.parse().ok().filter(|&n: &usize| n >= 1).ok_or(format!("--dab-pick: invalid row: {v}"))?);
            }
            "--test-items" => a.test_items = value("--test-items")?.parse().map_err(|_| "--test-items: invalid number".to_string())?,
            "--keys-after" => {
                let v = value("--keys-after")?;
                a.keys_after_s = v.replace(',', ".").parse().ok().filter(|s: &f32| (0.0..=3600.0).contains(s)).ok_or_else(|| format!("--keys-after: invalid seconds: {v}"))?;
            }
            "--watch-test" => a.watch_test = Some(value("--watch-test")?.replace(',', ".").parse().map_err(|_| "--watch-test: invalid seconds".to_string())?),
            "--watch" => a.watch = Some(value("--watch")?),
            "--sim-watch" => a.sim_watch = true,
            "--no-chan-gate" => a.no_chan_gate = true,
            "--shared-front" => a.shared_front = true,
            "--ism-two-centres" => a.ism_two_centres = true,
            "--watch-on" => a.watch_on = true,
            "--selftest" => {
                let v = value("--selftest")?;
                let s: f64 = v.parse().map_err(|_| format!("invalid duration: {v}"))?;
                if !(0.5..=3600.0).contains(&s) {
                    return Err("the selftest duration goes from 0.5 to 3600 seconds".into());
                }
                a.selftest = Some(s);
            }
            "--screenshot" => a.screenshot = Some(PathBuf::from(value("--screenshot")?)),
            "--rate" => {
                let v = value("--rate")?;
                let ms: f64 = v.replace(',', ".").parse().map_err(|_| format!("invalid rate: {v}"))?;
                let hz = (ms * 1e6).round() as u32;
                if !config::SAMPLE_RATES.contains(&hz) {
                    return Err("rates allowed: 2, 4, 8, 10, 12.5, 16, 20 (MS/s)".into());
                }
                a.rate = Some(hz);
            }
            "--freq" => a.freq_hz = Some(mhz(&value("--freq")?)?.round() as u64),
            "--vfo" => a.vfo_hz = Some(mhz(&value("--vfo")?)?.round() as u64),
            "--mode" => {
                let v = value("--mode")?.to_uppercase();
                a.mode = Some(config::mode_from_name(&v).ok_or("modes allowed: WFM, NFM, AM, USB, LSB")?);
            }
            a if freqcorr::parse_arg(a, &mut value)? || rectest::parse_arg(a, &mut value)? => {}
            other => return Err(format!("unknown option: {other}")),
        }
    }
    Ok(a)
}

fn main() -> ExitCode {
    // DMR decoding of a recording: its own options, no device, no log.
    if std::env::args().any(|a| a == "--data-test") {
        console::attach();
        return datatest::run(&std::env::args().skip(1).collect::<Vec<_>>());
    }
    if std::env::args().any(|a| a == "--adsb-test") {
        console::attach();
        return adsbtest::run(&std::env::args().skip(1).collect::<Vec<_>>());
    }
    if std::env::args().any(|a| a == "--dstar-test") {
        console::attach();
        return dstartest::run(&std::env::args().skip(1).collect::<Vec<_>>());
    }
    if std::env::args().any(|a| a == "--dpmr-test") {
        console::attach();
        return dpmrtest::run(&std::env::args().skip(1).collect::<Vec<_>>());
    }
    if std::env::args().any(|a| a == "--p25-test") {
        console::attach();
        return p25test::run(&std::env::args().skip(1).collect::<Vec<_>>());
    }
    if std::env::args().any(|a| a == "--ysf-test") {
        console::attach();
        return ysftest::run(&std::env::args().skip(1).collect::<Vec<_>>());
    }
    if std::env::args().any(|a| a == "--nx-test") {
        console::attach();
        return nxtest::run(&std::env::args().skip(1).collect::<Vec<_>>());
    }
    if std::env::args().any(|a| a == "--tone-test") {
        console::attach();
        return tonetest::run(&std::env::args().skip(1).collect::<Vec<_>>());
    }
    if std::env::args().any(|a| a == "--dab-test" || a == "--dab-synth") {
        console::attach();
        return dabtest::run(&std::env::args().skip(1).collect::<Vec<_>>());
    }
    if std::env::args().any(|a| a == "--gsm-test") {
        console::attach();
        return gsmtest::run(&std::env::args().skip(1).collect::<Vec<_>>());
    }
    if std::env::args().any(|a| a == "--ism-test") {
        console::attach();
        return ismtest::run(&std::env::args().skip(1).collect::<Vec<_>>());
    }
    if std::env::args().any(|a| a == "--sonde-test") {
        console::attach();
        return sondetest::run(&std::env::args().skip(1).collect::<Vec<_>>());
    }
    if std::env::args().any(|a| a == "--cw-test") {
        console::attach();
        return cwtest::run(&std::env::args().skip(1).collect::<Vec<_>>());
    }
    if std::env::args().any(|a| a == "--rtty-test") {
        console::attach();
        return rttytest::run(&std::env::args().skip(1).collect::<Vec<_>>());
    }
    if std::env::args().any(|a| a == "--meteor-test") {
        console::attach();
        return meteortest::run(&std::env::args().skip(1).collect::<Vec<_>>());
    }
    if std::env::args().any(|a| a == "--rds-test") {
        console::attach();
        return rdstest::run(&std::env::args().skip(1).collect::<Vec<_>>());
    }
    if std::env::args().any(|a| a == "--picture-test") {
        console::attach();
        return picturetest::run(&std::env::args().skip(1).collect::<Vec<_>>());
    }
    if std::env::args().any(|a| a == "--vor-test") {
        console::attach();
        return vortest::run(&std::env::args().skip(1).collect::<Vec<_>>());
    }
    if std::env::args().any(|a| a == "--hfdl-test") {
        console::attach();
        return hfdltest::run(&std::env::args().skip(1).collect::<Vec<_>>());
    }
    if std::env::args().any(|a| a == "--lora-test") {
        console::attach();
        return loratest::run(&std::env::args().skip(1).collect::<Vec<_>>());
    }
    if std::env::args().any(|a| a == "--fax-test") {
        console::attach();
        return faxtest::run(&std::env::args().skip(1).collect::<Vec<_>>());
    }
    if std::env::args().any(|a| a == "--sstv-test" || a == "--sstv-synth") {
        console::attach();
        return sstvtest::run(&std::env::args().skip(1).collect::<Vec<_>>());
    }
    if std::env::args().any(|a| a == "--ft8-test") {
        console::attach();
        return ft8test::run(&std::env::args().skip(1).collect::<Vec<_>>());
    }
    if std::env::args().any(|a| a == "--map-test") {
        console::attach();
        return maptest::run(&std::env::args().skip(1).collect::<Vec<_>>());
    }
    if std::env::args().any(|a| a == "--dmr-test") {
        console::attach();
        return dmrtest::run(&std::env::args().skip(1).collect::<Vec<_>>());
    }
    let args = match parse_args() {
        Ok(a) => a,
        Err(e) => {
            console::attach();
            eprintln!("etere: {e}\n\n{USAGE}");
            return ExitCode::from(2);
        }
    };
    if args.help {
        console::attach();
        print!("{USAGE}");
        return ExitCode::SUCCESS;
    }
    let fail = |msg: &str| {
        console::attach();
        eprintln!("etere: {msg}");
        ExitCode::from(2)
    };
    let kind = match (&args.iq_file, args.simulate) {
        (Some(_), true) => return fail("use --iq-file or --simulate, not both"),
        (Some(_), false) => source::SourceKind::File,
        (None, true) => source::SourceKind::Simulator,
        (None, false) => source::SourceKind::HackRf,
    };
    // The RF amplifier is never switched on from code on the board (only
    // the user, or the safety-checked option): refused before anything opens it.
    if args.amp_on && kind == source::SourceKind::HackRf {
        return fail("--amp-on only applies with --simulate or --iq-file");
    }
    if args.iq_file.is_some() && (args.cycle_test.is_some() || args.capture_iq.is_some() || args.amp_compare || args.gain_grid || args.settle_test.is_some()) {
        return fail("--iq-file does not apply with --cycle-test, --capture-iq, --amp-compare, --gain-grid, --settle-test");
    }
    applog::init(!args.no_log);
    freqcorr::init(kind == source::SourceKind::HackRf);
    if let Some(s) = args.iq_start {
        source::file::set_start_offset(s);
    }
    // The recording a mode uses when it does not choose one (rate, centre,
    // VFO from its metadata).
    let rec = match args.iq_file.as_deref() {
        Some(p) => match source::file::configure(p) {
            Ok(c) => Some(c.pick(args.vfo_hz.or(args.freq_hz).map(|f| f as f64)).clone()),
            Err(e) => {
                applog!("avvio: registrazione non utilizzabile: {e}");
                return fail(&e);
            }
        },
        None => None,
    };
    applog!(
        "Etere {} avviato: {}, sorgente {}{}, campionamento {}, argomenti: {}",
        env!("CARGO_PKG_VERSION"),
        std::env::current_exe().map(|p| p.display().to_string()).unwrap_or_default(),
        kind.label(),
        args.iq_file.as_ref().map(|p| format!(" ({})", p.display())).unwrap_or_default(),
        match (&rec, args.rate) {
            (Some(r), _) => format!("{} MS/s (dalla registrazione)", r.rate as f64 / 1e6),
            (None, Some(r)) => format!("{} MS/s", r as f64 / 1e6),
            (None, None) => "predefinito della modalità (finestra: dalle impostazioni)".into(),
        },
        std::env::args().skip(1).collect::<Vec<_>>().join(" ")
    );
    if let Some(n) = args.cycle_test {
        console::attach();
        return selftest::cycle(n, args.simulate);
    }
    // `--sim-watch`: the simulator's Watch signals, in every mode.
    source::sim::watch::ENABLED.store(args.sim_watch, std::sync::atomic::Ordering::Relaxed);
    // `--no-chan-gate` (listen-test only): every block decoded, as in version 26.
    engine::digital::NO_CHAN_GATE.store(args.no_chan_gate && args.listen_test, std::sync::atomic::Ordering::Relaxed);
    // `--shared-front` (listen-test only): the shared front end everywhere.
    engine::digital::FORCE_SHARED_FRONT.store(args.shared_front && args.listen_test, std::sync::atomic::Ordering::Relaxed);
    // `--ism-two-centres` (scan-test only): second listening centre emulated.
    engine::scan::ISM_TWO_CENTRES.store(args.ism_two_centres && args.scan_test.is_some(), std::sync::atomic::Ordering::Relaxed);
    let opts = testmodes::TestOpts {
        kind,
        rate: rec.as_ref().map_or(args.rate.unwrap_or(8_000_000), |r| r.rate),
        lna: args.lna,
        vga: args.vga,
        allow_amp: args.allow_amp,
        amp_on: args.amp_on,
        seconds: args.seconds,
        force_stall: args.force_stall,
        denoise: args.denoise.flatten(),
        search: args.search,
        wav: if args.auto_test { args.wav.clone() } else { None },
        digital: args.digital.unwrap_or_default(),
        dmr_hint: args.dmr_hint,
        dab_station: args.dab_station,
        #[cfg(feature = "tetra-voice")]
        tetra_slot: args.tetra_slot,
        #[cfg(feature = "tetra-voice")]
        tetra_hint: args.tetra_hint,
        squelch: if args.squelch_auto { Some(None) } else { args.squelch.map(Some) },
        mode: args.mode,
        bw_hz: args.bw_hz,
        retune_after: args.retune_after.clone(),
        watch: match (args.listen_test, args.watch.as_deref()) {
            (true, Some(w)) => match watchtest::parse_list(w) {
                Ok(t) => t,
                Err(e) => return fail(&e),
            },
            _ => Vec::new(),
        },
    };
    // File playback: the VFO defaults to the recording's, the centre is the
    // recorded one.
    let vfo_arg = args.vfo_hz.or(rec.as_ref().map(|r| r.default_vfo()));
    let centre_arg = match &rec {
        Some(r) => Some(r.centre_hz),
        None => args.freq_hz,
    };
    if let Some(code) = rectest::run_cli(&opts, vfo_arg, centre_arg, args.mode, args.squelch) {
        return code;
    }
    if let Some(path) = args.capture_iq.as_deref() {
        console::attach();
        let centre = match (args.freq_hz, args.vfo_hz) {
            (Some(f), _) => f,
            (None, Some(v)) => (v as f64 - tuning::LO_SHIFT_HZ).max(0.0).round() as u64,
            (None, None) => {
                eprintln!("etere: --capture-iq needs --freq or --vfo");
                return ExitCode::from(2);
            }
        };
        return testmodes::capture_iq(path, centre, args.vfo_hz.map(|v| v as f64), args.filter_hz, &opts);
    }
    if args.tetra_test {
        console::attach();
        let (Some(r), Some(vfo)) = (rec.as_ref(), args.vfo_hz) else {
            eprintln!("etere: --tetra-test needs --iq-file <recording> and --vfo <MHz>");
            return ExitCode::from(2);
        };
        return tetratest::run(r, vfo as f64, args.seconds, &args.tch);
    }
    if args.amp_compare || args.gain_grid {
        console::attach();
        let Some(vfo) = args.vfo_hz else {
            eprintln!("etere: the test needs --vfo <MHz>");
            return ExitCode::from(2);
        };
        return ampcompare::run(
            vfo as f64,
            &ampcompare::CompareOpts {
                simulate: args.simulate,
                rate: args.rate.unwrap_or(8_000_000),
                seconds: args.seconds,
                allow_amp: args.allow_amp,
                centre_hz: args.freq_hz.map(|f| f as f64),
                out_dir: args.wav.clone().unwrap_or_else(|| PathBuf::from("listening")),
                grid: args.gain_grid,
                after_auto: args.after_auto,
            },
        );
    }
    if args.auto_test || args.listen_test {
        console::attach();
        let Some(vfo) = vfo_arg else {
            eprintln!("etere: the test needs --vfo <MHz>");
            return ExitCode::from(2);
        };
        if args.listen_test {
            // With --meteor-out and no --wav, the audio goes beside the pictures.
            let meteor_wav = engine::meteor::test_out().map(|p| std::path::PathBuf::from(format!("{}_audio.wav", p.display())));
            return testmodes::listen_test(vfo as f64, rec.as_ref().map(|r| r.centre_hz as f64), &opts, args.wav.as_deref().or(meteor_wav.as_deref()));
        }
        return testmodes::auto_test(vfo as f64, centre_arg.map(|f| f as f64), &opts);
    }
    if let Some((s, e)) = args.scan_test {
        console::attach();
        let mut opts = opts;
        // Without --seconds the passes decide.
        if args.seconds == 60.0 {
            opts.seconds = 36_000.0;
        }
        let sp = testmodes::ScanParams {
            passes: args.passes,
            threshold_db: args.threshold,
            rate: args.scan_rate.unwrap_or(engine::SCAN_RATE),
            fft: args.scan_fft.unwrap_or(engine::SCAN_FFT),
            frames: args.scan_frames.unwrap_or(engine::SCAN_FRAMES),
        };
        if let Some(p) = args.scan_dump.clone() {
            let _ = engine::scan::SCAN_DUMP.set(p);
        }
        return testmodes::scan_test(s, e, sp, &opts, args.csv.as_deref());
    }
    if let Some(seconds) = args.watch_test {
        console::attach();
        let targets = match watchtest::parse_list(args.watch.as_deref().unwrap_or("")) {
            Ok(t) => t,
            Err(e) => return fail(&e),
        };
        let (open_db, hold_s) = (etere_dsp::watch::Config::default().open_db, etere_dsp::watch::Config::default().hold_s as f32);
        return watchtest::run(watchtest::WatchTestArgs { seconds, kind, centre_hz: centre_arg, rate: opts.rate, targets, sim_watch: args.sim_watch, open_db, hold_s });
    }
    if let Some((s, e)) = args.settle_test {
        console::attach();
        return testmodes::settle_test(s, e, args.simulate, 20);
    }
    if let Some(seconds) = args.selftest {
        console::attach();
        return selftest::run(selftest::SelftestArgs {
            seconds,
            kind,
            rate: rec.as_ref().map_or(args.rate.unwrap_or(10_000_000), |r| r.rate),
            center_hz: centre_arg,
            vfo_hz: vfo_arg,
            mode: args.mode,
            bb_filter_hz: args.filter_hz,
            amp: args.amp_on,
            denoise: args.denoise.flatten(),
            digital: args.digital.unwrap_or_default(),
        });
    }
    if args.screenshot.is_some() || engine::verbose() {
        console::attach();
    }
    let truth = match args.truth.as_deref() {
        Some(p) => match std::fs::read_to_string(p) {
            Ok(t) => Some(engine::Truth::parse(&t)),
            Err(e) => return fail(&format!("{}: {e}", p.display())),
        },
        None => None,
    };
    let watch = match args.watch.as_deref() {
        Some(w) => match watchtest::parse_list(w) {
            Ok(t) => t,
            Err(e) => return fail(&e),
        },
        None => Vec::new(),
    };
    if args.screenshot.is_some() {
        if let Some(r) = args.scan_rate {
            engine::TEST_SCAN_RATE.store(r, std::sync::atomic::Ordering::Relaxed);
        }
        if let Some(n) = args.scan_fft {
            engine::TEST_SCAN_FFT.store(n as u32, std::sync::atomic::Ordering::Relaxed);
        }
    }
    ui::run(ui::UiArgs {
        kind,
        recording: rec,
        amp_on: args.amp_on,
        screenshot: args.screenshot,
        delay_s: args.delay_s,
        start_auto: args.auto,
        auto_after_s: args.auto_after_s,
        retune_after: args.retune_after.clone(),
        start_scan: args.scan,
        scan_pick: args.scan_pick,
        scan_apply: args.scan_apply,
        rate: args.rate,
        mode: args.mode,
        vfo_hz: args.vfo_hz,
        autostart: args.autostart,
        size: args.size,
        allow_amp: args.allow_amp,
        bw_hz: args.bw_hz,
        squelch: args.squelch,
        squelch_auto: args.squelch_auto,
        volume: args.volume,
        lna: args.lna,
        vga: args.vga,
        denoise: args.denoise,
        truth,
        digital: args.digital,
        right_tab: args.right_tab,
        keys: args.keys.clone(),
        keys_after_s: args.keys_after_s,
        rx_pos: args.rx_pos,
        base_map: args.base_map,
        digital_panel: args.digital_panel,
        test_items: args.test_items,
        export_dir: args.export_dir.clone(),
        adsb_pick: args.adsb_pick,
        hfdl_pick: args.hfdl_pick,
        lora_pick: args.lora_pick,
        dab_pick: args.dab_pick,
        watch,
        watch_on: args.watch_on,
    })
}
