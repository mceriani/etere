//! The small devices on the tuned frequency: a slice of ~250 kS/s around
//! the VFO (made by the caller, e.g. a [`crate::Ddc`]) goes through the
//! burst detector and the decoders; only the messages whose decoded centre
//! lies within [`TUNED_HALF_HZ`] of the VFO are kept.
//!
//! The slice carries the receiver's DC spike as a tone at a known
//! frequency (hardware centre - VFO): its amplitude is tracked and
//! subtracted. The slice is then turned into 8-bit IQ at a gain fixed from
//! the first noise (about [`SLICE_SIGMA`] counts rms), for the detector,
//! which runs in `dc_free` mode.

use super::proto::Message;
use super::{BurstReport, IsmConfig, IsmReceiver};
use crate::Complex32;

/// Target rate of the slice (Hz): it holds +-25 kHz of centre error plus
/// half of a 100 kHz burst inside the DDC's alias-free +-0.4 passband.
pub const SLICE_RATE: f64 = 250e3;
/// A message belongs to the tuned frequency when its decoded centre is
/// within this of the VFO (Hz).
pub const TUNED_HALF_HZ: f64 = 25e3;
/// Bursts are analysed only when the detector's centre is within this of
/// the VFO (Hz).
pub const ANALYSE_HALF_HZ: f64 = 30e3;
/// Noise level (counts per component) the slice gain aims at.
pub const SLICE_SIGMA: f32 = 4.0;
/// Noise used to fix the gain (s), after three time constants of the DC estimate.
const GAIN_S: f64 = 0.05;
/// Time constant of the DC-tone estimate (s).
const DC_TAU_S: f64 = 0.1;
/// Gain limits.
const GAIN_MIN: f32 = 1.0;
const GAIN_MAX: f32 = 256.0;

/// The two ISM bands of the small devices (433.05-434.79, 868-870 MHz).
pub fn in_band(hz: f64) -> bool {
    (433.05e6..=434.79e6).contains(&hz) || (868.0e6..=870.0e6).contains(&hz)
}

/// A remote control, key fob or alarm sensor: only its type and the last
/// two hex digits of its code are ever shown.
pub fn is_remote(protocol: &str) -> bool {
    protocol == super::proto::keeloq::NAME || protocol == super::proto::ev1527::NAME
}

/// A device whose identifier is never shown in full (remote controls, tyre
/// sensors: only the last two hex digits, "…A0"; meters: the last two
/// digits, "…78").
pub fn hides_id(protocol: &str) -> bool {
    is_remote(protocol) || super::proto::tpms::is_tyre(protocol) || super::proto::wmbus::is_wmbus(protocol)
}

/// The device a message comes from, as the window and the scan name it:
/// "termometro Oregon", "dati «jack»", "telecomando …A0",
/// "pacchetti dati (CC1101)".
pub fn device_name(m: &Message) -> String {
    name_for(m.protocol, &m.id)
}

/// [`device_name`] from the protocol and the identifier (remotes: "…A0").
pub fn name_for(p: &str, id: &str) -> String {
    use super::proto::*;
    if is_remote(p) {
        return format!("remote control {id}");
    }
    let name = match p {
        _ if p == oregon::NAME_V1 || p == oregon::NAME_V21 || p == oregon::NAME_V3 => "Oregon thermometer",
        _ if p == jack::NAME => "«jack» data",
        _ if p == cc1101::NAME => "data packets (CC1101)",
        _ if p == nexus::NAME => "Nexus thermo-hygrometer",
        _ if p == lacrosse::NAME => "LaCrosse thermometer",
        _ if p == fineoffset::NAME_WH2 => "Fine Offset thermometer",
        _ if p == fineoffset::NAME_WH1080 => "Fine Offset weather station",
        _ if wmbus::is_wmbus(p) => "meter (Wireless M-Bus)",
        _ => p,
    };
    name.to_string()
}

/// Measured fields (they change from burst to burst without the content
/// changing): never part of the shown data.
fn measured(k: &str) -> bool {
    matches!(k, "speed" | "duration" | "PN9 whitening")
}

/// The fields a message may show (remotes: only whether the content was
/// decoded; its code bits never).
fn shown_fields(m: &Message) -> impl Iterator<Item = &(&'static str, String)> {
    let remote = is_remote(m.protocol);
    m.fields.iter().filter(move |(k, _)| !measured(k) && (!remote || *k == "content"))
}

/// The data of the header line: "channel 2 · 21.4 °C" (values only for
/// temperature, humidity and content; the battery only when low).
pub fn header_data(m: &Message) -> String {
    let mut parts: Vec<String> = Vec::new();
    if super::proto::wmbus::is_wmbus(m.protocol) {
        // Meters: device type, status, manufacturer, content label, the first two readings.
        let mut readings = 0;
        for (k, v) in shown_fields(m) {
            match *k {
                "device" | "content" => parts.push(v.clone()),
                "status" | "manufacturer" => parts.push(format!("{k} {v}")),
                _ if super::proto::wmbus::is_reading(k) && readings < 2 => {
                    readings += 1;
                    parts.push(format!("{k} {v}"));
                }
                _ => {}
            }
        }
        return parts.join(" · ");
    }
    for (k, v) in shown_fields(m) {
        match *k {
            "pressure" | "temperature" | "humidity" | "content" => parts.push(v.clone()),
            "battery" if v == "ok" => {}
            "battery" => parts.push(format!("battery {v}")),
            "byte 1-3" | "byte 4-9" | "data" | "model" | "buttons" => {}
            _ => parts.push(format!("{k} {v}")),
        }
    }
    parts.join(" · ")
}

/// The whole data of a message, for its row in the window: every field
/// but the measured ones ("channel 2, temperature 21.4 °C, battery ok").
pub fn message_text(m: &Message) -> String {
    let f: Vec<String> = shown_fields(m).map(|(k, v)| format!("{k} {v}")).collect();
    if f.is_empty() {
        "content not decoded".to_string()
    } else {
        f.join(", ")
    }
}

/// Why the message is trusted: "verified: CRC-16",
/// "verified: 3 identical repeats".
pub fn trust(m: &Message) -> String {
    format!("verified: {}", m.validation)
}

/// Whether a DC spike `dc_hz` from the slice centre falls inside a slice
/// of `rate` (with a small margin for the filter's edge).
fn dc_inside(dc_hz: f64, rate: f64) -> bool {
    dc_hz.abs() < 0.48 * rate
}

/// Removes the DC tone, quantises, decodes.
pub struct Tuned {
    rx: IsmReceiver,
    vfo_hz: f64,
    rate: f64,
    gain: Option<f32>,
    hold: Vec<Complex32>,
    tmp: Vec<Complex32>,
    ib: Vec<i8>,
    reports: Vec<BurstReport>,
    dc_rot: (f64, f64),
    dc_step: (f64, f64),
    dc_est: (f64, f64),
    dc_alpha: f64,
    /// The DC spike lies inside the slice (otherwise there is nothing to
    /// remove, and the tone estimate would alias onto the slice).
    dc_inside: bool,
    /// Samples clipped by the i8 conversion, and samples converted.
    pub clipped: u64,
    pub samples: u64,
}

impl Tuned {
    /// `rate`: slice rate; `vfo_hz`: the tuned frequency (slice centre);
    /// `dc_hz`: where the receiver's DC spike sits in the slice (hardware
    /// centre - VFO, Hz).
    pub fn new(rate: f64, vfo_hz: f64, dc_hz: f64) -> Tuned {
        Self::with_gain(rate, vfo_hz, dc_hz, None)
    }

    /// With a fixed gain (None: automatic).
    pub fn with_gain(rate: f64, vfo_hz: f64, dc_hz: f64, gain: Option<f32>) -> Tuned {
        let mut c = IsmConfig::new(rate, vfo_hz);
        c.detect.dc_free = true;
        c.analyse_within_hz = Some(ANALYSE_HALF_HZ);
        // The tone at dc_hz is brought to 0 Hz by exp(-j w n).
        let w = -2.0 * std::f64::consts::PI * dc_hz / rate;
        Tuned {
            rx: IsmReceiver::new(c),
            vfo_hz,
            rate,
            gain,
            hold: Vec::new(),
            tmp: Vec::new(),
            ib: Vec::new(),
            reports: Vec::new(),
            dc_rot: (1.0, 0.0),
            dc_step: (w.cos(), w.sin()),
            dc_est: (0.0, 0.0),
            dc_alpha: 1.0 / (DC_TAU_S * rate),
            dc_inside: dc_inside(dc_hz, rate),
            clipped: 0,
            samples: 0,
        }
    }

    pub fn rate(&self) -> f64 {
        self.rate
    }

    /// The VFO moved by a small step (the slice follows it): new slice
    /// centre and new place of the DC spike; the DC estimate starts again.
    pub fn retune(&mut self, vfo_hz: f64, dc_hz: f64) {
        if vfo_hz == self.vfo_hz {
            return;
        }
        let w = -2.0 * std::f64::consts::PI * dc_hz / self.rate;
        self.dc_step = (w.cos(), w.sin());
        self.dc_est = (0.0, 0.0);
        self.dc_inside = dc_inside(dc_hz, self.rate);
        self.vfo_hz = vfo_hz;
        self.rx.set_centre(vfo_hz);
    }

    pub fn gain(&self) -> Option<f32> {
        self.gain
    }

    pub fn receiver(&self) -> &IsmReceiver {
        &self.rx
    }

    /// One block of the slice; appends the bursts (all) to `bursts` when
    /// given, and the tuned frequency's messages to `out`.
    pub fn process(&mut self, x: &[Complex32], out: &mut Vec<Message>, bursts: Option<&mut Vec<BurstReport>>) {
        self.tmp.clear();
        self.tmp.extend_from_slice(x);
        self.remove_dc();
        if self.gain.is_none() {
            self.hold.extend_from_slice(&self.tmp);
            if (self.hold.len() as f64) < (3.0 * DC_TAU_S + GAIN_S) * self.rate {
                return;
            }
            let last = &self.hold[self.hold.len() - (GAIN_S * self.rate) as usize..];
            let p: f64 = last.iter().map(|z| z.norm_sqr() as f64).sum::<f64>() / last.len() as f64;
            let sigma = ((p / 2.0).sqrt() * 128.0) as f32;
            self.gain = Some((SLICE_SIGMA / sigma.max(1e-6)).clamp(GAIN_MIN, GAIN_MAX));
            self.tmp = std::mem::take(&mut self.hold);
        }
        let g = 128.0 * self.gain.unwrap_or(1.0);
        self.ib.clear();
        for z in &self.tmp {
            for v in [z.re * g, z.im * g] {
                let r = v.round();
                if !(-128.0..=127.0).contains(&r) {
                    self.clipped += 1;
                }
                self.ib.push(r.clamp(-128.0, 127.0) as i8);
            }
        }
        self.samples += self.tmp.len() as u64;
        self.reports.clear();
        self.rx.process_iq(&self.ib, &mut self.reports);
        self.collect(out, bursts);
    }

    /// End of stream: closes the bursts in progress.
    pub fn flush(&mut self, out: &mut Vec<Message>, bursts: Option<&mut Vec<BurstReport>>) {
        self.reports.clear();
        self.rx.flush(&mut self.reports);
        self.collect(out, bursts);
    }

    fn collect(&mut self, out: &mut Vec<Message>, bursts: Option<&mut Vec<BurstReport>>) {
        for b in &self.reports {
            out.extend(b.messages.iter().filter(|m| (m.freq_hz - self.vfo_hz).abs() <= TUNED_HALF_HZ).cloned());
        }
        if let Some(v) = bursts {
            v.append(&mut self.reports);
        }
    }

    /// Removes the DC tone from `tmp`.
    fn remove_dc(&mut self) {
        if !self.dc_inside {
            return;
        }
        let (sr, si) = self.dc_step;
        let (mut cr, mut ci) = self.dc_rot;
        let (mut er, mut ei) = self.dc_est;
        let a = self.dc_alpha;
        for z in &mut self.tmp {
            // Bring the tone to 0 Hz: z * rot.
            let (zr, zi) = (z.re as f64, z.im as f64);
            let (br, bi) = (zr * cr - zi * ci, zr * ci + zi * cr);
            er += a * (br - er);
            ei += a * (bi - ei);
            // Subtract est * conj(rot).
            z.re = (zr - (er * cr + ei * ci)) as f32;
            z.im = (zi - (ei * cr - er * ci)) as f32;
            let nr = cr * sr - ci * si;
            ci = cr * si + ci * sr;
            cr = nr;
        }
        let m = (cr * cr + ci * ci).sqrt();
        self.dc_rot = (cr / m, ci / m);
        self.dc_est = (er, ei);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bands() {
        assert!(in_band(433.92e6) && in_band(868.3e6) && in_band(869.525e6));
        assert!(!in_band(433.0e6) && !in_band(434.8e6) && !in_band(867.99e6) && !in_band(172.7e6));
    }

    #[test]
    fn names_and_masking() {
        use super::super::proto::{keeloq, oregon};
        let m = |protocol: &'static str, id: &str, fields: Vec<(&'static str, String)>| Message {
            time: 0.0,
            freq_hz: 433.92e6,
            protocol,
            synthetic_only: false,
            id: id.into(),
            fields,
            validation: "checksum".into(),
            level_db: 20.0,
            raw: vec![0x12, 0x34, 0x56],
        };
        let o = m(oregon::NAME_V1, "3", vec![("channel", "2".into()), ("temperature", "21.4 °C".into()), ("battery", "ok".into())]);
        assert_eq!(device_name(&o), "Oregon thermometer");
        assert_eq!(header_data(&o), "channel 2 · 21.4 °C");
        assert_eq!(message_text(&o), "channel 2, temperature 21.4 °C, battery ok");
        assert_eq!(trust(&o), "verified: checksum");
        let k = m(keeloq::NAME, "…5C", vec![("buttons", "0010".into()), ("battery", "ok".into()), ("content", "not decoded".into())]);
        assert_eq!(device_name(&k), "remote control …5C");
        assert_eq!(header_data(&k), "not decoded");
        assert_eq!(message_text(&k), "content not decoded");
    }

    #[test]
    fn dc_tone_is_removed() {
        let rate = 250e3;
        let dc = -60e3;
        let mut t = Tuned::with_gain(rate, 434e6, dc, Some(10.0));
        let n = 200_000;
        let x: Vec<Complex32> = (0..n).map(|i| Complex32::from_polar(0.05, (2.0 * std::f64::consts::PI * dc * i as f64 / rate) as f32)).collect();
        t.tmp = x;
        t.remove_dc();
        let p: f32 = t.tmp[n / 2..].iter().map(|z| z.norm_sqr()).sum::<f32>() / (n / 2) as f32;
        assert!(10.0 * (p / 0.0025).log10() < -30.0, "residual {} dB", 10.0 * (p / 0.0025).log10());
    }
}

#[cfg(test)]
mod path_tests {
    use super::*;
    use crate::ism::{gen, synth};

    /// A frame exactly on the VFO with the DC spike outside the slice
    /// (8 MS/s, hardware centre 250 kHz away): decoded. The DC removal
    /// must not act then (its tone would alias onto 0 Hz of the slice).
    #[test]
    fn frame_on_vfo_with_dc_outside_slice() {
        let rate = 8e6;
        let mut rng = synth::Rng(77);
        let f = gen::make("oregon1", &mut rng).unwrap();
        let noise = 4.0;
        let amp = synth::amplitude_for(25.0, noise, f.bw_hz.max(20e3), rate);
        let mut sc = synth::Scene::new(rate, 1.0 + f.secs + 0.4);
        gen::place(&mut sc, &f, 1.0, 250e3, amp);
        let sig = sc.to_iq(noise, &mut rng);
        let mut ddc = crate::Ddc::new(rate, SLICE_RATE, 250e3);
        let mut t = Tuned::new(ddc.output_rate(), 433.92e6, -250e3);
        let mut out = Vec::new();
        let mut buf = Vec::new();
        for c in sig.chunks(2 * 131_072) {
            buf.clear();
            ddc.process(c, &mut buf);
            t.process(&buf, &mut out, None);
        }
        t.flush(&mut out, None);
        assert!(!out.is_empty());
    }
}
