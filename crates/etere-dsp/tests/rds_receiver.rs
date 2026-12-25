//! RDS through the whole receiver: IQ in (a synthesised stereo FM station
//! with RDS), the user's WFM width set narrow (110 kHz) or wide (180 kHz).
//! The decoder must return the station's PI, PS and RadioText exactly, and
//! the receiver's audio must be bit-identical with and without the decoder.

use etere_dsp::rds::{RdsEncoder, RdsShaper, SHAPER_PER_HALF};
use etere_dsp::{Mode, Receiver};
use std::f64::consts::PI;

const PI_CODE: u16 = 0xA2B4;
const PS: &str = "RADIO 1 ";
const RT: &str = "Music and news twenty-four hours a day, every day";

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> f64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        (self.0 >> 11) as f64 / (1u64 << 53) as f64
    }
    /// Approximately Gaussian, unit variance (sum of 4 uniforms).
    fn gauss(&mut self) -> f64 {
        (self.next() + self.next() + self.next() + self.next() - 2.0) * 3f64.sqrt()
    }
}

/// Stereo FM station (75 kHz deviation): audio tones up to 15 kHz, pilot,
/// L-R on 38 kHz, RDS at 3 kHz peak deviation; complex noise for an RF S/R
/// of `snr_db` in 200 kHz.
struct Station {
    fs: f64,
    offset: f64,
    n: u64,
    phase: f64,
    /// Phasors (re, im, rotation re, rotation im), amplitude, L-R or not.
    tones: Vec<([f64; 4], f64, bool)>,
    /// 19, 38 and 57 kHz phasors.
    subs: [[f64; 4]; 3],
    shaper: RdsShaper,
    env: (f32, f32, f64),
    env_step: f64,
    rng: Rng,
    sigma: f64,
}

impl Station {
    fn new(fs: f64, offset: f64, snr_db: f64) -> Self {
        let mut rng = Rng(0x1234_5678_9ABC_DEF1);
        let phasor = |f: f64, ph: f64| {
            let w = 2.0 * PI * f / fs;
            [ph.cos(), ph.sin(), w.cos(), w.sin()]
        };
        let tones = (0..12)
            .map(|i| (phasor(60.0 + rng.next() * 14_900.0, rng.next() * 2.0 * PI), 0.4 / 6.0, i % 2 == 1))
            .collect();
        let subs = [phasor(19_000.0, 0.0), phasor(38_000.0, 0.0), phasor(57_000.0, 0.0)];
        let mut shaper = RdsShaper::new(RdsEncoder::new(PI_CODE, PS, RT, 5));
        let env = (shaper.next_point(), shaper.next_point(), 0.0);
        // Carrier amplitude 0.5 (of 1 = full scale): power 0.25; noise in
        // 200 kHz of fs.
        let sigma = (0.25 / 10f64.powf(snr_db / 10.0) * fs / 200_000.0 / 2.0).sqrt();
        Station { fs, offset, n: 0, phase: 0.0, tones, subs, shaper, env, env_step: 2375.0 * SHAPER_PER_HALF as f64 / fs, rng, sigma }
    }

    fn fill(&mut self, out: &mut [i8]) {
        fn turn(p: &mut [f64; 4]) -> f64 {
            let v = p[0];
            let r = p[0] * p[2] - p[1] * p[3];
            p[1] = p[0] * p[3] + p[1] * p[2];
            p[0] = r;
            v
        }
        for p in out.as_chunks_mut::<2>().0 {
            let (mut l_plus_r, mut l_minus_r) = (0.0, 0.0);
            for (ph, a, diff) in self.tones.iter_mut() {
                let v = *a * turn(ph);
                if *diff {
                    l_minus_r += v;
                } else {
                    l_plus_r += v;
                }
            }
            let [s19, s38, s57] = &mut self.subs;
            let (c19, c38, c57) = (turn(s19), turn(s38), turn(s57));
            let (e0, e1, pos) = self.env;
            let env = e0 as f64 + (e1 - e0) as f64 * pos;
            let mpx = l_plus_r + l_minus_r * c38 + 0.09 * c19 + 0.04 * env * c57;
            let mut pos = pos + self.env_step;
            let (mut e0, mut e1) = (e0, e1);
            while pos >= 1.0 {
                pos -= 1.0;
                e0 = e1;
                e1 = self.shaper.next_point();
            }
            self.env = (e0, e1, pos);
            self.phase = (self.phase + 2.0 * PI * (self.offset + 75_000.0 * mpx) / self.fs).rem_euclid(2.0 * PI);
            let i = 0.5 * self.phase.cos() + self.sigma * self.rng.gauss();
            let q = 0.5 * self.phase.sin() + self.sigma * self.rng.gauss();
            p[0] = (i * 128.0).round().clamp(-128.0, 127.0) as i8;
            p[1] = (q * 128.0).round().clamp(-128.0, 127.0) as i8;
            self.n += 1;
            if self.n.is_multiple_of(4096) {
                for p in self.tones.iter_mut().map(|t| &mut t.0).chain(self.subs.iter_mut()) {
                    let m = (p[0] * p[0] + p[1] * p[1]).sqrt();
                    p[0] /= m;
                    p[1] /= m;
                }
            }
        }
    }
}

/// Returns the seconds of signal it took to decode everything exactly.
fn run(rate: u32, offset: f64, bandwidth: f32, seconds: f64) -> f64 {
    let make = |rds: bool| {
        let mut r = Receiver::new(rate);
        r.set_rds(rds);
        r.set_mode(Mode::Wfm);
        r.set_bandwidth(bandwidth);
        r.set_offset(offset);
        r
    };
    let mut with = make(true);
    let mut without = make(false);
    assert_eq!(with.bandwidth(), bandwidth);
    assert!(without.rds().is_none());
    let mut st = Station::new(rate as f64, offset, 30.0);
    let mut iq = vec![0i8; 2 * 65_536];
    let (mut a, mut b) = (Vec::new(), Vec::new());
    let mut t = 0.0;
    let mut decoded = None;
    while t < seconds {
        st.fill(&mut iq);
        a.clear();
        b.clear();
        with.process(&iq, &mut a);
        without.process(&iq, &mut b);
        assert_eq!(a.len(), b.len());
        assert!(a.iter().zip(&b).all(|(x, y)| x.to_bits() == y.to_bits()), "audio differs with RDS on");
        t += 65_536.0 / rate as f64;
        let d = with.rds().expect("RDS decoder in WFM");
        if let Some(pi) = d.pi() {
            assert_eq!(pi, PI_CODE);
        }
        if let Some(ps) = d.ps() {
            assert_eq!(ps, PS);
        }
        if decoded.is_none() && d.pi().is_some() && d.ps().is_some() && d.radiotext() == RT {
            decoded = Some(t);
        }
    }
    let d = with.rds().unwrap();
    eprintln!(
        "{} MS/s, width {} kHz: decoded after {:?} s; PI {:04X?} PS {:?} RT {:?}, {} of {} blocks valid",
        rate as f64 / 1e6,
        bandwidth / 1e3,
        decoded,
        d.pi(),
        d.ps(),
        d.radiotext(),
        d.good_blocks(),
        d.total_blocks()
    );
    decoded.unwrap_or_else(|| panic!("not decoded in {seconds} s"))
}

#[test]
fn rds_through_receiver_narrow_and_wide_width() {
    run(2_000_000, 300_000.0, 110_000.0, 8.0);
    run(2_000_000, 300_000.0, 180_000.0, 8.0);
}

#[test]
fn rds_through_receiver_at_12_5_msps() {
    run(12_500_000, -2_100_000.0, 110_000.0, 6.0);
}

#[test]
fn no_rds_decoder_outside_wfm() {
    let mut r = Receiver::new(2_000_000);
    r.set_mode(Mode::Wfm);
    assert!(r.rds().is_some());
    r.set_mode(Mode::Nfm);
    assert!(r.rds().is_none());
    r.set_mode(Mode::Wfm);
    assert!(r.rds().is_some());
}
