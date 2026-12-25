use super::synth::{test_picture, transmit, Noise, TxOptions};
use super::*;

fn decode(audio: &[f32], rate: f64, block: usize) -> Vec<Picture> {
    let mut d = SstvDecoder::new(rate);
    let mut ev = Vec::new();
    let mut pics = Vec::new();
    for c in audio.chunks(block) {
        d.process(c, &mut ev);
        for e in ev.drain(..) {
            if let Event::Ended(p) = e {
                pics.push(*p);
            }
        }
    }
    d.flush(&mut ev);
    for e in ev.drain(..) {
        if let Event::Ended(p) = e {
            pics.push(*p);
        }
    }
    pics
}

fn psnr(a: &[u8], b: &[u8], rows: std::ops::Range<usize>, w: usize) -> f64 {
    let r = rows.start * w * 3..rows.end * w * 3;
    let mse = a[r.clone()].iter().zip(&b[r]).map(|(x, y)| (*x as f64 - *y as f64).powi(2)).sum::<f64>() / ((rows.end - rows.start) * w * 3) as f64;
    10.0 * (255.0f64 * 255.0 / mse.max(1e-9)).log10()
}

#[test]
fn martin_m1_by_header() {
    let m = Mode::by_code("M1").unwrap();
    let img = test_picture(m.width, m.height);
    let rate = 12_000.0;
    let a = transmit(m, &img, &TxOptions { rate, ..Default::default() });
    let p = decode(&a, rate, 4096);
    assert_eq!(p.len(), 1);
    let i = &p[0].info;
    assert_eq!((i.mode.code, i.start, i.vis, i.first_line, i.last_line, i.complete), ("M1", Start::Header, Some(44), 1, 256, true));
    assert!(i.tuning_hz.abs() < 5.0 && i.clock_ppm.abs() < 100.0, "{i:?}");
    let q = psnr(&img, &p[0].rgb, 0..256, m.width);
    assert!(q > 30.0, "PSNR {q:.1}");
}

#[test]
fn same_result_however_split() {
    let m = Mode::by_code("R36").unwrap();
    let img = test_picture(m.width, m.height);
    let rate = 11_025.0;
    let a = transmit(m, &img, &TxOptions { rate, offset_hz: 40.0, clock_ppm: 900.0, snr_db: Some(18.0), ..Default::default() });
    let one = decode(&a, rate, a.len());
    let mut d = SstvDecoder::new(rate);
    let mut ev = Vec::new();
    let mut n = Noise::new(3);
    let mut i = 0;
    let mut pics = Vec::new();
    while i < a.len() {
        let len = 1 + (n.gauss().abs() * 900.0) as usize;
        d.process(&a[i..(i + len).min(a.len())], &mut ev);
        i += len;
    }
    d.flush(&mut ev);
    for e in ev {
        if let Event::Ended(p) = e {
            pics.push(*p);
        }
    }
    assert_eq!(one.len(), 1);
    assert_eq!(pics.len(), 1);
    assert_eq!(one[0].rgb, pics[0].rgb);
    assert_eq!(one[0].info.clock_ppm, pics[0].info.clock_ppm);
    let q = psnr(&img, &one[0].rgb, 0..240, m.width);
    // Robot 36 at 18 dB on the detailed test picture: about 18 dB.
    assert!(q > 16.0, "PSNR {q:.1}");
}

#[test]
fn tuning_and_clock_errors_are_measured() {
    let m = Mode::by_code("S1").unwrap();
    let img = test_picture(m.width, m.height);
    let rate = 12_000.0;
    let a = transmit(m, &img, &TxOptions { rate, offset_hz: 60.0, clock_ppm: -1500.0, ..Default::default() });
    let p = decode(&a, rate, 3000);
    assert_eq!(p.len(), 1);
    let i = &p[0].info;
    assert!((i.tuning_hz - 60.0).abs() < 10.0, "{i:?}");
    assert!((i.clock_ppm + 1500.0).abs() < 100.0, "{i:?}");
    assert!(i.complete);
    let q = psnr(&img, &p[0].rgb, 0..256, m.width);
    assert!(q > 28.0, "PSNR {q:.1}");
}

#[test]
fn tuned_in_late_by_rhythm() {
    let m = Mode::by_code("PD50").unwrap();
    let img = test_picture(m.width, m.height);
    let rate = 12_000.0;
    let a = transmit(m, &img, &TxOptions { rate, skip_s: 20.0, ..Default::default() });
    let p = decode(&a, rate, 2048);
    assert_eq!(p.len(), 1);
    let i = &p[0].info;
    assert_eq!((i.start, i.last_line, i.complete), (Start::Rhythm, 256, false));
    // 20 s of 388.16 ms pairs gone (about 103 lines), a few to lock.
    assert!(i.first_line > 100 && i.first_line < 125, "{i:?}");
    let q = psnr(&img, &p[0].rgb, i.first_line + 1..256, m.width);
    assert!(q > 22.0, "PSNR {q:.1}");
}

#[test]
fn nothing_on_noise_or_a_steady_tone() {
    let rate = 12_000.0;
    let mut n = Noise::new(11);
    let noise: Vec<f32> = (0..(60.0 * rate) as usize).map(|_| (0.3 * n.gauss()) as f32).collect();
    assert!(decode(&noise, rate, 4096).is_empty());
    let tone: Vec<f32> = (0..(30.0 * rate) as usize).map(|i| (0.5 * (2.0 * std::f64::consts::PI * 1900.0 * i as f64 / rate).cos()) as f32).collect();
    assert!(decode(&tone, rate, 4096).is_empty());
}
