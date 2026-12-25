//! A small test transmitter and the decoder's tests.

use super::detect::{self, tuning_from, ToneMeter, ToneRun, ToneStep};
use super::grid::{Blocks, BLOCK_LINES, COLS};
use super::*;

const RATE: f64 = 12_000.0;

fn noise(seed: u64) -> impl FnMut() -> f64 {
    let mut s = seed;
    move || {
        (0..12)
            .map(|_| {
                s ^= s << 13;
                s ^= s >> 7;
                s ^= s << 17;
                (s >> 11) as f64 / (1u64 << 53) as f64 - 0.5
            })
            .sum()
    }
}

/// White paper with a black frame, grey meridians, slanted curves and black
/// bars; each line starts with the white pulse.
fn chart(lines: usize) -> Vec<u8> {
    let mut g = vec![255u8; lines * WIDTH];
    for y in 0..lines {
        for x in 91..WIDTH {
            let edge = !(97..WIDTH - 6).contains(&x) || y < 4 || y + 4 >= lines;
            let curve = ((x as f64 + 300.0 * (y as f64 / 40.0).sin()) as usize) % 400 < 8;
            let bar = y / 30 % 2 == 1 && x / 90 == 7 + y / 30 % 5;
            if edge || curve || bar {
                g[y * WIDTH + x] = 0;
            } else if (x - 91) % 300 < 3 {
                g[y * WIDTH + x] = 110;
            }
        }
    }
    g
}

/// What to send around the lines.
#[derive(Clone, Copy)]
struct Tx {
    start: bool,
    stop: bool,
    offset_hz: f64,
    ppm: f64,
    /// Noise amplitude (the tone's is 1).
    noise: f64,
    /// Audio before `skip_s` is not sent.
    skip_s: f64,
}

const CLEAN: Tx = Tx { start: true, stop: true, offset_hz: 0.0, ppm: 0.0, noise: 0.05, skip_s: 0.0 };

fn send(grey: &[u8], o: Tx) -> Vec<f32> {
    let mut f: Vec<f64> = Vec::new();
    let alt = |f: &mut Vec<f64>, hz: f64| {
        for i in 0..(5.0 * RATE) as usize {
            f.push(if (i as f64 * hz / RATE).fract() < 0.5 { 2300.0 } else { 1500.0 });
        }
    };
    if o.start {
        alt(&mut f, 300.0);
        let mut ph = vec![0u8; PHASING_LINES * WIDTH];
        ph.as_chunks_mut::<WIDTH>().0.iter_mut().for_each(|l| l[..91].fill(255));
        put(&mut f, &ph, o.ppm);
    }
    put(&mut f, grey, o.ppm);
    if o.stop {
        alt(&mut f, 450.0);
        f.extend(std::iter::repeat_n(1500.0, (3.0 * RATE) as usize));
    }
    let mut n = noise(7);
    let mut a = 0.0f64;
    let x = f.iter().skip((o.skip_s * RATE) as usize);
    x.map(|v| {
        a = (a + 2.0 * std::f64::consts::PI * (v + o.offset_hz) / RATE) % (2.0 * std::f64::consts::PI);
        (0.5 * (a.cos() + o.noise * n())) as f32
    })
    .collect()
}

fn put(f: &mut Vec<f64>, grey: &[u8], ppm: f64) {
    let line = 0.5 * RATE * (1.0 + ppm * 1e-6);
    let lines = grey.len() / WIDTH;
    for i in 0..(lines as f64 * line).round() as usize {
        let p = i as f64 / line;
        let y = (p as usize).min(lines - 1);
        let x = (((p - y as f64) * WIDTH as f64) as usize).min(WIDTH - 1);
        f.push(1500.0 + 800.0 * grey[y * WIDTH + x] as f64 / 255.0);
    }
}

fn receive(x: &[f32], block: usize) -> Vec<FaxPicture> {
    let mut d = FaxDecoder::new(RATE);
    let mut ev = Vec::new();
    for c in x.chunks(block) {
        d.process(c, &mut ev);
    }
    d.flush(&mut ev);
    ev.into_iter()
        .filter_map(|e| match e {
            Event::Ended(p) => Some(p),
            _ => None,
        })
        .collect()
}

/// Root mean square difference of `got` from `sent` starting at its line
/// `from`, moved sideways by the best of a few points.
fn differ(got: &[u8], sent: &[u8], from: usize) -> (f64, i64) {
    let n = (got.len() / WIDTH).min(sent.len() / WIDTH - from);
    (-8i64..=8)
        .map(|s| {
            let mut e = 0.0;
            for y in 0..n {
                for x in 8..WIDTH - 8 {
                    let a = got[y * WIDTH + (x as i64 + s) as usize] as f64;
                    e += (a - sent[(y + from) * WIDTH + x] as f64).powi(2);
                }
            }
            ((e / (n * (WIDTH - 16)) as f64).sqrt(), s)
        })
        .min_by(|a, b| a.0.total_cmp(&b.0))
        .unwrap()
}

#[test]
fn start_and_stop_tones() {
    let rate = 6000.0;
    let block = 600;
    let m = ToneMeter::new(rate, block);
    let tone = |hz: f64, at: usize| -> Vec<u8> {
        (0..block)
            .map(|i| detect::code(if ((at * block + i) as f64 * hz / rate).fract() < 0.5 { 2400.0 } else { 1600.0 }))
            .collect()
    };
    assert_eq!(m.look(&tone(300.0, 3)), (true, false));
    assert_eq!(m.look(&tone(450.0, 3)), (false, true));
    assert_eq!(m.look(&tone(360.0, 3)), (false, false));
    // A pulse on black, and one frequency only.
    let line: Vec<u8> = (0..block).map(|i| detect::code(if i < 150 { 2300.0 } else { 1500.0 })).collect();
    assert_eq!(m.look(&line), (false, false));
    assert_eq!(m.look(&vec![100; block]), (false, false));
    // Heard from block 10 to 59, one block lost on the way.
    let mut r = ToneRun::default();
    let steps: Vec<ToneStep> = (0..70).map(|b| r.step(b, (10..60).contains(&b) && b != 30)).collect();
    assert_eq!(steps[20], ToneStep::Nothing);
    assert_eq!(steps[24], ToneStep::On(10));
    assert_eq!(steps[62], ToneStep::Over(10, 60));
    // A short one is nothing.
    let mut r = ToneRun::default();
    assert!((0..40).map(|b| r.step(b, (10..20).contains(&b))).all(|s| s == ToneStep::Nothing));
}

#[test]
fn tuning_from_black_and_white() {
    let mut h = [0u32; 256];
    for (f, n) in [(2300.0, 900), (1500.0, 200), (1800.0, 150)] {
        for d in -6i32..=6 {
            h[detect::code(f + 120.0 + d as f64 * 6.0) as usize] += n;
        }
    }
    let t = tuning_from(&h).unwrap();
    assert!((t - 120.0).abs() < 5.0, "{t}");
}

#[test]
fn slant_and_pulse_of_drawn_blocks() {
    // 480 lines, each 37 ppm long, of a chart with its pulse at column 200.
    let ppm = 37.0;
    let mut b = Blocks::default();
    for k in 0..60 {
        let drift = ppm * 1e-6 * COLS as f64 * ((k * BLOCK_LINES) as f64 + BLOCK_LINES as f64 / 2.0);
        let row: Vec<u8> = (0..COLS)
            .map(|c| {
                let x = (c as f64 - drift - 200.0).round().rem_euclid(COLS as f64) as usize;
                let curve = (x + 13 * k) % 300 < 5 && x > 50;
                if (45..48).contains(&x) || x >= COLS - 3 || curve { 50 } else { 200 }
            })
            .collect();
        b.push(&row);
    }
    let c = b.measure(0.0, grid::WIDE_PPM, 0.0).unwrap();
    assert!(c.sure && (c.ppm - ppm).abs() < 1.5, "{c:?}");
    let p = b.pulse(c.ppm, 50.0, 200.0).unwrap();
    assert!((p - 200.0).abs() < 2.0, "{p}");
    // Without the pulse's own edges there is nothing to align to.
    let mut b = Blocks::default();
    for _ in 0..20 {
        b.push(&(0..COLS).map(|c| if c % 300 < 4 { 50 } else { 200 }).collect::<Vec<u8>>());
    }
    assert!(b.pulse(0.0, 50.0, 200.0).is_none());
}

#[test]
fn whole_chart_round_trip() {
    let sent = chart(120);
    let x = send(&sent, Tx { offset_hz: 90.0, ppm: 45.0, ..CLEAN });
    let p = receive(&x, 600);
    assert_eq!(p.len(), 1);
    let i = &p[0].info;
    assert_eq!((i.start, i.lines, i.aligned, i.complete), (Start::Start, 120, true, true));
    assert!((i.tuning_hz - 90.0).abs() < 8.0 && (i.clock_ppm - 45.0).abs() < 5.0, "{i:?}");
    let (e, s) = differ(&p[0].grey, &sent, 0);
    assert!(e < 40.0 && s.abs() <= 2, "{e} {s}");
    // The same whatever the blocks.
    let q = receive(&x, 7919);
    assert_eq!((&q[0].info, &q[0].grey), (&p[0].info, &p[0].grey));
}

#[test]
fn phasing_gives_the_line_start() {
    // No stop tone and no pulse in the picture lines: only the phasing says
    // where a line starts, and the signal just goes.
    let mut sent = chart(80);
    sent.as_chunks_mut::<WIDTH>().0.iter_mut().for_each(|l| l[..91].fill(0));
    let mut x = send(&sent, Tx { stop: false, ..CLEAN });
    let mut n = noise(3);
    x.extend((0..(35.0 * RATE) as usize).map(|_| 0.3 * n() as f32));
    let p = receive(&x, 600);
    assert_eq!(p.len(), 1);
    let i = &p[0].info;
    assert!(i.aligned && !i.complete && i.start == Start::Start && (78..=84).contains(&i.lines), "{i:?}");
    let (e, s) = differ(&p[0].grey, &sent, 0);
    assert!(e < 40.0 && s.abs() <= 2, "{e} {s}");
}

#[test]
fn phasing_lost_after_a_few_lines() {
    // The start tone and 7 phasing lines, then the signal goes; a minute
    // later another chart is under way.
    let sent = chart(120);
    let mut x = send(&sent, CLEAN);
    x.truncate((8.5 * RATE) as usize);
    let mut n = noise(5);
    x.extend((0..(60.0 * RATE) as usize).map(|_| 0.3 * n() as f32));
    let mut d = FaxDecoder::new(RATE);
    for c in x.chunks(600) {
        d.process(c, &mut Vec::new());
    }
    assert!(!d.receiving(), "still waiting for phasing lines, {} bytes", d.heap_bytes());
    x.extend(send(&sent, Tx { skip_s: 55.2, ..CLEAN }));
    let p = receive(&x, 600);
    assert_eq!(p.len(), 1);
    let i = &p[0].info;
    assert!(i.start == Start::Late && i.aligned && i.complete && (78..=80).contains(&i.lines), "{i:?}");
}

#[test]
fn tuned_in_the_middle() {
    let sent = chart(120);
    // 5 s of start tone, 30 of phasing, 20.2 of the chart are missing.
    let p = receive(&send(&sent, Tx { offset_hz: -60.0, skip_s: 55.2, ..CLEAN }), 600);
    assert_eq!(p.len(), 1);
    let i = &p[0].info;
    assert!(i.start == Start::Late && i.aligned && i.complete && (78..=80).contains(&i.lines), "{i:?}");
    assert!((i.tuning_hz + 60.0).abs() < 12.0, "{i:?}");
    let (e, s) = differ(&p[0].grey, &sent, 120 - i.lines);
    assert!(e < 40.0 && s.abs() <= 3, "{e} {s}");
}

#[test]
fn nothing_on_other_signals() {
    let secs = |s: f64| (s * RATE) as usize;
    let mut n = noise(11);
    let hiss: Vec<f32> = (0..secs(60.0)).map(|_| 0.2 * n() as f32).collect();
    assert!(receive(&hiss, 600).is_empty());
    let fm = |f: &dyn Fn(f64) -> f64| -> Vec<f32> {
        let mut a = 0.0f64;
        (0..secs(60.0))
            .map(|i| {
                a += 2.0 * std::f64::consts::PI * f(i as f64 / RATE) / RATE;
                (0.5 * a.cos()) as f32
            })
            .collect()
    };
    assert!(receive(&fm(&|_| 1900.0), 600).is_empty());
    // A teleprinter repeating itself every 0.1 s (so every 0.5 s too).
    assert!(receive(&fm(&|t| if (t * 10.0).fract() < 0.3 { 1700.0 } else { 2150.0 }), 600).is_empty());
    // Picture lines of another length (SSTV's 446 ms).
    assert!(receive(&fm(&|t| if (t / 0.446).fract() < 0.1 { 1500.0 } else { 1900.0 + 300.0 * ((t / 0.446).fract() * 9.0).sin() }), 600).is_empty());
}
