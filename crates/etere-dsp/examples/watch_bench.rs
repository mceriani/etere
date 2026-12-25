//! Per-frame cost of the channel watch (`etere_dsp::watch`), on real
//! spectrum frames computed from a recording (2 MS/s int8 IQ), and the
//! allocations made per frame (counting allocator).
//!
//! cargo run --release -p etere-dsp --example watch_bench -- <file.iq> [rate] [frames]

use std::alloc::{GlobalAlloc, Layout, System};
use std::io::{Read, Seek, SeekFrom};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Instant;

use etere_dsp::watch::{Channel, Config, Watch};
use etere_dsp::{Spectrum, Window};

struct Counting;
static ALLOCS: AtomicU64 = AtomicU64::new(0);

unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, l: Layout) -> *mut u8 {
        ALLOCS.fetch_add(1, Ordering::Relaxed);
        // SAFETY: forwarded unchanged to the system allocator.
        unsafe { System.alloc(l) }
    }
    unsafe fn dealloc(&self, p: *mut u8, l: Layout) {
        // SAFETY: forwarded unchanged to the system allocator.
        unsafe { System.dealloc(p, l) }
    }
    unsafe fn realloc(&self, p: *mut u8, l: Layout, n: usize) -> *mut u8 {
        ALLOCS.fetch_add(1, Ordering::Relaxed);
        // SAFETY: forwarded unchanged to the system allocator.
        unsafe { System.realloc(p, l, n) }
    }
}

#[global_allocator]
static GLOBAL: Counting = Counting;

/// `n` channels 12.5 kHz wide spread evenly over the watchable part of the
/// band (both sides of the centre, outside the DC guard).
fn channels(n: usize, centre: f64, rate: f64) -> Vec<Channel> {
    let lo = etere_dsp::watch::DC_GUARD_HZ + 5_000.0;
    let hi = etere_dsp::watch::USABLE_FRACTION * rate - 5_000.0;
    let per_side = n.div_ceil(2);
    let step = (hi - lo) / (per_side.max(2) - 1) as f64;
    (0..n)
        .map(|k| {
            let side = if k % 2 == 0 { 1.0 } else { -1.0 };
            let off = lo + (k / 2) as f64 * step;
            Channel { freq_hz: centre + side * off, bandwidth_hz: 12_500.0 }
        })
        .collect()
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let path = args.first().expect("usage: watch_bench <file.iq> [rate] [frames]");
    let rate: f64 = args.get(1).map_or(2e6, |v| v.parse().expect("rate"));
    let frames: usize = args.get(2).map_or(3000, |v| v.parse().expect("frames"));
    let centre = 100e6;
    let mut f = std::fs::File::open(path).expect("open");
    let len = f.metadata().expect("meta").len();
    for fft in [8192usize, 65536] {
        // 64 distinct real frames from across the recording.
        let mut sp = Spectrum::new(fft, Window::BlackmanHarris);
        let mut set: Vec<Vec<f32>> = Vec::new();
        let mut buf = vec![0u8; 2 * fft];
        for k in 0..64u64 {
            let pos = (len / 64 * k) & !1;
            f.seek(SeekFrom::Start(pos)).expect("seek");
            f.read_exact(&mut buf).expect("read");
            let iq: Vec<i8> = buf.iter().map(|&b| b as i8).collect();
            let mut out = Vec::new();
            sp.compute(&iq, &mut out);
            set.push(out);
        }
        for n in [100usize, 10] {
            let mut w = Watch::new(channels(n, centre, rate), Config::default());
            // First frame builds the plan.
            w.frame(&set[0], centre, rate, 0.0);
            let measurable = (0..n).filter(|&k| w.measurable(k)).count();
            // The engine hands the watch the frame the FFT has just written
            // (in cache): copy each one in before timing, as that would.
            let mut live = set[0].clone();
            let mut each: Vec<u32> = Vec::with_capacity(frames);
            let a0 = ALLOCS.load(Ordering::Relaxed);
            let mut total = 0u128;
            let mut max = 0u128;
            for i in 1..=frames {
                live.copy_from_slice(&set[i % set.len()]);
                let t0 = Instant::now();
                w.frame(&live, centre, rate, i as f64 / 30.0);
                let ns = t0.elapsed().as_nanos();
                total += ns;
                max = max.max(ns);
                each.push(ns as u32);
            }
            let allocs = ALLOCS.load(Ordering::Relaxed) - a0;
            each.sort_unstable();
            let median = each[each.len() / 2] as f64 / 1000.0;
            println!(
                "FFT {fft:>5}, {n:>3} channels ({measurable} measurable), {frames} frames: mean {:.1} us, median {median:.1} us, maximum {:.1} us, allocations {allocs}",
                total as f64 / frames as f64 / 1000.0,
                max as f64 / 1000.0
            );
        }
    }
}
