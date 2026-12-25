//! Damaged copies of the map file: truncated and bit-flipped. Every copy
//! must give views or an error value: no panic, no allocation above 64 MB,
//! each copy done in under 1 s.
//!
//! The counting allocator below is test-only code (the crate itself has no
//! `unsafe`).

use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::{Duration, Instant};

use etere_map::{Map, ViewSpec, BUILTIN};

struct Counting;

static LARGEST: AtomicUsize = AtomicUsize::new(0);

unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, l: Layout) -> *mut u8 {
        LARGEST.fetch_max(l.size(), Ordering::Relaxed);
        unsafe { System.alloc(l) }
    }
    unsafe fn dealloc(&self, p: *mut u8, l: Layout) {
        unsafe { System.dealloc(p, l) }
    }
    unsafe fn realloc(&self, p: *mut u8, l: Layout, new: usize) -> *mut u8 {
        LARGEST.fetch_max(new, Ordering::Relaxed);
        unsafe { System.realloc(p, l, new) }
    }
}

#[global_allocator]
static A: Counting = Counting;

/// xorshift64*: deterministic damage.
struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        self.0.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }
    fn below(&mut self, n: usize) -> usize {
        (self.next() % n.max(1) as u64) as usize
    }
}

const VIEWS: [(f64, f64, f64); 6] = [(45.4642, 9.19, 100.0), (45.4642, 9.19, 400.0), (45.4642, 9.19, 8000.0), (-17.7, 178.0, 1500.0), (89.9, 0.0, 1500.0), (51.5, -0.1, 30.0)];

/// Start offsets of the sections (from the intact table of contents): the
/// directories and indexes sit right after them.
fn section_starts() -> Vec<usize> {
    let n = u16::from_le_bytes([BUILTIN[10], BUILTIN[11]]) as usize;
    (0..n).map(|i| u32::from_le_bytes(BUILTIN[24 + 16 * i..28 + 16 * i].try_into().unwrap()) as usize).collect()
}

#[test]
fn damaged_copies_never_panic() {
    let starts = section_starts();
    let mut rng = Rng(0x9E37_79B9_7F4A_7C15);
    let (mut errors, mut ok, mut slowest) = (0usize, 0usize, Duration::ZERO);
    for k in 0..1000 {
        let mut d = BUILTIN.to_vec();
        match k % 4 {
            // Truncated anywhere (the header's length then disagrees).
            0 => d.truncate(rng.below(d.len())),
            // Truncated, header length patched to match: parsing goes deeper.
            1 => {
                let n = 16 + rng.below(d.len() - 16);
                d.truncate(n);
                d[12..16].copy_from_slice(&(n as u32).to_le_bytes());
            }
            // Bits flipped anywhere.
            2 => {
                for _ in 0..1 + rng.below(16) {
                    let i = rng.below(d.len());
                    d[i] ^= 1 << rng.below(8);
                }
            }
            // Bits flipped in the header or a section's directory / index.
            _ => {
                for _ in 0..1 + rng.below(8) {
                    let base = if rng.below(4) == 0 { 0 } else { starts[rng.below(starts.len())] };
                    let i = (base + rng.below(4096)).min(d.len() - 1);
                    d[i] ^= 1 << rng.below(8);
                }
            }
        }
        let t = Instant::now();
        let mut m = Map::new(&d);
        for &(lat, lon, r) in &VIEWS {
            match m.view(&ViewSpec { lat, lon, radius_km: r, side_px: 800.0 }) {
                Ok(v) => {
                    ok += 1;
                    assert!(v.points.iter().chain(&v.lake_vertices).all(|p| p[0].is_finite() && p[1].is_finite()));
                    assert!(v.lake_triangles.iter().flatten().all(|&i| (i as usize) < v.lake_vertices.len()));
                }
                Err(_) => errors += 1,
            }
        }
        let dt = t.elapsed();
        slowest = slowest.max(dt);
        assert!(dt < Duration::from_secs(1), "copy {k}: {dt:?}");
    }
    let largest = LARGEST.load(Ordering::Relaxed);
    println!("1000 damaged copies: views {ok} built, {errors} errors; slowest copy {:.1} ms; largest allocation {} bytes", slowest.as_secs_f64() * 1e3, largest);
    assert!(largest < 64 << 20);
}
