//! The line clock of a picture: how much longer or shorter than 0.5 s its
//! lines are, from the picture itself, and where in the line the white
//! pulse is.
//!
//! The lines are averaged [`BLOCK_LINES`] at a time on the nominal 0.5 s
//! grid ([`COLS`] columns). With the right clock error every upright line of
//! the chart (its frame, the pulse, the meridians) falls in the same column
//! of every block. The measure counts the columns whose horizontal
//! differences agree from top to bottom (the sixth power of the share that
//! does): a frame or a meridian runs through all blocks, a steep isobar
//! only through some.

/// Lines averaged in one block, and its columns.
pub const BLOCK_LINES: usize = 8;
pub const COLS: usize = 905;
/// Clock errors looked for without any earlier measure, ppm.
pub const WIDE_PPM: f64 = 250.0;
/// A clock error this far from the one expected counts half: early in a
/// chart a nearly upright isobar can look like a slanted frame.
const EXPECT_PPM: f64 = 120.0;
/// Differences count up to this many codes: a faint meridian in every block
/// says more than a black isobar in a few.
const CLIP: i16 = 24;
/// Blocks for the first measure.
const FIRST: usize = 3;
/// A measure counts when this many columns agree, and when they fall by
/// this factor some steps away.
const LEAST: f64 = 0.3;
const FALL: f64 = 0.75;
/// The white pulse, columns of [`COLS`] (25 ms of 500), and how far the
/// width measured may be from it.
const PULSE: f64 = 45.25;
const PULSE_TOL: f64 = 4.0;

#[derive(Default)]
pub struct Blocks {
    /// Mean codes, block after block.
    codes: Vec<u8>,
}

/// One measure of the clock.
#[derive(Clone, Copy, Debug)]
pub struct Clock {
    pub ppm: f64,
    /// Columns that agree all through the picture.
    pub agree: f64,
    /// It counts (see [`LEAST`]).
    pub sure: bool,
}

impl Blocks {
    pub fn len(&self) -> usize {
        self.codes.len() / COLS
    }

    pub fn is_empty(&self) -> bool {
        self.codes.is_empty()
    }

    pub fn push(&mut self, row: &[u8]) {
        debug_assert_eq!(row.len(), COLS);
        self.codes.reserve_exact(row.len());
        self.codes.extend_from_slice(row);
    }

    pub fn heap_bytes(&self) -> usize {
        self.codes.capacity()
    }

    /// Clock error giving one column of drift from the first to the last
    /// line, ppm.
    pub fn step_ppm(&self) -> f64 {
        1e6 / ((self.len() * BLOCK_LINES).max(1) as f64 * COLS as f64)
    }

    /// Columns block `b` has drifted by at `ppm`.
    fn drift(b: usize, ppm: f64) -> f64 {
        ppm * 1e-6 * COLS as f64 * ((b * BLOCK_LINES) as f64 + BLOCK_LINES as f64 / 2.0)
    }

    /// The best clock error within `half` of `centre`, those near
    /// `expected` first.
    pub fn measure(&self, centre: f64, half: f64, expected: f64) -> Option<Clock> {
        let n = self.len();
        if n < FIRST {
            return None;
        }
        // Horizontal differences.
        let mut d = vec![0i16; n * COLS];
        for (row, out) in self.codes.as_chunks::<COLS>().0.iter().zip(d.as_chunks_mut::<COLS>().0) {
            for c in 0..COLS {
                out[c] = (row[(c + 1) % COLS] as i16 - row[(c + COLS - 1) % COLS] as i16).clamp(-CLIP, CLIP);
            }
        }
        let full = n as f64 * CLIP as f64;
        let mut sum = vec![0i32; COLS];
        let mut agree = |ppm: f64| {
            sum.fill(0);
            for (b, row) in d.as_chunks::<COLS>().0.iter().enumerate() {
                let s = (Self::drift(b, ppm).round() as i64).rem_euclid(COLS as i64) as usize;
                // Column c of the picture is column c + s of the block.
                let (a, z) = row.split_at(s);
                for (x, y) in sum.iter_mut().zip(z.iter().chain(a)) {
                    *x += *y as i32;
                }
            }
            let e: f64 = sum.iter().map(|&v| (v as f64 / full).powi(6)).sum();
            e / (1.0 + ((ppm - expected) / EXPECT_PPM).powi(2))
        };
        let step = self.step_ppm() / 2.0;
        let k = (half / step).ceil() as i64;
        let v: Vec<f64> = (-k - 8..=k + 8).map(|i| agree(centre + i as f64 * step)).collect();
        let inside = 8..v.len() - 8;
        let best = inside.clone().max_by(|&a, &b| v[a].total_cmp(&v[b]))?;
        // The top of the peak: centre of what stands above its half, which
        // the rounding of the drifts to columns does not move about.
        let floor = v.iter().copied().fold(f64::MAX, f64::min);
        let half_up = floor.max(0.0) + 0.5 * (v[best] - floor.max(0.0));
        let (mut w, mut m) = (0.0, 0.0);
        for (i, &x) in v.iter().enumerate().take(best + 4).skip(best.saturating_sub(3)) {
            let u = (x - half_up).max(0.0);
            w += u;
            m += u * (i as f64 - best as f64);
        }
        let ppm = centre + ((best as f64 - 8.0 - k as f64) + if w > 0.0 { m / w } else { 0.0 }) * step;
        let away = v[best.saturating_sub(8)].max(v[(best + 8).min(v.len() - 1)]);
        let edge = best == inside.start || best + 1 == inside.end;
        Some(Clock { ppm, agree: v[best], sure: v[best] >= LEAST && away <= FALL * v[best] && !edge })
    }

    /// Where the white pulse starts, columns (of a line on the nominal grid
    /// at line 0), when the lines carry it: a stretch of the pulse's width
    /// that is white in every block, darker on both sides. `white` and
    /// `black`: their codes.
    pub fn pulse(&self, ppm: f64, black: f64, white: f64) -> Option<f64> {
        let n = self.len();
        if n < 2 {
            return None;
        }
        let mut mean = vec![0u32; COLS];
        let mut least = vec![255u8; COLS];
        for (b, row) in self.codes.as_chunks::<COLS>().0.iter().enumerate() {
            let s = (Self::drift(b, ppm).round() as i64).rem_euclid(COLS as i64) as usize;
            for c in 0..COLS {
                let v = row[(c + s) % COLS];
                mean[c] += v as u32;
                least[c] = least[c].min(v);
            }
        }
        let level = |c: usize| (mean[c % COLS] as f64 / n as f64 - black) / (white - black);
        let low = |c: usize| (least[c % COLS] as f64 - black) / (white - black);
        // Runs of white (half way between the pulse and its darkest edge).
        let first_dark = (0..COLS).find(|&c| level(c) < 0.7)?;
        let mut found = None;
        let mut c = first_dark;
        while c < first_dark + COLS {
            if level(c) < 0.8 {
                c += 1;
                continue;
            }
            let a = c;
            while level(c) >= 0.8 && c < first_dark + COLS {
                c += 1;
            }
            // The edges at 0.8, between columns.
            let cross = |out: f64, inn: f64| ((inn - 0.8) / (inn - out).max(1e-3)).clamp(0.0, 1.0);
            let left = a as f64 - cross(level(a + COLS - 1), level(a));
            let right = (c - 1) as f64 + cross(level(c), level(c - 1));
            let dark = |r: std::ops::Range<usize>| r.map(level).fold(f64::MAX, f64::min) < 0.7;
            let inner = a + 4..c.saturating_sub(4);
            let clean = inner.len() > 20 && inner.clone().map(low).fold(f64::MAX, f64::min) >= 0.8 && inner.map(level).fold(f64::MAX, f64::min) >= 0.9;
            if (right - left - PULSE).abs() <= PULSE_TOL && clean && dark(a + COLS - 4..a + COLS) && dark(c..c + 4) {
                if found.is_some() {
                    return None;
                }
                found = Some(((left + right) / 2.0 + 0.5 - PULSE / 2.0).rem_euclid(COLS as f64));
            }
        }
        found
    }
}
