//! The picture of a pass: one byte per point and channel, grown as strips
//! arrive; pieces never received stay 0 (black).

use super::consts::{CHANNELS, MAX_ROWS, MCUS_PER_PACKET, PACKETS_PER_STRIP, STRIP_ROWS, WIDTH};

/// Points of one piece (8 rows of 112).
pub const PIECE_W: usize = MCUS_PER_PACKET * 8;
pub const PIECE_POINTS: usize = STRIP_ROWS * PIECE_W;
/// Rows added at a time when a channel grows.
const GROW_ROWS: usize = 256;

#[derive(Clone, Default)]
pub struct PassImage {
    /// Channels 1..6 (index 0..5), each `rows * WIDTH` bytes when present.
    pub channels: [Option<Vec<u8>>; CHANNELS],
    /// Pieces received, one bit per piece, per strip and channel.
    got: [Vec<u16>; CHANNELS],
    pub rows: usize,
    /// Rows beyond the limit were dropped.
    pub rows_dropped: bool,
}

/// What the colour view shows.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ColourPlan {
    /// Red, green, blue from these channels (0-based).
    Rgb(usize, usize, usize),
    Grey(usize),
    Empty,
}

impl PassImage {
    pub fn new() -> PassImage {
        PassImage::default()
    }

    /// Places a piece: channel 0..5, strip (row / 8), piece 0..13 across.
    /// Returns false when the strip is past the limit of rows.
    pub fn put(&mut self, ch: usize, strip: usize, piece: usize, points: &[u8; PIECE_POINTS]) -> bool {
        if ch >= CHANNELS || piece >= PACKETS_PER_STRIP {
            return false;
        }
        let end = (strip + 1) * STRIP_ROWS;
        if end > MAX_ROWS {
            self.rows_dropped = true;
            return false;
        }
        if end > self.rows {
            self.rows = end;
            for (c, g) in self.channels.iter_mut().zip(self.got.iter_mut()) {
                if let Some(v) = c {
                    // Grow in steps of 256 rows, not by doubling: memory
                    // stays close to one byte per point.
                    if v.capacity() < end * WIDTH {
                        let want = (end + GROW_ROWS).min(MAX_ROWS) * WIDTH;
                        v.reserve_exact(want - v.len());
                    }
                    v.resize(end * WIDTH, 0);
                    g.resize(strip + 1, 0);
                }
            }
        }
        let rows = self.rows;
        let c = self.channels[ch].get_or_insert_with(|| vec![0; rows * WIDTH]);
        self.got[ch].resize(rows / STRIP_ROWS, 0);
        for y in 0..STRIP_ROWS {
            let at = (strip * STRIP_ROWS + y) * WIDTH + piece * PIECE_W;
            c[at..at + PIECE_W].copy_from_slice(&points[y * PIECE_W..(y + 1) * PIECE_W]);
        }
        self.got[ch][strip] |= 1 << piece;
        true
    }

    /// Channels present (0-based), in order.
    pub fn present(&self) -> Vec<usize> {
        (0..CHANNELS).filter(|&c| self.channels[c].is_some()).collect()
    }

    /// With channels 1, 2, 3: red 3, green 2, blue 1; with 1 and 2 without
    /// 3: red 2, green 2, blue 1; otherwise the first present in grey.
    pub fn colour_plan(&self) -> ColourPlan {
        let p = |c: usize| self.channels[c].is_some();
        if p(0) && p(1) && p(2) {
            ColourPlan::Rgb(2, 1, 0)
        } else if p(0) && p(1) {
            ColourPlan::Rgb(1, 1, 0)
        } else if let Some(&c) = self.present().first() {
            ColourPlan::Grey(c)
        } else {
            ColourPlan::Empty
        }
    }

    fn has_piece(&self, ch: usize, strip: usize, piece: usize) -> bool {
        self.got[ch].get(strip).is_some_and(|&m| m & (1 << piece) != 0)
    }

    /// Whether a strip has anything in any channel.
    pub fn strip_received(&self, strip: usize) -> bool {
        (0..CHANNELS).any(|c| self.got[c].get(strip).is_some_and(|&m| m != 0))
    }

    /// Strips with something received.
    pub fn strips_received(&self) -> usize {
        (0..self.rows / STRIP_ROWS).filter(|&s| self.strip_received(s)).count()
    }

    /// Rows between the first and the last strip that never arrived.
    pub fn rows_lost(&self) -> usize {
        STRIP_ROWS * (0..self.rows / STRIP_ROWS).filter(|&s| !self.strip_received(s)).count()
    }

    /// One row of the colour view as RGB (3 x WIDTH bytes). Black where a
    /// channel the view needs is missing.
    pub fn colour_row(&self, row: usize, out: &mut [u8]) {
        let strip = row / STRIP_ROWS;
        match self.colour_plan() {
            ColourPlan::Rgb(r, g, b) => {
                let (cr, cg, cb) = (self.channels[r].as_ref(), self.channels[g].as_ref(), self.channels[b].as_ref());
                let (Some(cr), Some(cg), Some(cb)) = (cr, cg, cb) else {
                    out.iter_mut().for_each(|v| *v = 0);
                    return;
                };
                for piece in 0..PACKETS_PER_STRIP {
                    let ok = self.has_piece(r, strip, piece) && self.has_piece(g, strip, piece) && self.has_piece(b, strip, piece);
                    for x in piece * PIECE_W..(piece + 1) * PIECE_W {
                        let i = row * WIDTH + x;
                        let o = &mut out[3 * x..3 * x + 3];
                        if ok {
                            o.copy_from_slice(&[cr[i], cg[i], cb[i]]);
                        } else {
                            o.copy_from_slice(&[0, 0, 0]);
                        }
                    }
                }
            }
            ColourPlan::Grey(c) => {
                let ch = self.channels[c].as_ref().expect("present");
                for x in 0..WIDTH {
                    let v = ch[row * WIDTH + x];
                    out[3 * x..3 * x + 3].copy_from_slice(&[v, v, v]);
                }
            }
            ColourPlan::Empty => out.iter_mut().for_each(|v| *v = 0),
        }
    }

    pub fn heap_bytes(&self) -> usize {
        self.channels.iter().flatten().map(|c| c.capacity()).sum::<usize>() + self.got.iter().map(|g| g.capacity() * 2).sum::<usize>()
    }
}
