//! Frames to packets to picture pieces: de-randomising, Reed-Solomon, the
//! data part (VCDU), source packets running across frames, and the strip
//! each picture packet belongs to.

use super::consts::*;
use super::rs::Rs;

/// What one frame gave.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FrameResult {
    /// Passed Reed-Solomon: virtual channel and counter.
    Good { vcid: u8, counter: u32, corrected: usize },
    /// Some word could not be corrected: dropped whole.
    Bad,
}

/// De-randomising and Reed-Solomon of a frame's 1020 bytes after the sync.
pub struct FrameDecoder {
    rs: Rs,
    pn: [u8; PN_LEN],
}

impl Default for FrameDecoder {
    fn default() -> Self {
        Self::new()
    }
}

impl FrameDecoder {
    pub fn new() -> FrameDecoder {
        FrameDecoder { rs: Rs::new(), pn: pn_sequence() }
    }

    pub fn rs(&self) -> &Rs {
        &self.rs
    }

    pub fn pn(&self) -> &[u8; PN_LEN] {
        &self.pn
    }

    /// `body`: the 1020 bytes after the sync word; corrected in place (the
    /// VCDU is then `body[..892]`).
    pub fn decode(&self, body: &mut [u8; FRAME_BODY]) -> FrameResult {
        for (i, b) in body.iter_mut().enumerate() {
            *b ^= self.pn[i % PN_LEN];
        }
        let mut corrected = 0;
        let mut w = [0u8; RS_N];
        for j in 0..RS_DEPTH {
            for (k, v) in w.iter_mut().enumerate() {
                *v = body[j + RS_DEPTH * k];
            }
            match self.rs.decode(&mut w) {
                Some(n) => corrected += n,
                None => return FrameResult::Bad,
            }
            for (k, v) in w.iter().enumerate() {
                body[j + RS_DEPTH * k] = *v;
            }
        }
        FrameResult::Good { vcid: body[1] & 0x3F, counter: ((body[2] as u32) << 16) | ((body[3] as u32) << 8) | body[4] as u32, corrected }
    }
}

/// A complete source packet (not filler).
pub struct Packet<'a> {
    pub apid: u16,
    pub counter: u16,
    /// On-board time: day * 86 400 000 + millisecond of the day.
    pub time_ms: i64,
    /// Everything after the 6-byte header and the 8 bytes of time.
    pub body: &'a [u8],
}

/// Longest packet accepted (bytes); anything longer means the stream is broken.
const MAX_PACKET: usize = 16_384;

/// Packets running across the frames of one pass.
pub struct Packets {
    buf: Vec<u8>,
    synced: bool,
    /// Slot of the last good frame (consecutive slots: no frame lost between).
    last_slot: Option<u64>,
}

impl Default for Packets {
    fn default() -> Self {
        Self::new()
    }
}

impl Packets {
    pub fn new() -> Packets {
        Packets { buf: Vec::with_capacity(4096), synced: false, last_slot: None }
    }

    /// A frame was lost: the packet in progress is dropped.
    pub fn break_stream(&mut self) {
        self.synced = false;
        self.buf.clear();
    }

    /// A good frame's VCDU; `slot` counts frame places (one per frame on the
    /// air while the receiver holds the sync).
    pub fn frame(&mut self, vcdu: &[u8], slot: u64, on_packet: &mut dyn FnMut(&Packet)) {
        if self.last_slot.is_none_or(|s| s + 1 != slot) {
            self.break_stream();
        }
        self.last_slot = Some(slot);
        let vcid = vcdu[1] & 0x3F;
        if vcid == VCID_EMPTY {
            return;
        }
        let ptr = (((vcdu[VCDU_POINTER_AT] & 7) as usize) << 8) | vcdu[VCDU_POINTER_AT + 1] as usize;
        let zone = &vcdu[VCDU_ZONE_AT..VCDU_BYTES];
        let has_start = ptr != POINTER_NONE as usize && ptr < VCDU_ZONE;
        if !self.synced {
            if !has_start {
                return;
            }
            self.synced = true;
            self.buf.clear();
            self.append(&zone[ptr..], on_packet);
            return;
        }
        if has_start {
            self.append(&zone[..ptr], on_packet);
            if !self.buf.is_empty() {
                // The packet in progress does not end where the next starts.
                self.buf.clear();
            }
            if self.synced {
                self.append(&zone[ptr..], on_packet);
            } else {
                self.synced = true;
                self.append(&zone[ptr..], on_packet);
            }
        } else {
            self.append(zone, on_packet);
        }
    }

    fn append(&mut self, data: &[u8], on_packet: &mut dyn FnMut(&Packet)) {
        self.buf.extend_from_slice(data);
        let mut at = 0;
        while self.buf.len() - at >= PACKET_HEADER {
            let h = &self.buf[at..];
            let len = PACKET_HEADER + (((h[4] as usize) << 8) | h[5] as usize) + 1;
            if len > MAX_PACKET {
                self.buf.clear();
                self.synced = false;
                return;
            }
            if self.buf.len() - at < len {
                break;
            }
            let p = &self.buf[at..at + len];
            let apid = (((p[0] & 7) as u16) << 8) | p[1] as u16;
            if apid != APID_FILL && len >= PACKET_HEADER + PACKET_TIME {
                let counter = (((p[2] & 0x3F) as u16) << 8) | p[3] as u16;
                let day = ((p[6] as i64) << 8) | p[7] as i64;
                let ms = ((p[8] as i64) << 24) | ((p[9] as i64) << 16) | ((p[10] as i64) << 8) | p[11] as i64;
                on_packet(&Packet { apid, counter, time_ms: day * 86_400_000 + ms, body: &p[PACKET_HEADER + PACKET_TIME..] });
            }
            at += len;
        }
        self.buf.drain(..at);
    }
}

/// Which strip (picture row / 8) each picture packet belongs to. The
/// on-board time of the picture packets gives it: within a run of
/// consecutive packet counters a new strip starts when that time moves on
/// by more than half a strip (the step is then the strip period); across a
/// loss the time gives the strips skipped, once the period has been
/// measured, and before that the counter (43 packets a strip as a guess).
/// The telemetry packet only counts as a place in the sequence: its own
/// time is not used (it may be stamped differently from the pictures), and
/// it ends a strip only while the clock has never been seen moving.
#[derive(Default)]
pub struct Placer {
    /// Strip of the last picture packet and that strip's on-board time.
    cur: Option<(i64, i64)>,
    /// Counter of the last packet (picture or telemetry).
    last: u16,
    /// Since the last picture packet: counters passed, a jump among them,
    /// a telemetry packet.
    dist: i64,
    jumped: bool,
    telemetry: bool,
    period_ms: Option<i64>,
}

impl Placer {
    pub fn period_ms(&self) -> Option<i64> {
        self.period_ms
    }

    /// The strip of a packet (0 = the first strip of the pass). A telemetry
    /// packet gets the strip of the picture packet before it.
    pub fn place(&mut self, apid: u16, counter: u16, time_ms: i64) -> i64 {
        let Some((row, t)) = self.cur else {
            if apid != APID_TELEMETRY {
                self.cur = Some((0, time_ms));
                self.last = counter;
            }
            return 0;
        };
        let dseq = (counter as i64 - self.last as i64).rem_euclid(PACKET_COUNTER_MOD as i64);
        self.last = counter;
        self.dist += dseq;
        self.jumped |= dseq != 1;
        if apid == APID_TELEMETRY {
            self.telemetry = true;
            return row;
        }
        let (dist, jumped, telemetry) = (std::mem::take(&mut self.dist), std::mem::take(&mut self.jumped), std::mem::take(&mut self.telemetry));
        let half = self.period_ms.map_or(300, |p| p / 2);
        let dt = time_ms - t;
        let new_row = if !jumped {
            if dt > half {
                if dt > 100 && dt < 10_000 {
                    self.period_ms = Some(dt);
                }
                row + 1
            } else if telemetry && self.period_ms.is_none() && dt.abs() <= half {
                row + 1
            } else {
                row
            }
        } else if dt.abs() <= half {
            row
        } else if let Some(p) = self.period_ms {
            row + ((dt as f64 / p as f64).round() as i64).max(1)
        } else {
            let per = (PACKETS_PER_STRIP * 3 + 1) as i64;
            row + ((dist as f64 / per as f64).round() as i64).max(1)
        };
        self.cur = Some((new_row, if new_row != row { time_ms } else { t }));
        new_row
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pn_sequence_constants() {
        let pn = pn_sequence();
        assert_eq!(pn[..8], PN_FIRST);
        assert_eq!(pn[254], PN_LAST);
    }

    #[test]
    fn placer_counter_then_time() {
        let mut p = Placer::default();
        let mut seq = 100u16;
        let mut t = 1_000_000i64;
        let mut rows = Vec::new();
        for _strip in 0..3 {
            for k in 0..43 {
                let apid = if k == 42 { 70 } else { 64 + (k / 14) as u16 };
                rows.push(p.place(apid, seq, t));
                seq = (seq + 1) % 16384;
            }
            t += 800;
        }
        assert!(rows[..43].iter().all(|&r| r == 0) && rows[43..86].iter().all(|&r| r == 1) && rows[86..].iter().all(|&r| r == 2));
        assert_eq!(p.period_ms(), Some(800));
        // A loss of 10 strips: the time places the next packet.
        seq = (seq + 430) % 16384;
        t += 10 * 800;
        assert_eq!(p.place(64, seq, t), 13);
    }
    /// One strip of 3 channels: (apid, time offset) in the order sent.
    fn run(p: &mut Placer, seq: &mut u16, order: &[(u16, i64)]) -> Vec<i64> {
        order
            .iter()
            .map(|&(apid, t)| {
                let r = p.place(apid, *seq, t);
                *seq = (*seq + 1) % 16384;
                r
            })
            .collect()
    }

    #[test]
    fn placer_telemetry_first_or_stamped_apart() {
        // The telemetry packet leads each strip, with the strip's time.
        let (mut p, mut seq) = (Placer::default(), 5u16);
        let mut rows = Vec::new();
        for s in 0..4i64 {
            let t = 7_000 + 1_220 * s;
            let mut order = if s == 0 { Vec::new() } else { vec![(70, t)] };
            order.extend((0..42).map(|k| (64 + (k / 14) as u16, t)));
            rows.push(run(&mut p, &mut seq, &order));
        }
        for (s, r) in rows.iter().enumerate() {
            let pictures = if s == 0 { &r[..] } else { &r[1..] };
            assert!(pictures.iter().all(|&v| v == s as i64), "strip {s}: {r:?}");
        }
        assert_eq!(p.period_ms(), Some(1_220));
        // The telemetry packet ends each strip with a time of its own, far
        // from the pictures' (a whole strip ahead, or nothing sensible).
        for tm in [1_220i64, -5_000_000, 0] {
            let (mut p, mut seq) = (Placer::default(), 16_300u16);
            for s in 0..4i64 {
                let t = 90_000 + 1_220 * s;
                let mut order: Vec<(u16, i64)> = (0..42).map(|k| (64 + (k / 14) as u16, t)).collect();
                order.push((70, if tm == 0 { 0 } else { t + tm }));
                let r = run(&mut p, &mut seq, &order);
                assert!(r.iter().all(|&v| v == s), "telemetry time {tm}, strip {s}: {r:?}");
            }
        }
    }

    #[test]
    fn placer_clock_standing_still() {
        // Every packet with the same time: the telemetry packet ends the strip.
        let (mut p, mut seq) = (Placer::default(), 0u16);
        for s in 0..3i64 {
            let mut order: Vec<(u16, i64)> = (0..42).map(|k| (64 + (k / 14) as u16, 1_000)).collect();
            order.push((70, 1_000));
            let r = run(&mut p, &mut seq, &order);
            assert!(r.iter().all(|&v| v == s), "strip {s}: {r:?}");
        }
        assert_eq!(p.period_ms(), None);
    }

    #[test]
    fn placer_loss_ending_on_the_telemetry_packet() {
        let (mut p, mut seq) = (Placer::default(), 200u16);
        for s in 0..3i64 {
            let t = 50_000 + 800 * s;
            let mut order: Vec<(u16, i64)> = (0..42).map(|k| (64 + (k / 14) as u16, t)).collect();
            order.push((70, t));
            run(&mut p, &mut seq, &order);
        }
        // Six strips lost; the first packet received again is a telemetry
        // packet (end of strip 8), then strip 9.
        seq = (seq + 43 * 6 - 1) % 16384;
        assert_eq!(p.place(70, seq, 50_000 + 800 * 8), 2);
        assert_eq!(p.place(64, (seq + 1) % 16384, 50_000 + 800 * 9), 9);
    }
}
