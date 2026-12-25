//! Every constant of the Meteor-M LRPT format, in one place.
//!
//! No official document could be read: these are the numbers the working
//! free decoders use (and the test signals are built from them). A
//! correction after the first real pass should be an edit here only.

/// Symbol rate of the plain modes (QPSK and OQPSK), symbols/s.
pub const SYMBOL_RATE: f64 = 72_000.0;
/// Symbol rate of the interleaved mode ("80k"), symbols/s.
pub const SYMBOL_RATE_INTERLEAVED: f64 = 80_000.0;
/// Roll-off of the root-raised-cosine pulses.
pub const ROLL_OFF: f64 = 0.6;
/// The carrier is looked for within this much of the nominal frequency (Hz):
/// Doppler up to +-3.5 kHz plus the board's own error.
pub const SEARCH_HZ: f64 = 8_000.0;
/// Nominal frequencies (Hz): the usual one and the reserve.
pub const FREQUENCIES_HZ: [f64; 2] = [137.9e6, 137.1e6];
/// Half of the band the receiver needs around the carrier (Hz).
pub const HALF_BAND_HZ: f64 = 80_000.0;

/// Convolutional code: rate 1/2, constraint length 7, the CCSDS generators
/// (octal 171 and 133; written here with the newest bit as the highest of
/// the seven), G1's bit first, G2 not inverted.
pub const CONV_K: usize = 7;
pub const CONV_G1: u8 = 0o171;
pub const CONV_G2: u8 = 0o133;

/// Frame (CADU) length in bytes, and channel bits per frame after the code.
pub const CADU_BYTES: usize = 1024;
pub const CADU_CODED_BITS: usize = CADU_BYTES * 8 * 2;
/// Frame sync word.
pub const SYNC: [u8; 4] = [0x1A, 0xCF, 0xFC, 0x1D];
/// The sync word after the convolutional code (bit 0 = +1 on the air; free
/// decoders write the complement, 0xFCA2B63DB00D9794). The first
/// [`SYNC_CODED_UNSURE`] of the 64 bits also depend on the end of the frame
/// before.
pub const SYNC_CODED: u64 = 0x035D_49C2_4FF2_686B;
pub const SYNC_CODED_UNSURE: u32 = 12;

/// Pseudo-random sequence XORed onto the 1020 bytes after the sync word:
/// generator x^8 + x^7 + x^5 + x^3 + 1 from all ones, 255 bytes, repeated.
pub const PN_LEN: usize = 255;
pub const PN_FIRST: [u8; 8] = [0xFF, 0x48, 0x0E, 0xC0, 0x9A, 0x0D, 0x70, 0xBC];
pub const PN_LAST: u8 = 0x58;

/// Reed-Solomon (255, 223), 4 words interleaved by bytes (word j = bytes j,
/// j+4, ...), check bytes at the end of each word. Field x^8 + x^7 + x^2 + x
/// + 1; the 32 roots are alpha^(11 k), k = 112..143; conventional basis.
pub const RS_POLY: u16 = 0x187;
pub const RS_ROOT_STEP: usize = 11;
pub const RS_FIRST_ROOT: usize = 112;
pub const RS_CHECK: usize = 32;
pub const RS_DEPTH: usize = 4;
pub const RS_N: usize = 255;
/// Bytes of a frame after the sync word, and of the data part (VCDU).
pub const FRAME_BODY: usize = 1020;
pub const VCDU_BYTES: usize = 892;

/// VCDU layout: 6-byte header (2 bits version, 8 bits spacecraft, 6 bits
/// virtual channel, 24 bits counter, 8 bits flags), 2 bytes unused, 2 bytes
/// whose low 11 bits point to the first packet starting in the zone (0x7FF:
/// none), then the packet zone.
pub const VCDU_POINTER_AT: usize = 8;
pub const VCDU_ZONE_AT: usize = 10;
pub const VCDU_ZONE: usize = VCDU_BYTES - VCDU_ZONE_AT;
pub const POINTER_NONE: u16 = 0x7FF;
/// Frames of this virtual channel carry no packets (skipped whole).
pub const VCID_EMPTY: u8 = 0;

/// Source packets: 6-byte header (3 bits version, 1 type, 1 secondary
/// header flag, 11 bits APID; 2 bits grouping, 14 bits counter; 16 bits
/// length - 1), then 8 bytes of on-board time (day 2, millisecond of the
/// day 4, microsecond 2).
pub const PACKET_HEADER: usize = 6;
pub const PACKET_TIME: usize = 8;
pub const PACKET_COUNTER_MOD: u32 = 16_384;
/// Picture channels 1..6 are APIDs 64..69; telemetry (one packet per strip)
/// 70; filler 2047 (not counted).
pub const APID_FIRST_CHANNEL: u16 = 64;
pub const CHANNELS: usize = 6;
pub const APID_TELEMETRY: u16 = 70;
pub const APID_FILL: u16 = 2047;
/// Picture packet after the time: MCU number (0, 14, ..., 182), 2 bytes of
/// table ids, 2 bytes FF F0, quality factor; then the compressed data.
pub const PICTURE_HEADER: usize = 6;
pub const MCUS_PER_PACKET: usize = 14;
pub const PACKETS_PER_STRIP: usize = 14;
/// Picture width in points, and rows per strip.
pub const WIDTH: usize = 1568;
pub const STRIP_ROWS: usize = 8;

/// The interleaved mode: 36 branches, branch b delayed b x 36 x 2048 bits
/// on the air (the receiver delays it (35 - b) x 36 x 2048); an 8-bit
/// marker (most significant bit first) before every 72 bits; the first bit
/// after a marker belongs to branch 0.
pub const INT_BRANCHES: usize = 36;
pub const INT_STEP: usize = 36 * 2048;
pub const INT_MARKER: u8 = 0x27;
pub const INT_DATA: usize = 72;
pub const INT_GROUP: usize = 80;

/// Baseline JPEG without headers: the standard luminance tables.
pub const QUANT_BASE: [u8; 64] = [
    16, 11, 10, 16, 24, 40, 51, 61, 12, 12, 14, 19, 26, 58, 60, 55, 14, 13, 16, 24, 40, 57, 69, 56, 14, 17, 22, 29, 51, 87, 80, 62, 18, 22, 37,
    56, 68, 109, 103, 77, 24, 35, 55, 64, 81, 104, 113, 92, 49, 64, 78, 87, 103, 121, 120, 101, 72, 92, 95, 98, 112, 100, 103, 99,
];
/// Natural (row-major) position of each zig-zag index.
pub const ZIGZAG: [u8; 64] = [
    0, 1, 8, 16, 9, 2, 3, 10, 17, 24, 32, 25, 18, 11, 4, 5, 12, 19, 26, 33, 40, 48, 41, 34, 27, 20, 13, 6, 7, 14, 21, 28, 35, 42, 49, 56, 57, 50,
    43, 36, 29, 22, 15, 23, 30, 37, 44, 51, 58, 59, 52, 45, 38, 31, 39, 46, 53, 60, 61, 54, 47, 55, 62, 63,
];
/// Code counts per length (1..16) and symbols of the DC and AC tables.
pub const DC_BITS: [u8; 16] = [0, 1, 5, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0];
pub const DC_VALS: [u8; 12] = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11];
pub const AC_BITS: [u8; 16] = [0, 2, 1, 3, 3, 2, 4, 3, 5, 5, 4, 4, 0, 0, 1, 0x7D];
pub const AC_VALS: [u8; 162] = [
    0x01, 0x02, 0x03, 0x00, 0x04, 0x11, 0x05, 0x12, 0x21, 0x31, 0x41, 0x06, 0x13, 0x51, 0x61, 0x07, 0x22, 0x71, 0x14, 0x32, 0x81, 0x91, 0xA1,
    0x08, 0x23, 0x42, 0xB1, 0xC1, 0x15, 0x52, 0xD1, 0xF0, 0x24, 0x33, 0x62, 0x72, 0x82, 0x09, 0x0A, 0x16, 0x17, 0x18, 0x19, 0x1A, 0x25, 0x26,
    0x27, 0x28, 0x29, 0x2A, 0x34, 0x35, 0x36, 0x37, 0x38, 0x39, 0x3A, 0x43, 0x44, 0x45, 0x46, 0x47, 0x48, 0x49, 0x4A, 0x53, 0x54, 0x55, 0x56,
    0x57, 0x58, 0x59, 0x5A, 0x63, 0x64, 0x65, 0x66, 0x67, 0x68, 0x69, 0x6A, 0x73, 0x74, 0x75, 0x76, 0x77, 0x78, 0x79, 0x7A, 0x83, 0x84, 0x85,
    0x86, 0x87, 0x88, 0x89, 0x8A, 0x92, 0x93, 0x94, 0x95, 0x96, 0x97, 0x98, 0x99, 0x9A, 0xA2, 0xA3, 0xA4, 0xA5, 0xA6, 0xA7, 0xA8, 0xA9, 0xAA,
    0xB2, 0xB3, 0xB4, 0xB5, 0xB6, 0xB7, 0xB8, 0xB9, 0xBA, 0xC2, 0xC3, 0xC4, 0xC5, 0xC6, 0xC7, 0xC8, 0xC9, 0xCA, 0xD2, 0xD3, 0xD4, 0xD5, 0xD6,
    0xD7, 0xD8, 0xD9, 0xDA, 0xE1, 0xE2, 0xE3, 0xE4, 0xE5, 0xE6, 0xE7, 0xE8, 0xE9, 0xEA, 0xF1, 0xF2, 0xF3, 0xF4, 0xF5, 0xF6, 0xF7, 0xF8, 0xF9,
    0xFA,
];

/// Quantisation table for quality factor `q` (natural order): f = 5000 / q
/// if 20 < q < 50, else 200 - 2 q; entry = round(f / 100 x base), at least 1.
pub fn quant_table(q: u8) -> [u16; 64] {
    let q = q.max(1) as f64;
    let f = if q > 20.0 && q < 50.0 { 5000.0 / q } else { 200.0 - 2.0 * q };
    let mut t = [1u16; 64];
    for (o, &b) in t.iter_mut().zip(QUANT_BASE.iter()) {
        *o = (f / 100.0 * b as f64 + 0.5).floor().max(1.0) as u16;
    }
    t
}

/// The pseudo-random sequence (255 bytes).
pub fn pn_sequence() -> [u8; PN_LEN] {
    let mut reg: u8 = 0xFF;
    let mut out = [0u8; PN_LEN];
    for o in out.iter_mut() {
        let mut b = 0u8;
        for _ in 0..8 {
            b = (b << 1) | (reg & 1);
            let fb = (reg ^ (reg >> 3) ^ (reg >> 5) ^ (reg >> 7)) & 1;
            reg = (reg >> 1) | (fb << 7);
        }
        *o = b;
    }
    out
}

/// End of a pass: no good frame for this long (s of stream).
pub const PASS_END_S: f64 = 120.0;
/// Most rows of one pass (later rows are dropped).
pub const MAX_ROWS: usize = 9_600;
/// Quality 0 % at this share of channel bits corrected by the decoder.
pub const QUALITY_ZERO_BER: f64 = 0.12;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn format_constants() {
        assert_eq!(INT_STEP, INT_BRANCHES * 2048);
        assert_eq!(INT_GROUP, INT_DATA + 8);
        assert_eq!(CADU_CODED_BITS, 2 * 8 * CADU_BYTES);
        assert_eq!(FRAME_BODY, RS_DEPTH * RS_N);
        assert_eq!(VCDU_BYTES, FRAME_BODY - RS_DEPTH * RS_CHECK);
        assert_eq!(VCDU_ZONE, VCDU_BYTES - VCDU_ZONE_AT);
        assert_eq!(WIDTH, PACKETS_PER_STRIP * MCUS_PER_PACKET * 8);
        // Huffman tables: the counts add up to the values.
        assert_eq!(DC_BITS.iter().map(|&b| b as usize).sum::<usize>(), DC_VALS.len());
        assert_eq!(AC_BITS.iter().map(|&b| b as usize).sum::<usize>(), AC_VALS.len());
        // Zigzag is a permutation.
        let mut z = ZIGZAG.to_vec();
        z.sort_unstable();
        assert!(z.iter().enumerate().all(|(i, &v)| v as usize == i));
        // Quality scaling: f = 5000 / q between 20 and 50, else 200 - 2q.
        assert_eq!(quant_table(50), {
            let mut t = [0u16; 64];
            for (o, &b) in t.iter_mut().zip(QUANT_BASE.iter()) {
                *o = b as u16;
            }
            t
        });
        assert_eq!(quant_table(25)[0], (200.0 / 100.0 * QUANT_BASE[0] as f64 + 0.5) as u16);
        assert_eq!(quant_table(100), [1u16; 64]);
    }
}
