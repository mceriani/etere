//! Frequency lists of the cell channel description and of the neighbour
//! cell descriptions (TS 44.018 10.5.2.1b, 10.5.2.22, 10.5.2.22a; range
//! formats decoded with the algorithm of 10.5.2.13.3-10.5.2.13.6).

/// Format of a 16-octet frequency list.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ListFormat {
    BitMap0,
    Range1024,
    Range512,
    Range256,
    Range128,
    VariableBitMap,
}

impl ListFormat {
    pub fn label(self) -> &'static str {
        match self {
            ListFormat::BitMap0 => "bit map 0",
            ListFormat::Range1024 => "range 1024",
            ListFormat::Range512 => "range 512",
            ListFormat::Range256 => "range 256",
            ListFormat::Range128 => "range 128",
            ListFormat::VariableBitMap => "variable bit map",
        }
    }
}

/// A decoded list: format and sorted channel numbers.
#[derive(Clone, Debug, PartialEq, Eq, Default)]
pub struct FreqList {
    pub format: Option<ListFormat>,
    pub arfcns: Vec<u16>,
}

/// Bit `i` of the 16 octets, most significant bit of the first octet = 0.
#[inline]
fn bit(o: &[u8; 16], i: usize) -> u32 {
    ((o[i / 8] >> (7 - i % 8)) & 1) as u32
}

fn field(o: &[u8; 16], start: usize, len: usize) -> Option<u32> {
    if start + len > 128 {
        return None;
    }
    Some((start..start + len).fold(0, |a, i| (a << 1) | bit(o, i)))
}

/// Decodes a 16-octet list. `two_ter` selects the format identifier of the
/// neighbour cell description 2 (SI 2ter: bit 127 is not part of it).
pub fn decode(o: &[u8; 16], two_ter: bool) -> FreqList {
    let b8 = (o[0] >> 7) & 1;
    let b7 = (o[0] >> 6) & 1;
    let b4 = (o[0] >> 3) & 1;
    let b3 = (o[0] >> 2) & 1;
    let b2 = (o[0] >> 1) & 1;
    let format = if two_ter {
        match (b8, b4, b3, b2) {
            (0, _, _, _) => ListFormat::BitMap0,
            (1, 0, _, _) => ListFormat::Range1024,
            (1, 1, 0, 0) => ListFormat::Range512,
            (1, 1, 0, 1) => ListFormat::Range256,
            (1, 1, 1, 0) => ListFormat::Range128,
            _ => ListFormat::VariableBitMap,
        }
    } else {
        match (b8, b7, b4, b3, b2) {
            (0, 0, _, _, _) => ListFormat::BitMap0,
            (1, 0, 0, _, _) => ListFormat::Range1024,
            (1, 0, 1, 0, 0) => ListFormat::Range512,
            (1, 0, 1, 0, 1) => ListFormat::Range256,
            (1, 0, 1, 1, 0) => ListFormat::Range128,
            (1, 0, 1, 1, 1) => ListFormat::VariableBitMap,
            _ => return FreqList::default(),
        }
    };
    let mut set = Vec::new();
    match format {
        ListFormat::BitMap0 => {
            // Bit index i (4..128) carries ARFCN 128 - i.
            for i in 4..128 {
                if bit(o, i) == 1 {
                    set.push((128 - i) as u16);
                }
            }
        }
        ListFormat::VariableBitMap => {
            let orig = field(o, 7, 10).unwrap_or(0);
            set.push(orig as u16);
            for n in 1..=111usize {
                if bit(o, 16 + n) == 1 {
                    set.push(((orig + n as u32) % 1024) as u16);
                }
            }
        }
        ListFormat::Range1024 => {
            if bit(o, 5) == 1 {
                set.push(0);
            }
            let w = read_w(o, 6, 10, 16);
            for k in 1..w.len() {
                if w[k] == 0 {
                    break;
                }
                set.push(range_f(&w, k, 1024) as u16);
            }
        }
        ListFormat::Range512 | ListFormat::Range256 | ListFormat::Range128 => {
            let (range, top, count) = match format {
                ListFormat::Range512 => (512u32, 9usize, 17usize),
                ListFormat::Range256 => (256, 8, 21),
                _ => (128, 7, 28),
            };
            let orig = field(o, 7, 10).unwrap_or(0);
            set.push(orig as u16);
            let w = read_w(o, 17, top, count);
            for k in 1..w.len() {
                if w[k] == 0 {
                    break;
                }
                set.push(((orig + range_f(&w, k, range)) % 1024) as u16);
            }
        }
    }
    set.sort_unstable();
    set.dedup();
    FreqList { format: Some(format), arfcns: set }
}

/// W(1)..W(count) (index 0 unused) from bit `start`; W(k) has
/// `top - floor(log2 k)` bits. Missing values at the end are zero.
fn read_w(o: &[u8; 16], start: usize, top: usize, count: usize) -> Vec<u32> {
    let mut w = vec![0u32; count + 1];
    let mut pos = start;
    for (k, wk) in w.iter_mut().enumerate().skip(1) {
        let len = top - (usize::BITS - 1 - k.leading_zeros()) as usize;
        match field(o, pos, len) {
            Some(v) => *wk = v,
            None => break,
        }
        pos += len;
    }
    w
}

/// N of F(K) by the program of TS 44.018 10.5.2.13 for a range of `range`
/// (1024: F = N; others: F = W0 + N mod 1024, added by the caller).
fn range_f(w: &[u32], k: usize, range: u32) -> u32 {
    let mut index = k;
    let mut j = 1usize << (usize::BITS - 1 - k.leading_zeros());
    let mut n = w[index] as i64;
    let r = range as i64;
    while index > 1 {
        let jj = j as i64;
        if 2 * index < 3 * j {
            index -= j / 2;
            let m = 2 * r / jj - 1;
            n = (n + w[index] as i64 - r / jj - 1).rem_euclid(m) + 1;
        } else {
            index -= j;
            let m = 2 * r / jj - 1;
            n = (n + w[index] as i64 - 1).rem_euclid(m) + 1;
        }
        j /= 2;
    }
    n as u32
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Writes `len` bits of `v` at bit `pos`.
    fn put(o: &mut [u8; 16], pos: usize, len: usize, v: u32) {
        for i in 0..len {
            let b = (v >> (len - 1 - i)) & 1;
            let p = pos + i;
            o[p / 8] |= (b as u8) << (7 - p % 8);
        }
    }

    #[test]
    fn bit_map_0() {
        let mut o = [0u8; 16];
        // ARFCN 124 = bit 4 (octet 0 bit 4 from the top), 1 = last bit, 70 = bit 58.
        put(&mut o, 4, 1, 1);
        put(&mut o, 127, 1, 1);
        put(&mut o, 58, 1, 1);
        let l = decode(&o, false);
        assert_eq!(l.format, Some(ListFormat::BitMap0));
        assert_eq!(l.arfcns, vec![1, 70, 124]);
    }

    #[test]
    fn range_1024_hand_built() {
        // By hand with the formulas of 10.5.2.13.3:
        // W1 = 70 -> F1 = 70; W2 = 500: F2 = (70 - 512 + 500) smod 1023 = 58;
        // W3 = 10: F3 = (70 + 10) smod 1023 = 80;
        // W4 = 3: F4 = (70 - 512 + (500 - 256 + 3) smod 511) smod 1023 = (70 - 512 + 247) smod 1023 = -195 smod 1023 = 828.
        // F0 = 1 adds ARFCN 0.
        let mut o = [0u8; 16];
        put(&mut o, 0, 2, 0b10);
        put(&mut o, 4, 1, 0);
        put(&mut o, 5, 1, 1);
        put(&mut o, 6, 10, 70);
        put(&mut o, 16, 9, 500);
        put(&mut o, 25, 9, 10);
        put(&mut o, 34, 8, 3);
        let l = decode(&o, false);
        assert_eq!(l.format, Some(ListFormat::Range1024));
        assert_eq!(l.arfcns, vec![0, 58, 70, 80, 828]);
    }

    #[test]
    fn range_512_hand_built() {
        // W0 = ORIG = 512; W1 = 100: F1 = 612; W3 = 7: F3 = 512 + (100 + 7) smod 511 = 619.
        let mut o = [0u8; 16];
        put(&mut o, 0, 7, 0b1000100);
        put(&mut o, 7, 10, 512);
        put(&mut o, 17, 9, 100);
        // W2 = 200 (8 bits): F2 = 512 + (100 - 256 + 200) smod 511 = 512 + 44 = 556.
        put(&mut o, 26, 8, 200);
        put(&mut o, 34, 8, 7);
        let l = decode(&o, false);
        assert_eq!(l.format, Some(ListFormat::Range512));
        assert_eq!(l.arfcns, vec![512, 556, 612, 619]);
    }

    #[test]
    fn range_256_hand_built() {
        // W0 = 600; W1 = 10: F1 = 610; W2 = 100 (7 bits): F2 = 600 + (10 - 128 + 100) smod 255 = 600 + 237 = 837;
        // W3 = 5: F3 = 600 + (10 + 5) smod 255 = 615; W4 = 20 (6 bits):
        // F4 = 600 + (10 - 128 + (100 - 64 + 20) smod 127) smod 255 = 600 + (-62 smod 255) = 600 + 193 = 793.
        let mut o = [0u8; 16];
        put(&mut o, 0, 7, 0b1000101);
        put(&mut o, 7, 10, 600);
        put(&mut o, 17, 8, 10);
        put(&mut o, 25, 7, 100);
        put(&mut o, 32, 7, 5);
        put(&mut o, 39, 6, 20);
        let l = decode(&o, false);
        assert_eq!(l.format, Some(ListFormat::Range256));
        assert_eq!(l.arfcns, vec![600, 610, 615, 793, 837]);
    }

    #[test]
    fn range_128_hand_built() {
        // W0 = 1020; W1 = 3: F1 = 1023; W2 = 60 (6 bits): F2 = (1020 + (3 - 64 + 60) smod 127) mod 1024
        // = (1020 + 126) mod 1024 = 122; W3 = 1: F3 = (1020 + (3 + 1) smod 127) mod 1024 = 0.
        let mut o = [0u8; 16];
        put(&mut o, 0, 7, 0b1000110);
        put(&mut o, 7, 10, 1020);
        put(&mut o, 17, 7, 3);
        put(&mut o, 24, 6, 60);
        put(&mut o, 30, 6, 1);
        let l = decode(&o, false);
        assert_eq!(l.format, Some(ListFormat::Range128));
        assert_eq!(l.arfcns, vec![0, 122, 1020, 1023]);
    }

    #[test]
    fn variable_bit_map() {
        let mut o = [0u8; 16];
        put(&mut o, 0, 7, 0b1000111);
        put(&mut o, 7, 10, 1000);
        // RRFCN 1 = bit 17, RRFCN 30 = bit 46, RRFCN 111 = bit 127.
        put(&mut o, 17, 1, 1);
        put(&mut o, 46, 1, 1);
        put(&mut o, 127, 1, 1);
        let l = decode(&o, false);
        assert_eq!(l.format, Some(ListFormat::VariableBitMap));
        assert_eq!(l.arfcns, vec![6, 87, 1000, 1001]);
    }

    #[test]
    fn neighbour_2_format_id_and_reserved() {
        // SI 2ter: bit 127 (multiband) set does not change the format: variable bit map is 1 x 1 1 1.
        let mut o = [0u8; 16];
        put(&mut o, 0, 7, 0b1100111);
        put(&mut o, 7, 10, 10);
        assert_eq!(decode(&o, true).format, Some(ListFormat::VariableBitMap));
        // In the general format 11xxx is reserved.
        assert_eq!(decode(&o, false), FreqList::default());
        // Bit map 0 in 2ter: bit 128 = 0, bit 127 = multiband 1.
        let mut o = [0u8; 16];
        put(&mut o, 0, 2, 0b01);
        put(&mut o, 127, 1, 1);
        assert_eq!(decode(&o, true).arfcns, vec![1]);
    }

    #[test]
    fn range_program_matches_explicit_formulas() {
        // F16 of range 1024 with the long formula of 10.5.2.13.3.
        let mut w = vec![0u32; 18];
        for (k, v) in w.iter_mut().enumerate().skip(1) {
            *v = (k as u32 * 37) % 60 + 1;
        }
        let smod = |n: i64, m: i64| (n - 1).rem_euclid(m) + 1;
        let w_ = |k: usize| w[k] as i64;
        let f16 = smod(w_(1) - 512 + smod(w_(2) - 256 + smod(w_(4) - 128 + smod(w_(8) - 64 + w_(16), 127), 255), 511), 1023);
        assert_eq!(range_f(&w, 16, 1024) as i64, f16);
        let f13 = smod(w_(1) + smod(w_(3) - 256 + smod(w_(5) + w_(13), 255), 511), 1023);
        assert_eq!(range_f(&w, 13, 1024) as i64, f13);
        // Range 512, F17.
        let f17 = smod(w_(1) + smod(w_(3) - 128 + smod(w_(5) - 64 + smod(w_(9) - 32 + w_(17), 63), 127), 255), 511);
        assert_eq!(range_f(&w, 17, 512) as i64, f17);
    }

    #[test]
    fn random_octets_never_panic() {
        let mut x = 12345u64;
        for _ in 0..20000 {
            let o: [u8; 16] = std::array::from_fn(|_| {
                x ^= x << 13;
                x ^= x >> 7;
                x ^= x << 17;
                x as u8
            });
            let a = decode(&o, false);
            let b = decode(&o, true);
            assert!(a.arfcns.iter().chain(&b.arfcns).all(|&n| n < 1024));
        }
    }
}
