//! A bit string, MSB first, with hexadecimal display.

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Bits {
    bytes: Vec<u8>,
    len: usize,
}

impl Bits {
    pub fn from_bits(b: &[u8]) -> Self {
        let mut bytes = vec![0u8; b.len().div_ceil(8)];
        for (i, &v) in b.iter().enumerate() {
            if v != 0 {
                bytes[i / 8] |= 0x80 >> (i % 8);
            }
        }
        Self { bytes, len: b.len() }
    }

    pub fn from_bytes(b: &[u8], len: usize) -> Self {
        assert!(len <= 8 * b.len());
        let mut bytes = b[..len.div_ceil(8)].to_vec();
        if !len.is_multiple_of(8) {
            let last = bytes.len() - 1;
            bytes[last] &= 0xFFu8 << (8 - len % 8);
        }
        Self { bytes, len }
    }

    pub fn len(&self) -> usize {
        self.len
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    pub fn bit(&self, i: usize) -> u8 {
        (self.bytes[i / 8] >> (7 - i % 8)) & 1
    }

    pub fn to_vec(&self) -> Vec<u8> {
        (0..self.len).map(|i| self.bit(i)).collect()
    }

    /// Bytes, MSB first, the last one padded with zeros.
    pub fn bytes(&self) -> &[u8] {
        &self.bytes
    }

    /// `n` bits from `start` as bytes (MSB first, padded), or None past the end.
    pub fn slice(&self, start: usize, n: usize) -> Option<Bits> {
        if start + n > self.len {
            return None;
        }
        let v: Vec<u8> = (start..start + n).map(|i| self.bit(i)).collect();
        Some(Bits::from_bits(&v))
    }

    /// Bitwise complement.
    pub fn inverted(&self) -> Bits {
        let v: Vec<u8> = (0..self.len).map(|i| 1 - self.bit(i)).collect();
        Bits::from_bits(&v)
    }

    /// Unsigned value of `n` <= 64 bits from `start`.
    pub fn value(&self, start: usize, n: usize) -> Option<u64> {
        if n > 64 || start + n > self.len {
            return None;
        }
        Some((start..start + n).fold(0u64, |acc, i| (acc << 1) | self.bit(i) as u64))
    }

    /// Hexadecimal, last nibble padded with zeros.
    pub fn hex(&self) -> String {
        let nib = self.len.div_ceil(4);
        let mut s = String::with_capacity(nib);
        for i in 0..nib {
            let b = self.bytes[i / 2];
            let v = if i % 2 == 0 { b >> 4 } else { b & 15 };
            s.push(char::from_digit(v as u32, 16).expect("nibble").to_ascii_uppercase());
        }
        s
    }

    /// Position of the first occurrence of `pattern` (as bits) at or after `from`.
    pub fn find(&self, pattern: &Bits, from: usize) -> Option<usize> {
        if pattern.len == 0 || pattern.len > self.len {
            return None;
        }
        (from..=self.len - pattern.len).find(|&s| (0..pattern.len).all(|k| self.bit(s + k) == pattern.bit(k)))
    }
}

impl std::fmt::Display for Bits {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{{{}}}{}", self.len, self.hex())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hex_and_values() {
        let b = Bits::from_bits(&[1, 0, 1, 0, 1, 1, 1, 1, 0, 1]);
        assert_eq!(b.hex(), "AF4");
        assert_eq!(b.value(0, 4), Some(10));
        assert_eq!(b.value(4, 6), Some(0b111101));
        assert_eq!(b.to_string(), "{10}AF4");
        assert_eq!(b.find(&Bits::from_bits(&[1, 1, 1, 1]), 0), Some(4));
        assert_eq!(Bits::from_bytes(&[0xFF, 0xFF], 12).hex(), "FFF");
    }
}
