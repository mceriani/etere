//! Inverse DCT of 8 x 8 blocks (JPEG and the Meteor-M pictures).

/// cos((2x + 1) u pi / 16) * c(u) / 2, `[u][x]`.
pub struct Dct8 {
    cos: [[f32; 8]; 8],
}

impl Default for Dct8 {
    fn default() -> Self {
        let mut cos = [[0f32; 8]; 8];
        for (u, row) in cos.iter_mut().enumerate() {
            let c = if u == 0 { std::f64::consts::FRAC_1_SQRT_2 } else { 1.0 };
            for (x, v) in row.iter_mut().enumerate() {
                *v = (c * 0.5 * ((2 * x + 1) as f64 * u as f64 * std::f64::consts::PI / 16.0).cos()) as f32;
            }
        }
        Dct8 { cos }
    }
}

impl Dct8 {
    /// One block (coefficients in natural order) into its place in `out`:
    /// 8 x 8 points from `at`, `stride` apart; + 128, rounded, clamped.
    pub fn inverse(&self, z: &[f32; 64], out: &mut [u8], at: usize, stride: usize) {
        // Rows of coefficients (v) to columns of points: tmp[v][x].
        let mut tmp = [[0f32; 8]; 8];
        for v in 0..8 {
            for x in 0..8 {
                let mut acc = 0f32;
                for u in 0..8 {
                    acc += self.cos[u][x] * z[v * 8 + u];
                }
                tmp[v][x] = acc;
            }
        }
        for y in 0..8 {
            for x in 0..8 {
                let mut acc = 0f32;
                for (v, t) in tmp.iter().enumerate() {
                    acc += self.cos[v][y] * t[x];
                }
                out[at + y * stride + x] = (acc + 128.0).round().clamp(0.0, 255.0) as u8;
            }
        }
    }

    /// Forward DCT of a block of points less 128 (the encoder of the tests).
    pub fn forward(&self, p: &[f32; 64]) -> [f32; 64] {
        let mut z = [0f32; 64];
        for v in 0..8 {
            for u in 0..8 {
                let mut acc = 0f32;
                for y in 0..8 {
                    for x in 0..8 {
                        acc += p[y * 8 + x] * self.cos[v][y] * self.cos[u][x];
                    }
                }
                z[v * 8 + u] = acc;
            }
        }
        z
    }
}
