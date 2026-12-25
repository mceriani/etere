//! Pictures as the stations send them (DAB+): JPEG (baseline and
//! progressive) and PNG, to 24-bit RGB. The data come from the air: whatever
//! they are, decoding ends, does not panic and takes a bounded memory.

pub mod dct;
pub mod enc;
mod jpeg;

/// Largest side decoded.
pub const MAX_SIDE: usize = 1024;

/// A decoded picture, 3 octets a point.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Picture {
    pub width: usize,
    pub height: usize,
    pub rgb: Vec<u8>,
}

/// File type of the data: extension, `None` if neither of the two.
pub fn kind(data: &[u8]) -> Option<&'static str> {
    if data.starts_with(&[0xFF, 0xD8]) {
        Some("jpg")
    } else if data.starts_with(b"\x89PNG\r\n\x1a\n") {
        Some("png")
    } else {
        None
    }
}

/// Decodes a JPEG or a PNG (transparent parts over black; an animated one:
/// its default picture).
pub fn decode(data: &[u8]) -> Result<Picture, String> {
    match kind(data) {
        Some("jpg") => jpeg::decode(data).map_err(|e| format!("JPEG: {e}")),
        Some(_) => decode_png(data),
        None => Err("neither JPEG nor PNG".into()),
    }
}

fn decode_png(data: &[u8]) -> Result<Picture, String> {
    use png::{BitDepth, ColorType, Decoder, Limits, Transformations};
    let err = |e: png::DecodingError| format!("PNG: {e}");
    let mut d = Decoder::new_with_limits(std::io::Cursor::new(data), Limits { bytes: 4 << 20 });
    d.set_ignore_text_chunk(true);
    d.set_ignore_iccp_chunk(true);
    d.set_transformations(Transformations::EXPAND | Transformations::STRIP_16);
    let info = d.read_header_info().map_err(err)?;
    let (width, height) = (info.width as usize, info.height as usize);
    if !(1..=MAX_SIDE).contains(&width) || !(1..=MAX_SIDE).contains(&height) {
        return Err(format!("PNG: size {width} x {height} not expected"));
    }
    let mut r = d.read_info().map_err(err)?;
    let size = r.output_buffer_size().filter(|&n| n <= 4 * width * height).ok_or("PNG: size not expected")?;
    let mut buf = vec![0u8; size];
    let out = r.next_frame(&mut buf).map_err(err)?;
    if (out.width as usize, out.height as usize) != (width, height) || out.bit_depth != BitDepth::Eight {
        return Err("PNG: size not expected".into());
    }
    let mut rgb = Vec::with_capacity(3 * width * height);
    // Over black: the colour in proportion to the opacity.
    let over = |c: u8, a: u8| ((c as u32 * a as u32 + 127) / 255) as u8;
    match out.color_type {
        ColorType::Rgb => rgb = buf,
        ColorType::Rgba => buf.as_chunks::<4>().0.iter().for_each(|p| rgb.extend([over(p[0], p[3]), over(p[1], p[3]), over(p[2], p[3])])),
        ColorType::Grayscale => buf.iter().for_each(|&g| rgb.extend([g; 3])),
        ColorType::GrayscaleAlpha => buf.as_chunks::<2>().0.iter().for_each(|p| rgb.extend([over(p[0], p[1]); 3])),
        ColorType::Indexed => return Err("PNG: palette not expanded".into()),
    }
    if rgb.len() != 3 * width * height {
        return Err("PNG: picture not whole".into());
    }
    Ok(Picture { width, height, rgb })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A progressive picture of 23 x 17 points, chroma at half size, written
    /// by libjpeg, and some of its points as libjpeg decodes it.
    const PROGRESSIVE: &str = "\
        ffd8ffe000104a46494600010100000100010000ffdb0043000d090a0b0a080d0b0a0b0e0e0d0f13201513121213271c1e17202e2931302e292d2c333a4a3e333646372c2d405741464c4e\
        525352323e5a615a50604a51524fffdb0043010e0e0e131113261515264f352d354f4f4f4f4f4f4f4f4f4f4f4f4f4f4f4f4f4f4f4f4f4f4f4f4f4f4f4f4f4f4f4f4f4f4f4f4f4f4f4f4f4f\
        4f4f4f4f4f4f4f4fffc20011080011001703012200021101031101ffc400190001000301010000000000000000000000000203040501ffc400170100030100000000000000000000000000\
        02030400ffda000c0301000210031000000197b8e6a2ebb20dbcbb8b5378d77fffc4001a100002030101000000000000000000000000010211210312ffda0008010100010502f74a3db548\
        b12d5210847fffc4001c1100020105010000000000000000000000000331010204122122ffda0008010301013f01c65a74f725abe0a2907fffc4001a110001050100000000000000000000\
        000001000310111321ffda0008010201013f012c9be2c27fffc400161000030000000000000000000000000000003031ffda0008010100063f02223fffc4001b1001000202030000000000\
        0000000000000111310010204151ffda0008010100013f21b178a83bbee826461419ae26ffda000c03010002000300000010ab3743ffc40019110002030100000000000000000000000011\
        3120216151ffda0008010301013f1032197cca704bffc4001811000203000000000000000000000000000021011071ffda0008010201013f10868462ff00ffc4001c100001040301000000\
        00000000000000000100101141213161a1ffda0008010100013f1032c46152b01d009af8bba01c8ed0166074bbb28dffd9\
        ";
    const POINTS: [((usize, usize), [u8; 3]); 8] = [((0, 0), [30, 225, 47]), ((22, 0), [219, 219, 129]), ((0, 16), [42, 76, 137]), ((22, 16), [210, 78, 200]), ((10, 8), [231, 38, 23]), ((6, 4), [145, 114, 49]), ((15, 12), [174, 120, 156]), ((18, 3), [178, 194, 131])];

    fn progressive() -> Vec<u8> {
        let h: Vec<u8> = PROGRESSIVE.bytes().filter(|b| b.is_ascii_hexdigit()).map(|b| (b as char).to_digit(16).unwrap() as u8).collect();
        h.as_chunks::<2>().0.iter().map(|p| p[0] << 4 | p[1]).collect()
    }

    /// An invented picture: shades and a sharp-edged square.
    fn image(w: usize, h: usize) -> Picture {
        let mut rgb = Vec::new();
        for y in 0..h {
            for x in 0..w {
                let inside = (w / 4..w / 2).contains(&x) && (h / 4..h / 2).contains(&y);
                rgb.extend(if inside { [240, 40, 20] } else { [(x * 200 / w) as u8, (y * 250 / h) as u8, ((x + y) % 256) as u8] });
            }
        }
        Picture { width: w, height: h, rgb }
    }

    #[test]
    fn progressive_as_libjpeg() {
        let p = decode(&progressive()).unwrap();
        assert_eq!((p.width, p.height), (23, 17));
        for ((x, y), want) in POINTS {
            let at = 3 * (y * 23 + x);
            for c in 0..3 {
                assert!(p.rgb[at + c].abs_diff(want[c]) <= 2, "point {x},{y}: {:?} for {want:?}", &p.rgb[at..at + 3]);
            }
        }
    }

    #[test]
    fn baseline_round_trip() {
        for (w, h) in [(160, 120), (17, 9), (1, 1), (8, 8)] {
            let p = image(w, h);
            let d = decode(&enc::jpeg(&p, 95)).unwrap();
            assert_eq!((d.width, d.height), (w, h));
            let mean = p.rgb.iter().zip(&d.rgb).map(|(a, b)| a.abs_diff(*b) as f64).sum::<f64>() / p.rgb.len() as f64;
            assert!(mean < 3.0, "{w}x{h}: {mean}");
        }
    }

    fn png_of(w: u32, h: u32, color: png::ColorType, data: &[u8]) -> Vec<u8> {
        let mut v = Vec::new();
        let mut e = png::Encoder::new(&mut v, w, h);
        e.set_color(color);
        e.set_depth(png::BitDepth::Eight);
        e.write_header().unwrap().write_image_data(data).unwrap();
        v
    }

    #[test]
    fn png_kinds_and_size() {
        let p = image(40, 30);
        assert_eq!(decode(&png_of(40, 30, png::ColorType::Rgb, &p.rgb)).unwrap(), p);
        // Over black: opaque, half, nothing.
        let d = decode(&png_of(3, 1, png::ColorType::Rgba, &[200, 100, 50, 255, 200, 100, 50, 128, 200, 100, 50, 0])).unwrap();
        assert_eq!(d.rgb, [200, 100, 50, 100, 50, 25, 0, 0, 0]);
        let d = decode(&png_of(2, 1, png::ColorType::GrayscaleAlpha, &[90, 255, 90, 0])).unwrap();
        assert_eq!(d.rgb, [90, 90, 90, 0, 0, 0]);
        assert!(decode(&png_of(1025, 1, png::ColorType::Grayscale, &[0; 1025])).is_err());
    }

    /// Damaged files: an error or a picture of the size said, never a panic;
    /// and each ends soon.
    #[test]
    fn damaged_files() {
        let p = image(64, 48);
        let files = [progressive(), enc::jpeg(&p, 60), png_of(64, 48, png::ColorType::Rgb, &p.rgb)];
        let mut x = 1u32;
        let mut next = |n: usize| {
            x = x.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            (x >> 8) as usize % n
        };
        let t = std::time::Instant::now();
        for i in 0..6000 {
            let mut f = files[i % 3].clone();
            for _ in 0..1 + next(8) {
                let at = 2 + next(f.len() - 2);
                f[at] = next(256) as u8;
            }
            if i % 5 == 0 {
                f.truncate(next(f.len()));
            }
            if let Ok(d) = decode(&f) {
                assert!(d.width <= MAX_SIDE && d.height <= MAX_SIDE && d.rgb.len() == 3 * d.width * d.height);
            }
        }
        assert!(t.elapsed().as_secs() < 60, "{:?}", t.elapsed());
        for f in [&[][..], &[0xFF, 0xD8], b"\x89PNG\r\n\x1a\n", b"GIF89a"] {
            assert!(decode(f).is_err());
        }
    }
}
