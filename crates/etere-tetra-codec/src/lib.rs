//! TETRA speech traffic channel (TCH/S) channel coding, ETSI EN 300 395-2
//! clause 5 (optional dependency behind the `tetra-voice` feature, off by
//! default).
//!
//! What is here:
//! * [`channel`]: an implementation of the TCH/S channel encoder and decoder
//!   written from the standard's definitions: three sensitivity classes,
//!   8-bit CRC on class 2 (4 bits with frame stealing), rate-compatible
//!   punctured convolutional code (constraint length 5, generators 1F, 1B,
//!   15 hex; class 1 at 8/12, class 2 at 8/18, or 8/17 with frame
//!   stealing), matrix interleaving 24 x 18 for a full slot and block
//!   interleaving (K = 216, a = 101) for the half slot left after a stolen
//!   first half. The decoder is a full-traceback soft-decision Viterbi with
//!   the terminated trellis; the bad frame indicator is the CRC check, as
//!   the standard defines it. The parameter tables in `tables.rs` (class
//!   orderings, CRC bit selections, puncturing patterns) are the parameter
//!   values defined by EN 300 395-2 clause 5; `tools/gen_tables.py` writes
//!   them from `ARRAYS.TAB` of the user's own copy of the reference
//!   package.
//! * [`refformat`]: writers of the file formats of the reference package's
//!   programs (the speech decoder's input of BFI + 137 bits per frame and the
//!   channel decoder's input of 432 soft bits per slot), so that frames
//!   recovered by Etere can be fed to the official ETSI programs.
//!
//! What is not here: the ACELP speech decoder (137 bits -> 240 samples).
//! The standard defines it by its fixed-point reference C code; this crate
//! does not contain a translation of that code. Etere loads that code,
//! compiled unmodified from the ETSI package by whoever builds Etere
//! (`tools/tetra-sdec/`), as a shared library.

pub mod channel;
pub mod refformat;
mod tables;

#[cfg(test)]
mod tests {
    /// The generated tables against `ARRAYS.TAB`, parsed again here, when
    /// the reference package is on this machine (`ETERE_ETSI_TAB`: its path).
    #[test]
    fn generated_tables_match_the_reference_file() {
        let path = std::env::var("ETERE_ETSI_TAB").unwrap_or_default();
        let Ok(raw) = std::fs::read(&path) else {
            eprintln!("ETERE_ETSI_TAB not set or not readable: comparison skipped");
            return;
        };
        let text = String::from_utf8_lossy(&raw);
        // Drop comments.
        let mut clean = String::new();
        let mut rest = &text[..];
        while let Some(i) = rest.find("/*") {
            clean.push_str(&rest[..i]);
            rest = rest[i..].find("*/").map_or("", |j| &rest[i + j + 2..]);
        }
        clean.push_str(rest);
        let array = |name: &str| -> Vec<u8> {
            let key = format!("Word16\t{name}[");
            let alt = format!("Word16 {name}[");
            let at = clean.find(&key).or_else(|| clean.find(&alt)).unwrap_or_else(|| panic!("{name} not found"));
            let body = &clean[at..];
            let open = body.find('{').expect("{");
            let close = body.find('}').expect("}");
            body[open + 1..close].split(',').map(|v| v.trim().parse().expect("number")).collect()
        };
        use crate::tables::*;
        let ours: [(&str, &[u8]); 18] = [
            ("TAB0", &TAB0),
            ("TAB1", &TAB1),
            ("TAB2", &TAB2),
            ("A1", &A1),
            ("A2", &A2),
            ("Fs_A2", &FS_A2),
            ("TAB_CRC1", &TAB_CRC1),
            ("TAB_CRC2", &TAB_CRC2),
            ("TAB_CRC3", &TAB_CRC3),
            ("TAB_CRC4", &TAB_CRC4),
            ("TAB_CRC5", &TAB_CRC5),
            ("TAB_CRC6", &TAB_CRC6),
            ("TAB_CRC7", &TAB_CRC7),
            ("TAB_CRC8", &TAB_CRC8),
            ("Fs_TAB_CRC1", &FS_TAB_CRC1),
            ("Fs_TAB_CRC2", &FS_TAB_CRC2),
            ("Fs_TAB_CRC3", &FS_TAB_CRC3),
            ("Fs_TAB_CRC4", &FS_TAB_CRC4),
        ];
        let mut n = 0;
        for (name, v) in ours {
            assert_eq!(array(name), v, "{name}");
            n += v.len();
        }
        eprintln!("{} tables, {n} values equal to ARRAYS.TAB", ours.len());
    }
}
