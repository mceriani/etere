//! `--picture-test <file> <out.rgb>`: one JPEG or PNG through the decoder of
//! the DAB+ pictures (command line only). Prints `picture <w>x<h>` and writes
//! 24-bit RGB; a picture that cannot be decoded: one line and exit code 2.

use std::process::ExitCode;

pub fn run(args: &[String]) -> ExitCode {
    match decode(args) {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            println!("not decoded: {e}");
            ExitCode::from(2)
        }
    }
}

fn decode(args: &[String]) -> Result<(), String> {
    let v: Vec<&String> = args.iter().filter(|a| !matches!(a.as_str(), "--picture-test" | "--no-log")).collect();
    let [file, out] = v[..] else { return Err("--picture-test wants <file> <out.rgb>".into()) };
    let data = std::fs::read(file).map_err(|e| format!("{file}: {e}"))?;
    let p = etere_dsp::picture::decode(&data)?;
    std::fs::write(out, &p.rgb).map_err(|e| format!("{out}: {e}"))?;
    println!("picture {}x{}", p.width, p.height);
    Ok(())
}
