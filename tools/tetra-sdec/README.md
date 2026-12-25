# TETRA voice decoder (`tetra-sdec`)

Etere plays clear TETRA voice (feature `tetra-voice`, off by default) with
the ETSI EN 300 395-2 reference voice decoder, used **unmodified**. Its C
code is not in the repository and never goes into it: whoever builds Etere
downloads the official package from ETSI and, with this recipe, makes a
shared library of it, which Etere loads when the voice starts. Without the
library Etere works all the same: the Digital tab says
`TETRA voice: decoder not installed (<file name>)`.

## The package

- Document: ETSI EN 300 395-2 V1.3.3, *TETRA and Critical Communications
  Evolution (TCCE); Speech codec for full-rate traffic channel; Part 2: TETRA
  codec*.
- Page: <https://www.etsi.org/deliver/etsi_en/300300_300399/30039502/01.03.03_60/>
- File: `en_30039502v010303p0.zip` (829857 bytes), the C code that comes
  with the document (`en_30039502v010303p.pdf`).
- SHA-256: `06fa7611fc92d46a2c0fb173aa3e007dc80a0c3f03b94eb8ed181c9b7e5f3034`

The recipe accepts only this file (or its extracted `C-CODE` folder, with the
decoder files identical to those of the package): with another zip or with
different files it stops without building anything. It downloads nothing by
itself.

## Building

A C compiler (`cc`, `gcc` or `clang`), `unzip` and a POSIX shell are needed.

```sh
tools/tetra-sdec/build.sh ~/Downloads/en_30039502v010303p0.zip [output folder]
```

The compiler is chosen with `CC=...` (otherwise the first of `cc`, `gcc`,
`clang`); the file name depends on the system it builds for:

| System | File |
|---|---|
| Linux and other Unix | `libtetra-sdec.so` |
| macOS | `libtetra-sdec.dylib` |
| Windows | `tetra-sdec.dll` |

On Windows, from Git Bash with LLVM-MinGW:

```sh
CC=/path/llvm-mingw/bin/x86_64-w64-mingw32-clang tools/tetra-sdec/build.sh en_30039502v010303p0.zip
```

What it does: it checks the SHA-256 of the zip, extracts `C-CODE` into a
temporary folder, checks the SHA-256 of each decoder file and copies it with
a lower-case name (the sources include `source.h`, `grid.tab` and so on, the
package names them in upper case), builds the sources of the reference
makefile's `sdecoder` program except its `main`
(`SDEC_TET.C SUB_SC_D.C SUB_DSP.C FBAS_TET.C FEXP_TET.C FMAT_TET.C
TETRA_OP.C`) with `-O2 -fwrapv -fno-strict-aliasing -std=gnu89 -w` plus
`-shared` (and `-fPIC` outside Windows), writes the library and deletes the
temporary folder.

The three files next to the script are ours and contain no ETSI code:

- `lp64.h`: the reference uses `long` as a 32-bit type. On 64-bit Linux and
  macOS `long` is 64 bits and would change the fixed-point arithmetic; this
  file, given to the compiler with `-include`, makes `long` count as `int` in
  the decoder sources. On Windows it does nothing.
- `exports.map` (Linux) and `exports.txt` (macOS): the library exports only
  the four functions Etere uses (`Init_Decod_Tetra`, `Bits2prm_Tetra`,
  `Decod_Tetra`, `Post_Process`); the rest stays internal, so the decoder's
  functions (for example its `round`) are not mixed up with those of the same
  name in the C library.

## Where to put it

In the folder of the Etere executable (next to `etere` / `etere.exe`), or
anywhere else, giving the full path in the environment variable
`ETERE_TETRA_SDEC`. To check that it is found, on a TETRA recording
(frequency `F` in MHz, gains of the recording):

```sh
etere --listen-test --vfo F --iq-file recording.iq --mode NFM --digital auto --lna 32 --vga 24 --seconds 60 --wav voice.wav --no-log
```

The line `TETRA voice: voice decoder found (<path>)` says that the library is
loaded; `not installed (...)` says why not (file not found, library that does
not load, missing function).

The package, the extracted folder and the built library must not be put in
the repository.
