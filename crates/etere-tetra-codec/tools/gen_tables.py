#!/usr/bin/env python3
"""Generates src/tables.rs: the TCH/S channel coding parameters (sensitivity
class orderings, CRC bit selections, puncturing patterns) read from the
ARRAYS.TAB file of the EN 300 395-2 reference package (the user's own copy,
downloaded from ETSI; it is not in this repository).

Usage: python tools/gen_tables.py path/to/ARRAYS.TAB
Only these short parameter arrays are taken; nothing else of the package.
"""
import re
import sys
from pathlib import Path

WANTED = ["TAB0", "TAB1", "TAB2", "A1", "A2", "Fs_A2"] + \
    [f"TAB_CRC{i}" for i in range(1, 9)] + [f"Fs_TAB_CRC{i}" for i in range(1, 5)]


def parse(text):
    text = re.sub(r"/\*.*?\*/", "", text, flags=re.S)
    out = {}
    for m in re.finditer(r"const\s+Word16\s+(\w+)\s*\[[^\]]*\]\s*=\s*\{([^}]*)\}", text):
        out[m.group(1)] = [int(v) for v in re.findall(r"-?\d+", m.group(2))]
    return out


def main():
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    src = Path(sys.argv[1])
    arrays = parse(src.read_text(encoding="latin-1"))
    lines = [
        "// TCH/S channel coding parameters: the parameter values defined by ETSI",
        "// EN 300 395-2 clause 5 (sensitivity class orderings, CRC bit selections,",
        "// puncturing patterns). Written by tools/gen_tables.py from ARRAYS.TAB of",
        "// the reference package. Do not edit.",
        "",
    ]
    for name in WANTED:
        v = arrays[name]
        rust = name.upper()
        body = ", ".join(str(x) for x in v)
        lines.append(f"pub const {rust}: [u8; {len(v)}] = [{body}];")
    out = Path(__file__).resolve().parent.parent / "src" / "tables.rs"
    out.write_text("\n".join(lines) + "\n", encoding="ascii", newline="\n")
    print(f"{out}: {len(WANTED)} arrays, {sum(len(arrays[n]) for n in WANTED)} values")


if __name__ == "__main__":
    main()
