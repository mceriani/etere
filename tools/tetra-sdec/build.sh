#!/bin/sh
# Builds the TETRA speech decoder library that Etere loads (feature
# `tetra-voice`) from the ETSI EN 300 395-2 reference package, which the
# user downloads from ETSI. The ETSI sources are compiled unmodified; nothing
# is downloaded and nothing of the package is kept or copied into Etere.
#
# Usage: tools/tetra-sdec/build.sh <en_30039502v010303p0.zip | C-CODE folder> [output folder]
#
# The compiler is $CC, else the first of cc, gcc, clang. The output file
# name follows the compiler's target: tetra-sdec.dll (Windows),
# libtetra-sdec.dylib (macOS), libtetra-sdec.so (Linux and other Unix).
# See README.md beside this script.

set -eu

# ETSI EN 300 395-2 V1.3.3, file en_30039502v010303p0.zip (829857 bytes).
ZIP_SHA256=06fa7611fc92d46a2c0fb173aa3e007dc80a0c3f03b94eb8ed181c9b7e5f3034

# The speech decoder's files of the package's C-CODE folder (the reference
# makefile's `sdecoder` target without its main program SDECODER.C), with
# the SHA-256 of each as found in that zip.
FILES='
cd7b344e97209eb1ce3b82820690b886579b32b6626e994b18851bc7d7d321be SDEC_TET.C
829bcd424847f3885aa54400d60f56d802f89a7d390e31c3e529d6353d5236d2 SUB_SC_D.C
60cee504f24bb599cc773fa1397698230c0abfd7ea3bed8ad356fcd463e84fa2 SUB_DSP.C
4a637b4f86b357b358799ff2fb7db8dd74c5f537c57f79d4978236d0900482f3 FBAS_TET.C
72a5f0fcad229f57b04831b2598d153fe84d5839b7005b044c480fed7b513cc6 FEXP_TET.C
d60f1c321e5d9ae99f322f54399c04d7b549f9d4202943acf9e5767f766456b4 FMAT_TET.C
feea8633a03a1a74fe13b486e1ed29447f31ea150efaf71538a39437c6e7fcba TETRA_OP.C
c0440729bcdb63e11449b4f167f42b7daf1c9538636ee27fc7720ed1839bffd9 SOURCE.H
4be7c08d4c10a2bba22111f5dc40f3449e04d200258b37955a29ab005d0f726b CLSP_334.TAB
b355633654554930cb690375b898e19e8198dddb1563cdbde3ad46be638a9a8a ENER_QUA.TAB
67677336b02c4f7cd81c994988cb3c2964b432148b807e2f5cf0712ee86f7831 GRID.TAB
bd6d4fb152f97a31b0f3a0db0c4adbb088b7064c6ecb9c123fde25e71fa0d1b2 LAG_WIND.TAB
f7be8db06f06a56ec78aae97d8fa663981540d93e93b7e8135388b097cf8f36f WINDOW.TAB
ccd0389e96bf275234ed2ed4df20447d4202f3e4bde830c9a8d824a00aab6ef6 INV_SQRT.TAB
bc122f6e0509b74449fb19727afcfaf323581c02659ce99f71f963833934a62f LOG2.TAB
498efee8bec7cb6c42487e2e3cf6abc3eb267541dcdf994e810723b0b2bbea34 POW2.TAB
'
SOURCES='SDEC_TET.C SUB_SC_D.C SUB_DSP.C FBAS_TET.C FEXP_TET.C FMAT_TET.C TETRA_OP.C'
# The flags the Windows library of 2026-12-09 was built with.
CFLAGS_REF='-O2 -fwrapv -fno-strict-aliasing -std=gnu89 -w'

die() {
    echo "tetra-sdec: $*" >&2
    exit 1
}

[ $# -ge 1 ] && [ $# -le 2 ] || die "usage: $0 <en_30039502v010303p0.zip | C-CODE folder> [output folder]"
INPUT=$1
OUTDIR=${2:-.}
HERE=$(cd "$(dirname "$0")" && pwd)
[ -d "$OUTDIR" ] || die "the output folder $OUTDIR does not exist"
OUTDIR=$(cd "$OUTDIR" && pwd)

sha256_of() {
    if command -v sha256sum >/dev/null 2>&1; then
        sha256sum "$1" | cut -d' ' -f1
    elif command -v shasum >/dev/null 2>&1; then
        shasum -a 256 "$1" | cut -d' ' -f1
    elif command -v openssl >/dev/null 2>&1; then
        openssl dgst -sha256 "$1" | sed 's/.*= *//'
    else
        die "a program for the SHA-256 is missing (sha256sum, shasum or openssl)"
    fi
}

# The compiler.
if [ -n "${CC:-}" ]; then
    command -v "$CC" >/dev/null 2>&1 || die "compiler not found: CC=$CC"
else
    for c in cc gcc clang; do
        if command -v "$c" >/dev/null 2>&1; then
            CC=$c
            break
        fi
    done
    [ -n "${CC:-}" ] || die "no C compiler found (cc, gcc, clang): install one or give it with CC=..."
fi
MACHINE=$("$CC" -dumpmachine 2>/dev/null) || die "the compiler $CC does not answer (-dumpmachine)"

case $MACHINE in
    *mingw* | *windows* | *cygwin* | *msys*) KIND=windows OUT=tetra-sdec.dll ;;
    *apple* | *darwin*) KIND=macos OUT=libtetra-sdec.dylib ;;
    *) KIND=unix OUT=libtetra-sdec.so ;;
esac

WORK=$(mktemp -d 2>/dev/null || mktemp -d -t tetra-sdec)
trap 'rm -rf "$WORK"' EXIT INT TERM

# The package: the zip (checked, then extracted) or an extracted folder.
if [ -f "$INPUT" ]; then
    sum=$(sha256_of "$INPUT")
    [ "$sum" = "$ZIP_SHA256" ] || die "$INPUT is not the expected package (SHA-256 $sum, expected $ZIP_SHA256): nothing built"
    if command -v unzip >/dev/null 2>&1; then
        unzip -q "$INPUT" 'C-CODE/*' -d "$WORK/pkg" || die "extraction of $INPUT failed"
    elif command -v bsdtar >/dev/null 2>&1; then
        mkdir "$WORK/pkg" && bsdtar -xf "$INPUT" -C "$WORK/pkg" C-CODE || die "extraction of $INPUT failed"
    else
        die "unzip (or bsdtar) is missing to extract $INPUT"
    fi
    PKG=$WORK/pkg/C-CODE
elif [ -d "$INPUT" ]; then
    PKG=$INPUT
else
    die "$INPUT does not exist"
fi

# Every file checked against the package, then copied under a lower-case
# name: the sources include "source.h", "grid.tab" etc. while the package
# names its files in upper case (matters on case-sensitive file systems).
mkdir "$WORK/src"
while read -r want name; do
    [ -n "$name" ] || continue
    [ -f "$PKG/$name" ] || die "$name is missing from $PKG: nothing built"
    got=$(sha256_of "$PKG/$name")
    [ "$got" = "$want" ] || die "$PKG/$name differs from the V1.3.3 package (SHA-256 $got): nothing built"
    cp "$PKG/$name" "$WORK/src/$(echo "$name" | tr 'A-Z' 'a-z')"
done <<LIST
$FILES
LIST
# Our own build files (no ETSI code).
cp "$HERE/lp64.h" "$HERE/exports.map" "$HERE/exports.txt" "$WORK/src/"

LOWER=$(echo "$SOURCES" | tr 'A-Z' 'a-z')
case $KIND in
    windows) EXTRA='-shared' ;;
    macos) EXTRA='-fPIC -shared -Wl,-exported_symbols_list,exports.txt' ;;
    *) EXTRA='-fPIC -shared -Wl,--version-script=exports.map' ;;
esac

echo "tetra-sdec: $CC ($MACHINE) -> $OUTDIR/$OUT"
# shellcheck disable=SC2086
(cd "$WORK/src" && "$CC" $CFLAGS_REF -include lp64.h -I. -x c $LOWER $EXTRA -o "$WORK/$OUT") \
    || die "build failed"
cp "$WORK/$OUT" "$OUTDIR/$OUT"
echo "tetra-sdec: written $OUTDIR/$OUT"
