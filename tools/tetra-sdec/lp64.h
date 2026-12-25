/*
 * Etere build file, not part of the ETSI package (contains no ETSI code).
 *
 * The reference decoder declares its 32-bit type as `long`. On LP64 systems
 * (64-bit Linux, macOS, the BSDs) `long` is 64 bits, which would change its
 * fixed-point arithmetic; on Windows (LLP64) it is 32 bits. build.sh gives
 * this header to the compiler with -include before each source: on LP64 it
 * makes `long` mean `int` (32 bits) in the decoder's sources, after
 * including the C library headers they use, so that those keep the real
 * `long`. Elsewhere (Windows) it does nothing.
 */
#if defined(__LP64__) || defined(_LP64)
#include <stdio.h>
#include <stdlib.h>
#define long int
#endif
