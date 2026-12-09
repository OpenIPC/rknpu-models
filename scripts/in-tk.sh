#!/bin/bash
# in-tk.sh <out> <command...>: a command in the rknpu-tk container, with this
# repository at /src and <out> at /out.
src=$(cd "$(dirname "$0")/.." && pwd)
out=$1; shift
# OPENBLAS_CORETYPE: numpy 1.18.5's OpenBLAS picks its kernels by CPU, and
# where it does not know the CPU it falls back to the generic SSE3 one
# (Prescott), whose sums round otherwise: a hosted runner's calibration came
# out different, the spotter finding 185 plates of 195 where 190 were
# found here. Haswell's kernels (AVX2, which every runner has) remove that
# fallback. It does not make the quantization byte-identical everywhere: a
# hosted run with this pin still differs from one on an AVX2-only desktop,
# likely other code picked by CPU at run time (AVX-512). The board gate is
# what each release is held to, not a match with an earlier build.
exec docker run --rm -u "$(id -u):$(id -g)" -e HOME=/tmp -e OPENBLAS_CORETYPE=Haswell \
	-v "$src:/src:ro" -v "$out:/out" \
	-w /tmp rknpu-tk "$@"
