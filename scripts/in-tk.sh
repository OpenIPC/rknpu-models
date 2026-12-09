#!/bin/bash
# in-tk.sh <out> <command...>: a command in the rknpu-tk container, with this
# repository at /src and <out> at /out.
src=$(cd "$(dirname "$0")/.." && pwd)
out=$1; shift
# OPENBLAS_CORETYPE: numpy 1.18.5's OpenBLAS picks its kernels by CPU, and
# where it does not know the CPU it falls back to the generic SSE3 one
# (Prescott), whose sums round otherwise: a hosted runner's calibration came
# out different, the spotter finding 185 plates of 195 where 190 were
# found here, and the detector's thresholds moved. Haswell's kernels (AVX2,
# which every runner has) make the quantization the same on any machine.
exec docker run --rm -u "$(id -u):$(id -g)" -e HOME=/tmp -e OPENBLAS_CORETYPE=Haswell \
	-v "$src:/src:ro" -v "$out:/out" \
	-w /tmp rknpu-tk "$@"
