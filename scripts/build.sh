#!/bin/bash
# build.sh [out-dir] [all|quantize|board]
#
# The whole build, the same here and in .github/workflows/release.yml, which
# runs "quantize" (1-4a) on GitHub's runner and "board" (4b-5) on the one
# that reaches an RV1126 ($RKNPU_SSH, see board.py):
#   1. download the pinned weights and images (sources.txt), check their hashes
#   2. the rknn-toolkit 1.7.7 image (toolkit.sh), its wheel hash-checked
#   3. export each model in models.txt to head-less ONNX (export.py, this
#      host's Python with requirements-export.txt installed) and put NV12 in
#      front of it (nv12.py)
#   4. a. quantize it for the RV1126/RV1109 NPU (convert.py) in the toolkit's
#         container: sim/<name>.rknn
#      b. precompile it on the board (board.py precompile): <name>.rknn, what
#         the camera's mini runtime loads
#   5. run it on the board with the mini runtime (board.py raw) and check it
#      against FP32 (eval.py)
#   6. the licence-plate networks the same way (lpr.sh), checked against FP32
#      on synthetic plates; write SHA256SUMS
set -euo pipefail
src=$(cd "$(dirname "$0")/.." && pwd)
out=${1:-$src/out} stage=${2:-all}
case $stage in all | quantize | board) ;; *) echo "build.sh: no stage $stage" >&2; exit 2 ;; esac
mkdir -p "$out/onnx" "$out/images/cal" "$out/images/eval" && out=$(readlink -f "$out")
cache=$src/.cache
# The platform the toolkit quantizes for; the board precompiles for its own
# NPU, and an RV1126's model runs on an RV1109 (README).
platform=${RKNPU_PLATFORM:-rv1126}

bash "$src/scripts/fetch.sh" "$src/sources.txt" "$cache"
bash "$src/scripts/rknpu.sh" "$cache/rknpu"
[ "$stage" = board ] || bash "$src/scripts/toolkit.sh"
# The board's side (board/rknn_run.c), built here; "board" takes the one
# "quantize" built.
if [ "$stage" != board ]; then
	"${CROSS_COMPILE:-arm-linux-gnueabihf-}gcc" -O2 -Wall -Wextra \
		-I"$cache/rknpu/rknn/rknn_api/librknn_api/include" -o "$out/rknn_run" \
		"$src/board/rknn_run.c" -ldl
fi
[ "$stage" = quantize ] || python3 "$src/scripts/board.py" setup "$cache/rknpu" "$out/rknn_run"
[ -d "$cache/coco128" ] || unzip -qo -d "$cache" "$cache/coco128.zip"
grep -v '^#' "$src/images.txt" | while read -r set id _; do
	[ -n "$set" ] && cp "$cache/coco128/images/train2017/$id.jpg" "$out/images/$set/"
done

grep -v '^#' "$src/models.txt" | while read -r name weights h w keep groups; do
	[ -n "$name" ] || continue
	if [ "$stage" != board ]; then
		python3 "$src/scripts/export.py" "$cache/$weights" "$h" "$w" "$keep" "$out/onnx/$name.rgb.onnx"
		python3 "$src/scripts/nv12.py" "$out/onnx/$name.rgb.onnx" "$out/onnx/$name.onnx"
		bash "$src/scripts/in-tk.sh" "$out" python3 /src/scripts/convert.py "$name" "$h" "$w" \
			"$platform" /out < /dev/null
	fi
	[ "$stage" != quantize ] || continue
	python3 "$src/scripts/board.py" precompile "$name" "$out"
	rm -rf "$out/raw/$name"
	RKNPU_OUT=$out python3 "$src/scripts/board.py" raw "$name" "$h" "$w" \
		"$out/images/eval" "$out/raw/$name"
done

# The licence-plate networks, with the same stage: quantized here, precompiled
# and gated on the board (lpr.sh -> lpr_eval.md).
bash "$src/scripts/lpr.sh" "$out" "$cache" "$stage"

[ "$stage" != quantize ] || exit 0
python3 "$src/scripts/eval.py" "$out"
cd "$out" && sha256sum ./*.rknn ./lpr_stn_head.bin ./lpr_dec.bin | sed 's# \./# #' > SHA256SUMS &&
	cat SHA256SUMS
