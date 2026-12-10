#!/bin/bash
# lpr.sh <out> <cache> [all|quantize|board]: the licence-plate networks majestic
# reads plates with -- spotter, STN (its head in lpr_stn_head.bin) and
# recognizer -- the decoder it runs on the CPU, the country head and the
# manifest majestic reads the model by (alphabet, plate formats, countries,
# and the set's files), from the lpr-*-onnx sources in sources.txt; called by
# build.sh with its stage. The set is named after its model --
# lpr-world-v2.json, lpr-world-v2-rec.rknn, lpr-spotter-v13b.rknn, ...
# (lpr_set.py) -- and built under working names (lpr_rec.rknn, ...) in
# between.
#
# Calibrated on synthetic plates pasted into COCO128 pictures (lpr_cal.py),
# not on photographs of real ones, and checked against FP32 on a second
# synthetic set on the board (lpr_eval.py -> lpr_eval.md, which fails the
# build).
set -euo pipefail
src=$(cd "$(dirname "$0")/.." && pwd)
out=$1 cache=$2 stage=${3:-all} platform=${RKNPU_PLATFORM:-rv1126}
nets="lpr_spotter lpr_stn lpr_rec"
if [ "$stage" != board ]; then
	rm -rf "$out/lpr" "$out/raw/lpr" "$out/lpr-onnx" && mkdir -p "$out/lpr-onnx"
	tar -xzf "$cache/lpr-world-v2-onnx.tar.gz" -C "$out/lpr-onnx"
	python3 "$src/scripts/lpr_set.py" in "$out/lpr-onnx" "$out"
	python3 "$src/scripts/lpr_front.py" "$out/lpr-onnx" "$out"
	unzip -qo -j -d "$cache" "$cache/dejavu-fonts-ttf-2.37.zip" \
		'dejavu-fonts-ttf-2.37/ttf/DejaVuSansCondensed-Bold.ttf'
	font=$cache/DejaVuSansCondensed-Bold.ttf coco=$cache/coco128/images/train2017
	python3 "$src/scripts/lpr_cal.py" "$coco" "$font" "$out" "$out/lpr/cal" 300 1
	python3 "$src/scripts/lpr_cal.py" "$coco" "$font" "$out" "$out/lpr/eval" 300 2
	for m in $nets; do
		bash "$src/scripts/in-tk.sh" "$out" python3 /src/scripts/convert_lpr.py "$m" \
			"$platform" /out < /dev/null
	done
fi
[ "$stage" != quantize ] || exit 0
board() { RKNPU_OUT=$out python3 "$src/scripts/board.py" "$@"; }
for m in $nets; do board precompile "$m" "$out"; done
python3 "$src/scripts/lpr_eval.py" inputs "$out"
board npz lpr_spotter "$out/lpr/eval/in/spot" "$out/raw/lpr/spot"
board npz lpr_stn "$out/lpr/eval/in/stn" "$out/raw/lpr/stn"
python3 "$src/scripts/lpr_eval.py" rects "$out"
board npz lpr_rec "$out/lpr/eval/in/rec" "$out/raw/lpr/rec"
python3 "$src/scripts/lpr_eval.py" report "$out"
python3 "$src/scripts/lpr_set.py" out "$out" .rknn
