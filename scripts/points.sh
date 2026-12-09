#!/bin/bash
# points.sh <out-dir> <val2017 images> <instances_val2017.json>
#
# The presets' operating points: each model's detections on all of COCO
# val2017 from the precompiled model on an RV1126 ($RKNPU_SSH, board.py
# dets), scored by operating_points.py. Writes <out>/<name>.json, which
# majestic reads beside the model, and points.md. One board, so one model at
# a time: about 15 minutes each, most of it the pictures' way there.
#
# A model reuse_points.sh found unchanged since the last release (listed in
# <out>/points.reused) keeps that release's points and is not run again; with
# every model reused, COCO is not read at all.
set -euo pipefail
src=$(cd "$(dirname "$0")/.." && pwd)
out=$(readlink -f "$1")
reused() { [ -f "$out/points.reused" ] && grep -qx "$1" "$out/points.reused"; }
mkdir -p "$out/dets"; : > "$out/points.md"
grep -v '^#' "$src/models.txt" | while read -r name _ h w _ groups; do
	[ -n "$name" ] || continue
	if reused "$name"; then
		{ echo "### $name"; echo; cat "$out/$name.points.md"; echo; } >> "$out/points.md"
		continue
	fi
	inst=$(readlink -f "$3")
	RKNPU_OUT=$out python3 "$src/scripts/board.py" dets "$name" "$h" "$w" "$2" \
		"$out/dets/$name.txt"
	# A short count is pictures that did not run, which would skew every
	# threshold.
	n=$(awk '$1 == "#" && $2 == "frames" { t += $3 } END { print t + 0 }' "$out/dets/$name.txt")
	[ "$n" -eq 5000 ] || { echo "$name: $n of 5000 frames run"; exit 1; }
	python3 "$src/scripts/operating_points.py" "$inst" "$out/dets/$name.txt" \
		"$out/$name.json" "$out/$name.points.md" "$w" "$h" "$groups"
	{ echo "### $name"; echo; cat "$out/$name.points.md"; echo; } >> "$out/points.md"
done
# What each model is (manifests.json), into its .json: after the points,
# which write that file, and before the sums, which cover it.
python3 "$src/scripts/manifest.py" "$out" "$src/manifests.json"
cd "$out" && shopt -s nullglob && sha256sum ./*.rknn ./lpr_stn_head.bin ./lpr_dec.bin ./*.json | sed 's# \./# #' > SHA256SUMS && cat SHA256SUMS
