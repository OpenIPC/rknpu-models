#!/bin/bash
# rknpu.sh <cache-dir>: airockchip/rknpu's files rknpu.txt names, at its pinned
# commit, hash-checked, into <cache-dir>/<path>; a file the repository keeps as
# a symbolic link becomes one again.
set -euo pipefail
src=$(cd "$(dirname "$0")/.." && pwd)
commit=$(awk '$1 == "commit" {print $2}' "$src/rknpu.txt")
grep -vE '^(#|commit )' "$src/rknpu.txt" | while read -r path sha; do
	[ -n "$path" ] || continue
	dst=$1/$path
	if [ -L "$dst" ] || { [ -f "$dst" ] && echo "$sha  $dst" | sha256sum -c --status; }; then
		continue
	fi
	mkdir -p "$(dirname "$dst")"
	curl -sfL --retry 3 -o "$dst.part" "https://raw.githubusercontent.com/airockchip/rknpu/$commit/$path"
	echo "$sha  $dst.part" | sha256sum -c --quiet || { rm -f "$dst.part"; exit 1; }
	if [ "$(stat -c %s "$dst.part")" -lt 64 ] && ! grep -q '[^[:print:]]' "$dst.part"; then
		ln -sfn "$(cat "$dst.part")" "$dst" && rm "$dst.part"
	else
		mv "$dst.part" "$dst"
	fi
done
