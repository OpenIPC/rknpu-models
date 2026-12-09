#!/bin/bash
# toolkit.sh: the rknpu-tk image, rknn-toolkit 1.7.7 in Ubuntu 20.04, built
# once. The wheel comes from airockchip/rknn-toolkit's v1.7.7 release (the
# packages tarball), hash-checked; .cache keeps it.
set -euo pipefail
src=$(cd "$(dirname "$0")/.." && pwd)
docker image inspect rknpu-tk >/dev/null 2>&1 && exit 0
tgz=$src/.cache/rknn-toolkit-v1.7.7-packages.tar.gz
whl=rknn_toolkit-1.7.7-cp38-cp38-linux_x86_64.whl
url=https://github.com/airockchip/rknn-toolkit/releases/download/v1.7.7/rknn-toolkit-v1.7.7-packages.tar.gz
mkdir -p "$src/.cache"
if ! echo "699518a5792b66d5f7bdc627342c20a8  $tgz" | md5sum -c --status 2>/dev/null; then
	curl -sfL --retry 3 -o "$tgz.part" "$url"
	echo "699518a5792b66d5f7bdc627342c20a8  $tgz.part" | md5sum -c --quiet
	mv "$tgz.part" "$tgz"
fi
ctx=$(mktemp -d) && trap 'rm -rf "$ctx"' EXIT
tar xzf "$tgz" -C "$ctx" "packages/$whl"
# The release lists each wheel's md5 beside it.
echo "eeee336dc17f629c33094f5dc9c94567  $ctx/packages/$whl" | md5sum -c --quiet
mkdir "$ctx/wheels" && mv "$ctx/packages/$whl" "$ctx/wheels/"
cp "$src/docker/requirements.txt" "$ctx/wheels/" && cp "$src/docker/Dockerfile" "$ctx/"
# Every dependency's wheel, fetched here rather than in the build, whose
# network may be another's. By a Python 3.8 ($PY38), the image's own: a newer
# one judges the dependencies' version markers for itself and leaves some out.
"${PY38:-python3.8}" -m pip download -q --only-binary=:all: -d "$ctx/wheels" \
	-r "$src/docker/requirements.txt"
docker build --progress=plain -t rknpu-tk "$ctx" > "$src/.cache/toolkit-build.log" 2>&1 ||
	{ tail -30 "$src/.cache/toolkit-build.log"; exit 1; }
