#!/bin/bash
# in-tk.sh <out> <command...>: a command in the rknpu-tk container, with this
# repository at /src and <out> at /out.
src=$(cd "$(dirname "$0")/.." && pwd)
out=$1; shift
exec docker run --rm -u "$(id -u):$(id -g)" -e HOME=/tmp -v "$src:/src:ro" -v "$out:/out" \
	-w /tmp rknpu-tk "$@"
