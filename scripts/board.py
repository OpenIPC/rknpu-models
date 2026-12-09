# board.py setup <rknpu-dir> <rknn_run>
# board.py precompile <name> <out>
# board.py raw  <name> <H> <W> <image-dir> <out-dir>
# board.py dets <name> <H> <W> <image-dir> <out-file>
# board.py npz  <name> <in-dir> <out-dir>
#
# What rknn-toolkit 1.7.7 no longer does on a PC, done on an RV1126 board
# (Rockchip dropped offline precompiling and the simulator after 1.7.3):
#
#   setup       puts on the board what the rest needs, under $RKNPU_DIR
#               (default /tmp/rknpu): airockchip/rknpu 1.7.7's two runtimes,
#               full/ and mini/ (rknpu.sh fetches them, pinned), its
#               galcore_puma.ko, loaded unless a galcore already is, and
#               rknn_run (board/rknn_run.c). Nothing else on the board is
#               written; done once, the next setup sees it is there.
#   precompile  <out>/sim/<name>.rknn, quantized by convert.py, precompiled by
#               the board's driver (the full runtime's rknn_precompile) into
#               <out>/<name>.rknn, the form a camera's mini runtime loads. The
#               same input gives the same bytes, run after run.
#   raw         <out>/<name>.rknn run by the mini runtime -- what a camera
#               runs -- on each picture as the camera would hand it over
#               (frame.nv12): <out-dir>/<id>.npz with the planes and the
#               dequantized maps, as eval.py reads them
#   dets        the same, decoded: "<image id> x1 y1 x2 y2 score class" in
#               input pixels -- every class at or above 0.001 in each cell,
#               per-class NMS at IoU 0.7, at most 300 a picture -- and
#               "# frames <n>", for operating_points.py
#   npz         <out>/<name>.rknn on each <in-dir>/<id>.npz, whose arrays
#               in0, in1, ... are its inputs in its own layout and type:
#               <out-dir>/<id>.npz with out0, out1, ... dequantized, channels
#               first (the plate networks' gate, lpr_eval.py)
#
# The board is an RV1126 running OpenIPC (1 GB: the full runtime ran out of
# memory precompiling on a 512 MB RV1109), reached by $RKNPU_SSH, a command
# that runs its arguments there (e.g. "ssh root@camera"). Pictures go over in
# chunks small enough for a camera's tmpfs.
import glob
import io
import os
import re
import shlex
import subprocess
import sys
import tarfile

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from frame import nv12  # noqa: E402

SSH = shlex.split(os.environ["RKNPU_SSH"])
DIR = os.environ.get("RKNPU_DIR", "/tmp/rknpu")
CHUNK = 100
CONF, NMS_IOU, MAX_DET, BINS = 0.001, 0.7, 300, 16


def on_board(script, stdin=None):
    # Never the caller's stdin: in points.sh's loop it is models.txt.
    r = subprocess.run(SSH + [script], input=stdin if stdin is not None else b"",
                       capture_output=True)
    if r.returncode:
        sys.exit(f"board: {script[:200]!r} failed: {r.stderr.decode(errors='replace')[-2000:]}")
    return r.stdout


def tar_of(files):
    b = io.BytesIO()
    with tarfile.open(fileobj=b, mode="w") as t:
        for name, data in files.items():
            info = tarfile.TarInfo(name)
            info.size = len(data)
            t.addfile(info, io.BytesIO(data))
    return b.getvalue()


def setup(rknpu, runner):
    commit = [l.split()[1] for l in open(os.path.join(os.path.dirname(__file__), "..",
                                                         "rknpu.txt")) if l.startswith("commit ")][0]
    stamp = f"{DIR}/.rknpu-{commit}"
    if on_board(f"test -e {stamp} && echo yes || true").strip() != b"yes":
        b = io.BytesIO()
        with tarfile.open(fileobj=b, mode="w") as t:
            t.add(f"{rknpu}/drivers/linux-armhf-puma/usr/lib", "full")
            t.add(f"{rknpu}/drivers/linux-armhf-puma-mini/usr/lib", "mini")
            t.add(f"{rknpu}/drivers/npu_ko/galcore_puma.ko", "galcore_puma.ko")
            t.add(runner, "rknn_run")
        # The two programs: fetched as plain files, they arrive without +x.
        on_board(f"rm -rf {DIR} && mkdir -p {DIR} && tar x -C {DIR} && "
                 f"chmod 755 {DIR}/rknn_run {DIR}/full/npu/rknn/rknn_precompile && touch {stamp}",
                 b.getvalue())
    on_board(f"[ -e /dev/galcore ] || insmod {DIR}/galcore_puma.ko")
    print("board ready:", on_board(f"ls {DIR}").decode().split())


def precompile(name, out):
    q = open(f"{out}/sim/{name}.rknn", "rb").read()
    on_board(f"mkdir -p {DIR}/work && cat > {DIR}/work/{name}.q.rknn", q)
    log = on_board(f"cd {DIR}/work && LD_LIBRARY_PATH={DIR}/full {DIR}/full/npu/rknn/rknn_precompile "
                   f"{name}.q.rknn {name}.rknn 2>&1").decode(errors="replace")
    if "success" not in log:
        sys.exit(f"{name}: the board did not precompile it:\n{log[-2000:]}")
    data = on_board(f"cat {DIR}/work/{name}.rknn && rm -f {DIR}/work/{name}.*")
    open(f"{out}/{name}.rknn", "wb").write(data)
    print(name, "precompiled,", len(data), "bytes")


# "output 0 'p0b': 1x64x48x80 NCHW type 3 scale 0.13 zp 86 -> o.x.0.bin"
OUT = re.compile(r"^output (\d+) '[^']*': 1x(\d+)x(\d+)x(\d+) (NCHW|NHWC) type (\d+) "
                 r"scale (\S+) zp (\d+)", re.M)
# rknn's tensor types: uint8, and int16 for a dynamic fixed point model.
DTYPE = {"3": np.uint8, "4": np.dtype("<i2"), "2": np.int8}


def run(model, pictures):
    """The model on each (id, y, uv) of `pictures` on the board: {id: [maps]},
    each map dequantized, channels first."""
    return run_inputs(model, [(i, [y.tobytes(), uv.tobytes()]) for i, y, uv in pictures])


def run_inputs(model, items):
    """The model on each (id, [input bytes...]) of `items` on the board."""
    on_board(f"rm -rf {DIR}/eval && mkdir -p {DIR}/eval && cat > {DIR}/eval/m.rknn", model)
    maps = {}
    for c in range(0, len(items), CHUNK):
        part = items[c:c + CHUNK]
        files = {}
        lst = []
        for i, ins in part:
            names = []
            for k, data in enumerate(ins):
                files[f"{i}.{k}"] = data
                names.append(f"{i}.{k}")
            lst.append(f"o.{i} " + " ".join(names))
        files["list"] = ("\n".join(lst) + "\n").encode()
        log = on_board(f"cd {DIR}/eval && rm -f o.* *.[0-9] && tar x && "
                       f"LD_LIBRARY_PATH={DIR}/mini {DIR}/rknn_run m.rknn list 2>&1",
                       tar_of(files)).decode()
        q = OUT.findall(log)
        if len(q) == 0 or f"runs {len(part)}," not in log:
            sys.exit(f"the board did not run them all:\n{log[-2000:]}")
        blob = on_board(f"cd {DIR}/eval && tar c o.*.bin")
        got = {}
        with tarfile.open(fileobj=io.BytesIO(blob)) as t:
            for m in t.getmembers():
                got[m.name] = t.extractfile(m).read()
        for i, _ in part:
            out = []
            for k, ch, hh, ww, fmt, ty, scale, zp in q:
                v = np.frombuffer(got[f"o.{i}.{k}.bin"], DTYPE[ty]).astype(np.float32)
                v = v.reshape(int(ch), int(hh), int(ww)) if fmt == "NCHW" else \
                    v.reshape(int(hh), int(ww), int(ch)).transpose(2, 0, 1)
                out.append((v - int(zp)) * float(scale))
            maps[i] = out
    on_board(f"rm -rf {DIR}/eval")
    return maps


def iou(a, b):
    w = np.clip(np.minimum(a[2], b[:, 2]) - np.maximum(a[0], b[:, 0]), 0, None)
    h = np.clip(np.minimum(a[3], b[:, 3]) - np.maximum(a[1], b[:, 1]), 0, None)
    i = w * h
    return i / ((a[2] - a[0]) * (a[3] - a[1]) + (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1]) - i)


def decode(outs, h):
    boxes, scores, classes = [], [], []
    logit_min = np.log(CONF / (1 - CONF))
    for box, cls in zip(outs[0::2], outs[1::2]):
        nc, gh, gw = cls.shape
        stride = h / gh
        c_idx, cell = np.nonzero(cls.reshape(nc, -1) >= logit_min)
        if not len(cell):
            continue
        d = box.reshape(4, BINS, -1)[:, :, cell]
        d = np.exp(d - d.max(1, keepdims=True))
        dist = (d / d.sum(1, keepdims=True) * np.arange(BINS)[None, :, None]).sum(1) * stride
        cx, cy = (cell % gw + 0.5) * stride, (cell // gw + 0.5) * stride
        boxes.append(np.stack([cx - dist[0], cy - dist[1], cx + dist[2], cy + dist[3]], 1))
        scores.append(1 / (1 + np.exp(-cls.reshape(nc, -1)[c_idx, cell])))
        classes.append(c_idx)
    if not boxes:
        return []
    b, s, c = np.concatenate(boxes), np.concatenate(scores), np.concatenate(classes)
    order = np.argsort(-s, kind="stable")
    b, s, c = b[order], s[order], c[order]
    keep = []
    for i in range(len(s)):
        if len(keep) == MAX_DET:
            break
        k = np.array(keep, int)
        same = k[c[k] == c[i]] if len(k) else k
        if len(same) and (iou(b[i], b[same]) > NMS_IOU).any():
            continue
        keep.append(i)
    return [(*b[i], s[i], c[i]) for i in keep]


def pictures(files, w, h):
    out = []
    for p in files:
        y, uv = nv12(p, w, h)
        out.append((os.path.basename(p)[:-4], y, uv))
    return out


mode = sys.argv[1]
if mode == "setup":
    setup(sys.argv[2], sys.argv[3])
    sys.exit(0)
if mode == "precompile":
    precompile(sys.argv[2], sys.argv[3])
    sys.exit(0)
if mode == "npz":
    name, src, dst = sys.argv[2], sys.argv[3], sys.argv[4]
    out = os.environ.get("RKNPU_OUT", "out")
    os.makedirs(dst, exist_ok=True)
    items = []
    for p in sorted(glob.glob(f"{src}/*.npz")):
        z = np.load(p)
        items.append((os.path.basename(p)[:-4], [z[f"in{k}"].tobytes() for k in range(len(z.files))]))
    maps = run_inputs(open(f"{out}/{name}.rknn", "rb").read(), items)
    for i, _ in items:
        np.savez(f"{dst}/{i}.npz", **{f"out{k}": m for k, m in enumerate(maps[i])})
    print(name, len(items), "inputs run on the board")
    sys.exit(0)
name, h, w, src, dst = sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), sys.argv[5], sys.argv[6]
# The build's out directory, where <name>.rknn is.
out = os.environ.get("RKNPU_OUT", "out")
model = open(f"{out}/{name}.rknn", "rb").read()
files = sorted(glob.glob(src + "/*.jpg"))
if mode == "raw":
    os.makedirs(dst, exist_ok=True)
    pics = pictures(files, w, h)
    maps = run(model, pics)
    for i, y, uv in pics:
        np.savez(f"{dst}/{i}.npz", y=y, uv=uv, *maps[i])
    print(name, len(pics), "pictures run on the board")
elif mode == "dets":
    # A thousand pictures' planes at a time on this side (0.4 MB each).
    step = 10 * CHUNK
    with open(dst, "w") as f:
        for c in range(0, len(files), step):
            pics = pictures(files[c:c + step], w, h)
            maps = run(model, pics)
            for i, _, _ in pics:
                for d in decode(maps[i], h):
                    f.write("%d %.2f %.2f %.2f %.2f %.4f %d\n" % ((int(i),) + tuple(d)))
            print(name, c + len(pics), "of", len(files), flush=True)
        f.write(f"# frames {len(files)}\n")
else:
    sys.exit(f"board.py: no mode {mode}")
