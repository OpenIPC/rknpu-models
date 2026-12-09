# convert.py <name> <H> <W> <platform> <out>: runs in the rknpu-tk container
# (scripts/in-tk.sh). <out>/onnx/<name>.onnx (nv12.py's, inputs y and uv) ->
# <out>/sim/<name>.rknn, quantized for <platform>'s NPU and not precompiled:
# what the toolkit's simulator runs for the gate and the operating points, and
# what precompile.sh hands a board's driver to make the <name>.rknn a camera's
# "mini" runtime loads. Toolkit 1.7.4 and later precompile only that way.
#
# Inputs are the camera's uint8 planes as they are (mean 0, std 1), so their
# quantization is the identity and majestic passes them through. Outputs are
# asymmetric uint8 with a scale and zero point each, which yolo.c reads as
# they are. Calibrated on the "cal" pictures of images.txt, as NV12.
import os
import sys

import numpy as np

sys.path.insert(0, "/src/scripts")
from frame import nv12  # noqa: E402
from rknn.api import RKNN  # noqa: E402

name, h, w, platform, out = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), sys.argv[4], sys.argv[5]
work = f"{out}/work/{name}"
os.makedirs(work, exist_ok=True)
os.makedirs(f"{out}/sim", exist_ok=True)

lines = []
for f in sorted(os.listdir(f"{out}/images/cal")):
    y, uv = nv12(f"{out}/images/cal/{f}", w, h)
    stem = f"{work}/{os.path.splitext(f)[0]}"
    np.save(f"{stem}.y.npy", y[:, :, None])
    np.save(f"{stem}.uv.npy", uv[:, :, None])
    lines.append(f"{stem}.y.npy {stem}.uv.npy")
# One frame more whose planes run 0..255: the quantizer takes each input's
# scale from the range calibration shows it, and no picture's chroma reaches
# both ends (UV came out at 250/255). With it both inputs quantize as the
# identity, so the camera's bytes go to the NPU as they are.
ramp_y = (np.arange(h * w) % 256).astype(np.uint8).reshape(h, w)
ramp_uv = (np.arange(h // 2 * w) % 256).astype(np.uint8).reshape(h // 2, w)
np.save(f"{work}/ramp.y.npy", ramp_y[:, :, None])
np.save(f"{work}/ramp.uv.npy", ramp_uv[:, :, None])
lines.append(f"{work}/ramp.y.npy {work}/ramp.uv.npy")
with open(f"{work}/dataset.txt", "w") as d:
    d.write("\n".join(lines) + "\n")

outputs = [f"p{i}{k}" for i in range(3) for k in "bc"]


def build(dst):
    r = RKNN(verbose=False)
    r.config(mean_values=[[0], [0]], std_values=[[1], [1]],
             target_platform=[platform], quantized_dtype="asymmetric_quantized-u8",
             optimization_level=3)
    assert r.load_onnx(model=f"{out}/onnx/{name}.onnx", inputs=["y", "uv"],
                       input_size_list=[[1, h, w], [1, h // 2, w]], outputs=outputs) == 0
    assert r.build(do_quantization=True, dataset=f"{work}/dataset.txt") == 0
    assert r.export_rknn(dst) == 0
    r.release()


build(f"{out}/sim/{name}.rknn")
print(name, platform, "->", f"{out}/sim/{name}.rknn")
