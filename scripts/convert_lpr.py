# convert_lpr.py <name> <platform> <out> [dtype [algorithm [cle]]]: runs in the
# rknpu-tk container. The optional arguments override the spotter's
# quantization, for trying another (scored on the board as the gate does).
# <out>/onnx/<name>.onnx (lpr_front.py's) -> <out>/sim/<name>.rknn, quantized
# and not precompiled (board.py precompiles), calibrated on the synthetic
# plates of <out>/lpr/cal (lpr_cal.py) as the camera feeds each network:
#
#   lpr_spotter  y, uv: the 416x256 window's NV12 planes, as the camera halves
#                its look (uint8, quantized as the identity: passed through)
#   lpr_stn      image: the 130x70 BT.601 Y,U,V crop the camera cuts, uint8;
#                the toolkit makes it (x - 128) / 128, which the network takes
#   lpr_rec      image: the 128x64 rectified plate, the same way
#
# All three are uint8, and each input gets one sample more whose values run
# 0..255, first in the list, so its quantization spans them exactly and the
# camera's bytes go in unchanged: the identity for the spotter's planes,
# (x - 128) / 128 with scale 1/128 for the STN's and the recognizer's crops.
import glob
import os
import sys

import numpy as np

sys.path.insert(0, "/src/scripts")
import lpr  # noqa: E402
from rknn.api import RKNN  # noqa: E402

name, platform, out = sys.argv[1], sys.argv[2], sys.argv[3]
opt = sys.argv[4:]
cal = f"{out}/lpr/cal"
work = f"{out}/work/{name}"
os.makedirs(work, exist_ok=True)
os.makedirs(f"{out}/sim", exist_ok=True)


def ramp(shape):
    return (np.arange(int(np.prod(shape))) % 256).astype(np.uint8).reshape(shape)


lines = []
if name == "lpr_spotter":
    for p in sorted(glob.glob(f"{cal}/spot/*.npy")):
        y, uv = lpr.rgb_to_nv12(np.load(p))
        stem = f"{work}/{os.path.basename(p)[:-4]}"
        np.save(f"{stem}.y.npy", y[:, :, None])
        # lpr.py's UV is [H/2, W/2, 2]: the plane's bytes, rows of W.
        np.save(f"{stem}.uv.npy", uv.reshape(uv.shape[0], -1)[:, :, None])
        lines.append(f"{stem}.y.npy {stem}.uv.npy")
    np.save(f"{work}/ramp.y.npy", ramp((256, 416, 1)))
    np.save(f"{work}/ramp.uv.npy", ramp((128, 416, 1)))
    lines.insert(0, f"{work}/ramp.y.npy {work}/ramp.uv.npy")
    inputs, sizes = ["y", "uv"], [[1, 256, 416], [1, 128, 416]]
    mean, std, reorder = [[0], [0]], [[1], [1]], None
    outputs = ["obb_s8", "obb_s16"]
    # uint8, calibrated by KL divergence. On the gate's set lpr-spotter-v13b
    # finds 210 of the 218 plates FP32 finds that way, against 208 plainly or
    # with a moving average (with or without cross-layer equalization), 209
    # with KL and CLE, and 201 with CLE alone, which v3's spotter was built
    # with (190 of 195 there). int16 finds all 218 but takes 3.3 times as
    # long (25.4 ms against 7.7 on the lab RV1126 at 300 MHz): its stride-2
    # convolutions go through the NPU's tensor processor to be reshuffled.
    # MMSE fails on a network of two inputs (it feeds the UV plane in the
    # wrong shape).
    dtype, algorithm, cle = "asymmetric_quantized-u8", "kl_divergence", False
    if opt:
        dtype = opt[0]
        algorithm = opt[1] if len(opt) > 1 else "normal"
        cle = len(opt) > 2 and opt[2] == "1"
else:
    sub, (h, w) = ("stn", (70, 130)) if name == "lpr_stn" else ("rec", (64, 128))
    for p in sorted(glob.glob(f"{cal}/{sub}/*.npy")):
        lines.append(p)
    np.save(f"{work}/ramp.npy", ramp((h, w, 3)))
    # First: appended after the 300 plates, the toolkit left it out, and the
    # recognizer's input came out at 0.00754, zero point 130.
    lines.insert(0, f"{work}/ramp.npy")
    inputs, sizes = ["image"], [[3, h, w]]
    mean, std, reorder = [[128, 128, 128]], [[128, 128, 128]], "0 1 2"
    outputs = ["stn_map"] if name == "lpr_stn" else ["feat", "proj"]
    dtype = "asymmetric_quantized-u8"

with open(f"{work}/dataset.txt", "w") as d:
    d.write("\n".join(lines) + "\n")

r = RKNN(verbose=False)
cfg = dict(mean_values=mean, std_values=std, target_platform=[platform],
           quantized_dtype=dtype, optimization_level=3)
if reorder:
    cfg["reorder_channel"] = reorder
if name == "lpr_spotter":
    cfg.update(quantized_algorithm=algorithm, use_cle=cle)
if name == "lpr_rec":
    # One plate a batch. The toolkit's Slice keeps only the first of a
    # batch: the recognizer's two half-plate streams (Slice) saw one plate of
    # each hundred, and the world model's whole-plate stream (no Slice) all
    # hundred, which its Concat cannot join. A batch of one gives every
    # stream every plate.
    cfg["batch_size"] = 1
r.config(**cfg)
assert r.load_onnx(model=f"{out}/onnx/{name}.onnx", inputs=inputs, input_size_list=sizes,
                   outputs=outputs) == 0
assert r.build(do_quantization=True, dataset=f"{work}/dataset.txt") == 0
assert r.export_rknn(f"{out}/sim/{name}.rknn") == 0
r.release()
print(name, platform, "->", f"{out}/sim/{name}.rknn")
