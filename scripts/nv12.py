# nv12.py <in.onnx> <out.onnx>
#
# Puts the camera's NV12 in front of a network that takes RGB 0..1 (export.py's
# "images"), so majestic hands the NPU the ISPP's frame as it is and nothing
# converts it on the CPU. rknn-toolkit 1.x has no YUV input format of its own,
# so the conversion is ordinary layers, all of which the NPU runs:
#
#   y  [1, 1, H, W]     the luma plane, uint8 as it is
#   uv [1, 1, H/2, W]   the chroma plane, its U,V pairs as they lie in memory
#
#   uv -> Conv 1x2 stride (1,2), weights {1,0} and {0,1}: U and V apart
#      -> Resize nearest x2: each chroma sample over its 2x2 luma block
#         (asymmetric, floor: see below)
#   [y, u, v] -> Conv 1x1: the colour matrix, /255, with -128 folded in the bias
#      -> Clip 0..1: the network's own input range, so the quantizer spends its
#         256 steps there and not on colours no picture has.
#
# Both inputs are one channel deep, so their NCHW and NHWC layouts are the same
# bytes: the runtime takes each plane in pass-through, rows of W.
#
# The matrix is BT.601 full range, what the RV1126's ISP writes: rkaiq leaves
# its colour-space conversion at the full-range BT.601 the kernel sets up
# (rkisp's csm, the JPEG convention).
import sys

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

src, dst = sys.argv[1], sys.argv[2]
m = onnx.load(src)
g = m.graph
assert len(g.input) == 1, "want one RGB input"
inp = g.input[0]
dims = [d.dim_value for d in inp.type.tensor_type.shape.dim]
assert dims[:2] == [1, 3], f"want [1,3,H,W], got {dims}"
h, w = dims[2], dims[3]
assert h % 2 == 0 and w % 2 == 0

# R, G, B from Y, Cb-128, Cr-128 (BT.601, full range).
kr, kb = 0.299, 0.114
kg = 1 - kr - kb
mat = np.array([
    [1.0, 0.0, 2 * (1 - kr)],
    [1.0, -2 * (1 - kb) * kb / kg, -2 * (1 - kr) * kr / kg],
    [1.0, 2 * (1 - kb), 0.0],
], dtype=np.float32)

split_w = np.zeros((2, 1, 1, 2), np.float32)
split_w[0, 0, 0, 0] = 1  # U, the first of each pair
split_w[1, 0, 0, 1] = 1  # V
csc_w = (mat / 255).reshape(3, 3, 1, 1).astype(np.float32)
csc_b = (-128 * mat[:, 1:].sum(axis=1) / 255).astype(np.float32)

name = inp.name
init = [
    numpy_helper.from_array(split_w, "nv12_split_w"),
    numpy_helper.from_array(np.zeros(2, np.float32), "nv12_split_b"),
    numpy_helper.from_array(np.array([1, 1, 2, 2], np.float32), "nv12_up_scales"),
    numpy_helper.from_array(np.array([], np.float32), "nv12_up_roi"),
    numpy_helper.from_array(csc_w, "nv12_csc_w"),
    numpy_helper.from_array(csc_b, "nv12_csc_b"),
    numpy_helper.from_array(np.array(0, np.float32), "nv12_lo"),
    numpy_helper.from_array(np.array(1, np.float32), "nv12_hi"),
]
nodes = [
    helper.make_node("Conv", ["uv", "nv12_split_w", "nv12_split_b"], ["nv12_uv2"],
                     kernel_shape=[1, 2], strides=[1, 2], name="nv12_split"),
    # asymmetric/floor, as torch exports YOLOv8's own upsampling: the NPU runs
    # that form on its NN core, and ONNX's default (half_pixel) falls back to
    # a shader the "mini" runtime does not compile. For an exact x2 both pick
    # the same sample.
    helper.make_node("Resize", ["nv12_uv2", "nv12_up_roi", "nv12_up_scales"], ["nv12_uvf"],
                     mode="nearest", coordinate_transformation_mode="asymmetric",
                     nearest_mode="floor", name="nv12_up"),
    helper.make_node("Concat", ["y", "nv12_uvf"], ["nv12_yuv"], axis=1, name="nv12_cat"),
    helper.make_node("Conv", ["nv12_yuv", "nv12_csc_w", "nv12_csc_b"], ["nv12_rgb"],
                     kernel_shape=[1, 1], name="nv12_csc"),
    helper.make_node("Clip", ["nv12_rgb", "nv12_lo", "nv12_hi"], [name], name="nv12_clip"),
]
del g.input[:]
g.input.extend([
    helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 1, h, w]),
    helper.make_tensor_value_info("uv", TensorProto.FLOAT, [1, 1, h // 2, w]),
])
g.initializer.extend(init)
old = list(g.node)
del g.node[:]
g.node.extend(nodes + old)
onnx.checker.check_model(m)
onnx.save(m, dst)
print(dst, "y", [1, 1, h, w], "uv", [1, 1, h // 2, w])
