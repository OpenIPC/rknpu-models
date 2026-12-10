# lpr_front.py <lpr-onnx-dir> <out>
#
# The three licence-plate networks of a plate model set (sources.txt), under
# lpr_set.py's working names (lpr_spotter.onnx, ...), made into what
# the RV1126's NPU runs and the camera feeds:
#
#   lpr_spotter  takes the look halved to 416x256 as NV12 planes, as the
#                detector does (nv12.py): y [1,1,256,416], uv [1,1,128,416].
#                Its first layer, sgs_csc, turned RGB 0..255 into the BT.601
#                YUV it was trained on, (x - 128) / 128 per channel. The
#                RV1126's ISPP writes BT.601 already, so sgs_csc goes, and in
#                its place the NV12 front puts Y, U and V side by side and a
#                1x1 convolution makes them (x - 128) / 128.
#   lpr_stn      ends before its head: the NPU gives the last feature map,
#                and the camera averages each channel and runs the head --
#                two small fully connected layers -- in float, from
#                lpr_stn_head.bin. Quantized, that head misplaced the plate's
#                grid by up to a few pixels on the other NPUs that split it.
#   lpr_rec      its average pools (each stream's four rows to one, and the
#                world model's 2x1 halving of the whole plate for its third
#                stream) are depthwise convolutions of weight 1/kh*kw, the
#                same sums: the NPU ran the pools on its shader, 15 of the
#                first recognizer's 50 ms (profiled, the full runtime), the
#                convolutions on its NN cores.
# All three at opset 11 (save()).
#
# Writes <out>/onnx/lpr_{spotter,stn,rec}.onnx and <out>/lpr_stn_head.bin
# ("LPRS", u32 1, in, hidden, out, float32 W1[hidden][in], b1, W2[out][hidden],
# b2, little-endian, as majestic reads it).
import os
import struct
import sys

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

src, out = sys.argv[1], sys.argv[2]
os.makedirs(f"{out}/onnx", exist_ok=True)


def save(m, path):
    """At opset 11, as the detectors are: lpr-onnx is opset 13, and
    rknn-toolkit 1.7.7's ONNX loader stops on it (its optimize.onnx is never
    written). onnx's converter has no Resize adapter from 13; every op these
    networks use means the same at 11, but for Resize's roi, which 13 may
    leave out and 11 wants as a tensor, so it gets an empty one."""
    ops = {n.op_type for n in m.graph.node}
    assert ops <= {"Conv", "Relu", "Add", "Concat", "Slice", "AveragePool", "Constant",
                   "Identity", "Resize", "Gemm", "GlobalAveragePool", "Flatten"}, ops
    for n in m.graph.node:
        if n.op_type == "Resize" and (len(n.input) < 2 or not n.input[1]):
            roi = f"{n.name or n.output[0]}_roi"
            m.graph.initializer.append(numpy_helper.from_array(np.array([], np.float32), roi))
            n.input[1] = roi
    for o in m.opset_import:
        if o.domain in ("", "ai.onnx"):
            o.version = 11
    m.ir_version = min(m.ir_version, 6)
    onnx.checker.check_model(m)
    onnx.save(m, path)


def spotter():
    m = onnx.load(f"{src}/lpr_spotter.onnx")
    g = m.graph
    csc = g.node[0]
    assert csc.op_type == "Conv" and csc.input[1] == "sgs_csc_w", csc.input
    dims = [d.dim_value for d in g.input[0].type.tensor_type.shape.dim]
    h, w = dims[2], dims[3]
    split_w = np.zeros((2, 1, 1, 2), np.float32)
    split_w[0, 0, 0, 0] = 1  # U, the first of each pair
    split_w[1, 0, 0, 1] = 1  # V
    init = [
        numpy_helper.from_array(split_w, "nv12_split_w"),
        numpy_helper.from_array(np.zeros(2, np.float32), "nv12_split_b"),
        numpy_helper.from_array(np.array([1, 1, 2, 2], np.float32), "nv12_up_scales"),
        numpy_helper.from_array(np.array([], np.float32), "nv12_up_roi"),
        numpy_helper.from_array((np.eye(3, dtype=np.float32) / 128).reshape(3, 3, 1, 1), "yuv_norm_w"),
        numpy_helper.from_array(np.full(3, -1.0, np.float32), "yuv_norm_b"),
    ]
    front = [
        helper.make_node("Conv", ["uv", "nv12_split_w", "nv12_split_b"], ["nv12_uv2"],
                         kernel_shape=[1, 2], strides=[1, 2], name="nv12_split"),
        # asymmetric/floor: the form the NPU runs on its NN core (nv12.py).
        helper.make_node("Resize", ["nv12_uv2", "nv12_up_roi", "nv12_up_scales"], ["nv12_uvf"],
                         mode="nearest", coordinate_transformation_mode="asymmetric",
                         nearest_mode="floor", name="nv12_up"),
        helper.make_node("Concat", ["y", "nv12_uvf"], ["nv12_yuv"], axis=1, name="nv12_cat"),
        helper.make_node("Conv", ["nv12_yuv", "yuv_norm_w", "yuv_norm_b"], [csc.output[0]],
                         kernel_shape=[1, 1], name="yuv_norm"),
    ]
    rest = list(g.node)[1:]
    keep = [i for i in g.initializer if i.name not in csc.input[1:]]
    del g.node[:], g.initializer[:], g.input[:]
    g.node.extend(front + rest)
    g.initializer.extend(keep + init)
    g.input.extend([helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 1, h, w]),
                    helper.make_tensor_value_info("uv", TensorProto.FLOAT, [1, 1, h // 2, w])])
    save(m, f"{out}/onnx/lpr_spotter.onnx")


def stn():
    m = onnx.load(f"{src}/lpr_stn.onnx")
    g = m.graph
    nodes = list(g.node)
    ops = [n.op_type for n in nodes[-5:]]
    assert ops == ["GlobalAveragePool", "Flatten", "Gemm", "Relu", "Gemm"], ops
    gap, fc1, fc2 = nodes[-5], nodes[-3], nodes[-1]
    init = {i.name: numpy_helper.to_array(i) for i in g.initializer}

    def weights(n):
        a = {x.name: helper.get_attribute_value(x) for x in n.attribute}
        wt = init[n.input[1]].astype(np.float32)
        if not a.get("transB", 0):
            wt = wt.T
        return wt, init[n.input[2]].astype(np.float32)  # [out][in], [out]

    w1, b1 = weights(fc1)
    w2, b2 = weights(fc2)
    assert w2.shape[0] == 40 and w1.shape[0] <= 64 and w1.shape[1] <= 64, (w1.shape, w2.shape)
    with open(f"{out}/lpr_stn_head.bin", "wb") as f:
        f.write(b"LPRS" + struct.pack("<4I", 1, w1.shape[1], w1.shape[0], w2.shape[0]))
        for a in (w1, b1, w2, b2):
            f.write(np.ascontiguousarray(a, "<f4").tobytes())
    # The map the head averages: GlobalAveragePool's input, the network's
    # only output now.
    feat = gap.input[0]
    del g.node[len(nodes) - 5:]
    used = {i for n in g.node for i in n.input}
    keep = [i for i in g.initializer if i.name in used]
    del g.initializer[:], g.output[:]
    g.initializer.extend(keep)
    g.output.extend([helper.make_tensor_value_info("stn_map", TensorProto.FLOAT, None)])
    for n in g.node:
        n.output[:] = ["stn_map" if o == feat else o for o in n.output]
    save(onnx.shape_inference.infer_shapes(m), f"{out}/onnx/lpr_stn.onnx")
    print("lpr_stn: head", w1.shape[1], "->", w1.shape[0], "->", w2.shape[0])


spotter()
stn()
def rec():
    m = onnx.load(f"{src}/lpr_rec.onnx")
    shapes = {v.name: [d.dim_value for d in v.type.tensor_type.shape.dim]
              for v in onnx.shape_inference.infer_shapes(m).graph.value_info}
    nodes = []
    for n in m.graph.node:
        a = {x.name: helper.get_attribute_value(x) for x in n.attribute}
        if n.op_type != "AveragePool":
            nodes.append(n)
            continue
        k = list(a["kernel_shape"])
        assert list(a.get("strides", [])) == k and not any(a.get("pads", [0])), n.name
        assert not a.get("ceil_mode", 0), n.name
        # the network's input has no value_info: its shape is the graph's
        c = shapes[n.input[0]][1] if n.input[0] in shapes else \
            [d.dim_value for d in m.graph.input[0].type.tensor_type.shape.dim][1]
        w = f"{n.name}_w"
        m.graph.initializer.append(numpy_helper.from_array(
            np.full((c, 1, *k), 1.0 / np.prod(k), np.float32), w))
        nodes.append(helper.make_node("Conv", [n.input[0], w], list(n.output), name=n.name + "_dw",
                                      group=c, kernel_shape=k, strides=k))
    assert sum(n.op_type == "AveragePool" for n in nodes) == 0
    del m.graph.node[:]
    m.graph.node.extend(nodes)
    save(m, f"{out}/onnx/lpr_rec.onnx")


rec()
print("lpr_spotter, lpr_stn, lpr_rec ->", f"{out}/onnx")
