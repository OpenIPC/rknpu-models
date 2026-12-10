# lpr_set.py in <dir> <out>  : the plate model set unpacked into <dir> under its
#                              names (lpr-world-v2.json, lpr-world-v2-rec.onnx,
#                              lpr-spotter-v13b.onnx, ...) -> the working names
#                              lpr.sh and its scripts use (<dir>/lpr_rec.onnx,
#                              ..., <out>/lpr_dec.bin, <out>/lpr_region.bin,
#                              <out>/lpr_manifest.json)
# lpr_set.py out <out> <ext> : the built set back under its names, the networks
#                              ending in <ext>, the manifest as <name>.json --
#                              what a release publishes and a camera installs
#
# A plate model is a set of files named after it, its manifest the entry
# point that names the rest ("files"); majestic loads them by those names
# (its docs/npu-detection.md, "Which model: a named set"). The STN's head
# (lpr_front.py's lpr_stn_head.bin) is named after its STN, as majestic looks
# for it: <stn>_head.bin beside <stn>.rknn.
import glob
import json
import os
import re
import sys

NETS = ("spotter", "stn", "rec")


def manifest(path):
    m = json.load(open(path, encoding="utf-8"))
    if not {"name", "files"} <= m.keys() or not {*NETS, "decoder"} <= m["files"].keys():
        raise SystemExit(f"{path}: not a plate model's manifest (name, files)")
    # every name is a file in the set's directory, as majestic reads them
    # (lpr_model_name_ok): no path, nothing that leaves the directory
    for v in [m["name"], *m["files"].values()]:
        if not isinstance(v, str) or not re.fullmatch(r"[A-Za-z0-9_-][A-Za-z0-9._-]*", v) or ".." in v:
            raise SystemExit(f"{path}: {v!r} is not a name a file in the set's directory has")
    return m


def moves(m, ext, src, out):
    """(named, working) in <src> on the way in, (built, named) in <out> on the
    way out, for each file of the set."""
    f = m["files"]
    pairs = [(os.path.join(src, f[n] + ".onnx"), os.path.join(src, f"lpr_{n}.onnx"),
              os.path.join(out, f"lpr_{n}{ext}"), os.path.join(out, f[n] + ext)) for n in NETS]
    for key, work in (("decoder", "lpr_dec.bin"), ("region", "lpr_region.bin")):
        if key in f:
            pairs.append((os.path.join(src, f[key]), os.path.join(out, work),
                          os.path.join(out, work), os.path.join(out, f[key])))
    # the STN's head, which the camera runs on the CPU: built here, not a
    # source
    pairs.append((None, None, os.path.join(out, "lpr_stn_head.bin"),
                  os.path.join(out, f["stn"] + "_head.bin")))
    return pairs


def main():
    mode = sys.argv[1] if len(sys.argv) > 1 else ""
    if mode == "in" and len(sys.argv) == 4:
        src, out = sys.argv[2], sys.argv[3]
        # the set's manifest is the .json that names files (a spotter may
        # come with a .json of its own)
        found = glob.glob(os.path.join(src, "lpr-*.json"))
        m = [p for p in found if "files" in json.load(open(p, encoding="utf-8"))]
        if len(m) != 1:
            raise SystemExit(f"{src}: {len(m)} plate model manifests, not one")
        man = manifest(m[0])
        for named, working, _, _ in moves(man, "", src, out):
            if named:
                os.replace(named, working)
        os.replace(m[0], os.path.join(out, "lpr_manifest.json"))
        print(f"{man['name']}: {', '.join(sorted(man['files'].values()))}")
    elif mode == "out" and len(sys.argv) == 4:
        out, ext = sys.argv[2], sys.argv[3]
        man = manifest(os.path.join(out, "lpr_manifest.json"))
        for _, _, built, named in moves(man, ext, out, out):
            os.replace(built, named)
        os.replace(os.path.join(out, "lpr_manifest.json"), os.path.join(out, man["name"] + ".json"))
        print(f"{man['name']}.json and its files in {out}")
    else:
        raise SystemExit("lpr_set.py in <dir> <out> | out <out> <ext>")


if __name__ == "__main__":
    main()
