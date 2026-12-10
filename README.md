# rknpu-models

Object detectors compiled for the NPU of Rockchip's RV1126 and RV1109, for
majestic's object detection on OpenIPC firmware.

| model | input | classes | NPU time, RV1109 at 600 MHz |
|---|---|---|---|
| `yolov8n.rknn` | 640x384 NV12 | person, bicycle, car, motorcycle, bus, truck, cat, dog | 36 ms |
| `pvdn.rknn` | 640x352 NV12 | person, vehicle | 26.5 ms |

The time is the lab RV1109's, the model precompiled on the RV1126 and run by
the "mini" runtime, with the NPU at its rated 600 MHz (the RV1126's is rated
934 MHz). The NPU's clock is the integrator's to set (devfreq's `userspace`
governor, `/sys/class/devfreq/ffbc0000.npu`): left at the 396 MHz it boots
at, the same model took 44 ms. A board too hot runs it slower again, as
thermal cooling lowers the clock: the lab RV1126, at 100 C, held its NPU at
300 MHz and took 59 ms.

They are compiled from the checkpoints, and scored the way, of
[OpenIPC/xmnpu-models](https://github.com/OpenIPC/xmnpu-models), which trains
them, as [OpenIPC/sgsnpu-models](https://github.com/OpenIPC/sgsnpu-models)
compiles them for SigmaStar's NPU. `export.py`, `operating_points.py`,
`manifest.py`, `fetch.sh`, `images.txt` and `coco.txt` are that
repository's.

Each detector is exported without its decode/NMS head: six uint8 NCHW outputs,
a 64-channel DFL box map and a class map per stride (8, 16, 32), each with a
scale and a zero point. Decoding is the consumer's job. `<model>.json` beside a model names its class channels
and the presets' thresholds, as xmnpu-models' README describes, and carries
the `"model"` block sgsnpu-models' README describes.

## Licence plates

| file | input | what |
|---|---|---|
| `lpr-world-v2.json` | | the model's manifest: its name, its files, the alphabet, each country's plate formats and the countries' codes |
| `lpr-spotter-v13b.rknn` | 416x256 NV12, uint8 | finds plates as oriented boxes (stride 8 and 16) |
| `lpr-world-v2-stn.rknn` + `lpr-world-v2-stn_head.bin` | 130x70 Y,U,V, uint8 | the 20 control points that straighten a plate |
| `lpr-world-v2-rec.rknn` | 128x64 Y,U,V, uint8 | the recognizer's features and their attention projection, 384 steps |
| `lpr-world-v2-dec.bin` | | the attention decoder, float32, run on the CPU |
| `lpr-world-v2-region.bin` | | the country head: which country a plate is from, float32, on the CPU |

A plate model is a set of files named after it, and its manifest is the
set's entry point: majestic reads `lpr-world-v2.json` and loads the files its
`"files"` name (`lpr.model` picks a set by name where several are installed).
The name is the model's own, the one it has in training and evaluation:
`lpr-world-v2` is the second world recognizer, `lpr-spotter-v13b` the spotter
it was made with. The STN's head is named after its STN, `<stn>_head.bin`
beside `<stn>.rknn` (`lpr-world-v2-stn_head.bin`), as majestic looks for it;
that takes a majestic that names the head so (v3's `lpr_stn.rknn` gets
`lpr_stn_head.bin` by the same rule), and the firmware takes this release
only with it. v3 and earlier shipped one Russian model under fixed names
(`lpr_spotter.rknn`, `lpr_stn.rknn`, `lpr_rec.rknn`, `lpr_dec.bin`), which
majestic still reads where there is no manifest; on the RV1109 at
600 MHz those three networks took 5.4, 0.7 and 10.9 ms.

From v4 one model reads the plates of several countries: Russia and the
Soviet-era ones, the Netherlands, Germany, Belgium, France, Poland, Spain,
Italy and China, in one alphabet of 90 glyphs. It also says which country a
plate is from: the country head weighs the plate's look, and majestic weighs
that by whether the number fits the country's formats (the manifest's). The
recognizer reads the plate in three streams (its two halves and the whole,
128 steps each), 384 steps where v3's had 256; majestic's RV1126 backend
takes it whole. v3 and earlier read Russian and Soviet-era plates only.

For majestic's licence-plate reading (its `lpr` settings), the networks of
sgsnpu-models' `lpr-world-v2-onnx` (`sources.txt`) made into what this NPU
runs (`lpr_front.py`):

- The spotter takes the look's NV12 planes, as the detectors do. Its first
  layer turned RGB into the BT.601 YUV it was trained on; the ISPP writes
  BT.601 already, so the NV12 front puts Y, U and V side by side and a 1x1
  convolution normalizes them in its place. It is uint8, calibrated by KL
  divergence, which finds 210 of the 218 plates FP32 finds in the gate's
  set; v3's spotter was uint8 with cross-layer equalization (`use_cle`),
  which here finds 201. int16 found all 218 but took 3.3 times as long: its
  stride-2 convolutions go through the NPU's tensor processor to be
  reshuffled.
- The STN's head -- two small fully connected layers -- runs on the CPU in
  float from `<stn>_head.bin`, as on the other NPUs that split it: the NPU
  gives the last feature map, and the camera averages each channel.
- The recognizer's average pools (each half's four rows to one, and the
  whole plate's two to one) are depthwise convolutions of the same sums: the
  NPU ran the pools on its shader, the convolutions run on its NN cores,
  which took v3's (Russian) recognizer from 23.1 to 13.4 ms on the RV1109
  at 396 MHz. It is calibrated one plate a batch: the toolkit's Slice keeps
  only the first plate of a batch, so the two half-plate streams saw one
  plate of each hundred, and the whole-plate stream all of them, which its
  Concat could not join.

On the lab RV1126, its NPU held at 300 MHz by heat, the world recognizer
takes 24.8 ms where v3's took 17.7 (the spotter 7.7 and 7.1, the STN 1.2
and 1.3): about 1.4 times v3's a plate, not measured on an RV1109.

They are calibrated, and checked against FP32 on the board, on synthetic
plates (DejaVu Sans Condensed Bold) pasted into COCO128 pictures, never on
photographs of real plates; `lpr_eval.md` in a release is the check. The
synthetic plates are Russian-looking only; how the int8 pipeline reads the
other countries' plates is measured in sgsnpu-models (its README, on
held-out real plates, offline). The reference arithmetic (`lpr.py`) is
sgsnpu-models' with one change: the frames are BT.601, so a crop needs no
conversion; its decoder takes the alphabet from the manifest.

## The stack

Rockchip's own, at its latest release, airockchip/rknpu and
airockchip/rknn-toolkit **1.7.7** (2026-11): `galcore.ko` 6.4.6.5 and the
"mini" runtime (`drivers/linux-armhf-puma-mini`, 5.5 MB) on the camera,
which runs precompiled models only. Not RKNN Toolkit2 or Ultralytics' RKNN
export, which are for the RKNPU2 parts (RK3588, RV1103/RV1106, RV1126B):
the RV1126 and RV1109 are RKNPU v1.

Toolkit 1.7.7 no longer precompiles on a PC, nor simulates ("not supported
after version 1.7.3"); both are done on a board. So a build has a board in
it: `scripts/board.py` precompiles each model with the full runtime's
`rknn_precompile` on an RV1126, and runs it with the mini runtime there --
what a camera runs -- for the gate and the operating points. The same
input precompiles to the same bytes, run after run, and a model
precompiled on an RV1126 runs on an RV1109.

## The input: NV12, converted in the model

The camera hands the NPU the ISPP's frame as it is: NV12, BT.601 full range.
Toolkit 1.x has no YUV input of its own, so `scripts/nv12.py` puts the
conversion in front of the network as layers the NPU runs:

    y  [1, 1, H, W]     uv [1, 1, H/2, W]   (the planes as they lie in memory)
    uv -> Conv 1x2 stride (1,2) -> U, V
       -> Resize nearest x2 (asymmetric, floor)
    [y, u, v] -> Conv 1x1 (the colour matrix, /255) -> Clip 0..1 -> the network

Before quantization the model is the RGB one to 4e-5. Two things are
measured, not taken on trust:

- The upsampling is `asymmetric`/`floor`, as torch exports YOLOv8's own. With
  ONNX's default (`half_pixel`) the driver runs it as a shader, which the
  mini runtime cannot compile.
- Calibration has one frame more whose planes run 0..255. Each input's
  quantization is the range calibration shows it, and no picture's chroma
  reaches both ends (UV came out at 250/255). With it both inputs quantize as
  the identity, and the camera's bytes go to the NPU as they are; majestic
  refuses a model whose inputs do not.

## Releases

Only the `release` workflow publishes, never a workstation. A release carries
the models, their `.json`, `SHA256SUMS`, `eval.md` (the precompiled int8
detectors on an RV1126 against FP32 on held-out images; a model that loses a
detection at 0.5 fails the release), `lpr_eval.md` (the plate networks'
gate, above) and `points.md` (what each preset achieves on COCO val2017, on
the board).

The quantizing runs on GitHub's runner. Everything with the board in it runs
on the project's own runner (`[self-hosted, rknpu]`), which reaches an
RV1126 running OpenIPC through `$RKNPU_SSH` in its environment: a command
that runs its arguments on the board. `board.py setup` puts what the board
needs in `$RKNPU_DIR` (default `/tmp/rknpu`, a tmpfs): both runtimes and
`galcore_puma.ko` from airockchip/rknpu 1.7.7, pinned in `rknpu.txt`, and
`rknn_run` (`board/rknn_run.c`), and loads galcore unless one is loaded.
Nothing else on the board is written. The runner may keep COCO val2017
(1 GB, for the operating points) in `$RKNPU_CACHE`; it is checked against
`coco.txt` whether fetched or kept. A 512 MB RV1109 is not enough: the
full runtime ran out of memory there precompiling.

## Building

    pip install -r requirements-export.txt -r requirements-points.txt  # Python 3.11
    PY38=python3.8 RKNPU_SSH="ssh root@<rv1126>" bash scripts/build.sh out
    RKNPU_SSH=... bash scripts/points.sh out <val2017> <instances_val2017.json>

It needs Docker and `arm-linux-gnueabihf-gcc` ($CROSS_COMPILE) on this side.

`scripts/toolkit.sh` builds the toolkit's image (Docker, Ubuntu 20.04): the
wheel from the toolkit's release, hash-checked, and every dependency's wheel
fetched by a Python 3.8 (`$PY38`), the image's own.

## License

AGPL-3.0, as the Ultralytics YOLOv8 weights the detectors are compiled
from.
