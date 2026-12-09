# rknn-toolkit 1.7.7, the toolkit for the RV1126/RV1109 NPU (RKNPU v1; toolkit2
# does not build for it). Its x86 wheels are cp36 and cp38: Ubuntu 20.04's own
# Python 3.8. scripts/toolkit.sh puts the toolkit's wheel (hash-checked, from
# its release) and every dependency's (docker/requirements.txt) in the build
# context; nothing is fetched from inside the build.
FROM ubuntu:20.04
ENV DEBIAN_FRONTEND=noninteractive
RUN apt-get update -q && apt-get install -qy --no-install-recommends python3 python3-pip \
    libglib2.0-0 libgomp1 libsm6 libxext6 libxrender1 libgl1 >/dev/null && rm -rf /var/lib/apt/lists/*
COPY wheels /tmp/wheels
RUN pip3 install -q --no-cache-dir --no-index --find-links /tmp/wheels \
    -r /tmp/wheels/requirements.txt && \
    pip3 install -q --no-cache-dir --no-deps /tmp/wheels/rknn_toolkit-1.7.7-cp38-cp38-linux_x86_64.whl && \
    rm -rf /tmp/wheels && python3 -c "from rknn.api import RKNN; RKNN()"
