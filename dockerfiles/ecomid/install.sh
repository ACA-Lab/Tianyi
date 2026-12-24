#!/usr/bin/env bash
set -euo pipefail

plugin=/opt/tianyi/ecomid-nodes/EcomID
archive=/tmp/ecomid-source.tar.gz
mkdir -p "$plugin"
curl -fsSL "https://codeload.github.com/alimama-creative/SDXL_EcomID_ComfyUI/tar.gz/${ECOMID_REVISION}" -o "$archive"
prefix="SDXL_EcomID_ComfyUI-${ECOMID_REVISION}"
tar -xzf "$archive" --strip-components=1 -C "$plugin" \
    "$prefix/CrossAttentionPatch.py" "$prefix/EcomID.py" "$prefix/__init__.py" \
    "$prefix/encoders.py" "$prefix/resampler.py" "$prefix/utils.py" "$prefix/eva_clip" "$prefix/LICENSE"
rm "$archive"

# The authors store these source modules with Git LFS.
for file in CrossAttentionPatch.py EcomID.py __init__.py encoders.py resampler.py utils.py eva_clip/__init__.py eva_clip/utils.py; do
    if ! grep -qx "version https://git-lfs.github.com/spec/v1" "$plugin/$file"; then continue; fi
    checksum=$(sed -n 's/^oid sha256://p' "$plugin/$file")
    curl -fsSL "https://media.githubusercontent.com/media/alimama-creative/SDXL_EcomID_ComfyUI/${ECOMID_REVISION}/$file" -o "$plugin/$file"
    echo "$checksum  $plugin/$file" | sha256sum -c -
done
patch -d "$plugin" -p1 < /tmp/ecomid/cpu-projections.patch
mv /tmp/ecomid/table_euler /opt/tianyi/ecomid-nodes/

if [[ "${1:-}" == --nodes-only ]]; then
    exit 0
fi

python -m venv --without-pip --system-site-packages /opt/ecomid
echo /opt/comfy/lib/python3.10/site-packages > /opt/ecomid/lib/python3.10/site-packages/comfy.pth
/opt/ecomid/bin/python -m pip install cython==3.3.0
CC=gcc-10 CXX=g++-10 /opt/ecomid/bin/python -m pip install --no-build-isolation \
    torch==2.6.0 torchvision==0.21.0 numpy==1.26.4 pillow==12.3.0 scipy==1.15.3 \
    opencv-python==4.11.0.86 opencv-python-headless==4.11.0.86 \
    facexlib==0.3.0 insightface==0.7.3 onnxruntime==1.18.0 \
    filterpy==1.4.5 scikit-image==0.25.2 scikit-learn==1.7.2 \
    easydict==1.13 matplotlib==3.10.9
/opt/ecomid/bin/python -c "from insightface.app import FaceAnalysis; from facexlib.utils.face_restoration_helper import FaceRestoreHelper"
