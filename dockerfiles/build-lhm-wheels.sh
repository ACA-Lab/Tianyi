#!/bin/sh
# Build the extensions for the same A100 and Torch ABI as the single-view runs.
set -eu
. /opt/tianyi/lhm-sources.env

fetch() {
    mkdir -p "$3"
    curl -fsSL "https://codeload.github.com/$1/tar.gz/$2" -o /tmp/lhm-source.tgz
    tar -xzf /tmp/lhm-source.tgz --strip-components=1 -C "$3"
}

fetch ashawkey/diff-gaussian-rasterization "$LHM_RASTER_REVISION" /tmp/lhm-raster
fetch g-truc/glm "$LHM_GLM_REVISION" /tmp/lhm-raster/third_party/glm
fetch facebookresearch/pytorch3d "$LHM_PYTORCH3D_REVISION" /tmp/lhm-pytorch3d
fetch hitsz-zuoqi/sam2 "$LHM_SAM2_REVISION" /tmp/lhm-sam2
mkdir -p /opt/lhm-wheels /opt/lhm-licenses
cp /tmp/lhm-raster/LICENSE.md /opt/lhm-licenses/Gaussian-Splatting.md
cp /tmp/lhm-raster/third_party/glm/copying.txt /opt/lhm-licenses/GLM.txt
cp /tmp/lhm-pytorch3d/LICENSE /opt/lhm-licenses/PyTorch3D.txt
cp /tmp/lhm-sam2/LICENSE /opt/lhm-licenses/SAM2.txt

FORCE_CUDA=1 SAM2_BUILD_CUDA=0 /opt/python310/bin/python -m pip wheel \
    --no-build-isolation --no-deps --wheel-dir /opt/lhm-wheels \
    /tmp/lhm-raster /tmp/lhm-pytorch3d /tmp/lhm-sam2
