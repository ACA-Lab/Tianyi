#!/usr/bin/env bash
# Install the user's licensed LHM release and priors into the mounted cache.
set -eu
mkdir -p "$LHM_SOURCE"
cd "$LHM_SOURCE"
if [[ ! -f LHM/models/modeling_human_lrm.py ]]; then
    curl -fsSL https://codeload.github.com/aigc3d/LHM/tar.gz/4f88aaeb3629249fbbddb4d0784a06962d9e1338 -o /tmp/lhm-source.tgz
    tar -xzf /tmp/lhm-source.tgz --strip-components=1
fi
# Use the original float type after NumPy removed its legacy alias.
sed -i 's/astype(np.float)/astype(float)/' engine/SegmentAPI/SAM.py
if ! python -c 'from importlib.metadata import version; assert version("smplx") == "0.1.28"' 2>/dev/null; then
    python -m pip install --no-deps --target .tianyi-python smplx==0.1.28
fi

archive=$(hf download 3DAIGC/LHM LHM_prior_model.tar --revision 5730e2d4559091657c3cd3fe248ced49efb1607f)
tar -xf "$archive" ./pretrained_models ./gfpgan/weights
ln -sfnT ../gfpgan pretrained_models/gfpgan
ln -sfnT human_model_files/flame pretrained_models/flame
ln -sfnT human_model_files/smplx pretrained_models/smplx
curl -fLsS https://github.com/TencentARC/GFPGAN/releases/download/v1.3.0/GFPGANv1.3.pth -o gfpgan/weights/GFPGANv1.3.pth
curl -fLsS https://virutalbuy-public.oss-cn-hangzhou.aliyuncs.com/share/aigc3d/data/LHM/1_20000.ply -o pretrained_models/dense_sample_points/1_20000.ply
