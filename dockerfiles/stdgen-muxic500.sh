#!/usr/bin/env bash
set -eu

cd "$1"
module=tianyi.platforms.MUXI_C500.stdgen

sed -i "/^import torch$/a from $module.attention import sdpa
s/xformers.ops.memory_efficient_attention/sdpa/g" \
    canonicalize/models/{attention,transformer_mv2d}.py multiview/models/transformer_mv2d*.py

# Only the two image stages use the card. Keep the mesh stages on CPU.
sed -i -e "s/'cuda'/'cpu'/g" -e 's/"cuda"/"cpu"/g' -e 's/\.cuda()/\.cpu()/g' \
    infer_slrm.py infer_refine.py refine/{mesh_refine,func,render}.py \
    slrm/models/geometry/{camera/perspective_camera,render/neural_render}.py \
    slrm/models/geometry/rep_3d/{dmtet,flexicubes,flexicubes_geometry}.py
sed -i "s/torch.device('cpu' if torch.cuda.is_available() else 'cpu')/torch.device('cpu')/;s|slrm/cameras.npy|$PWD/slrm/cameras.npy|" infer_slrm.py

# The no-decomposition path does not run SAM.
sed -i '/^from segment_anything import /,/^)/d' infer_refine.py
sed -i "s/^import torch_scatter$/from $module import scatter as torch_scatter/" refine/{opt,remesh}.py
sed -i "s/^import nvdiffrast.torch as dr$/from $module import renderer as dr/" \
    refine/{func,render}.py slrm/{models/lrm,models/lrm_mesh,utils/mesh_util}.py \
    slrm/models/geometry/{render/neural_render,rep_3d/extract_texture_map}.py

# NeuralRender uses one front layer.
sed -i '/with dr.DepthPeeler/,/gb_feat, _ = interpolate/c\
        rast, db = dr.rasterize(self.ctx, v_pos_clip, mesh_t_pos_idx_fx3, [resolution * spp, resolution * spp])\
        gb_feat, _ = interpolate(mesh_v_feat_bxnxd, rast, mesh_t_pos_idx_fx3)' \
    slrm/models/geometry/render/neural_render.py
