#!/usr/bin/env bash
set -eu
cd "$1"
sed '/^with gr.Blocks()/,$d; /^import gradio as gr$/d; /^output_dir = /d; /^ensure_dirname(output_dir)$/d; /self.device = .cuda./d; s/\.cuda()/\.to(self.device)/g; /        set_seed(seed)$/a\        torch.mlu.manual_seed_all(seed)
' run_gradio_video_driven.py > mofa_headless.py
sed -i 's/torch.cuda.synchronize()/torch.mlu.synchronize()/g' models/traj_ctrlnet.py
sed -i 's/\.cuda()/\.to("mlu:0")/g' models/cmp/models/single_stage_model.py models/cmp/utils/visualize_utils.py
sed -i '/def map_func(storage, location):/,+1d; s/map_location=map_func/map_location="cpu"/' models/cmp/utils/common_utils.py
sed -i 's/np.array(\[w0, h0, s, t\[0\], t\[1\], orig_left, orig_up, orig_crop_size\])/np.array([float(np.asarray(value).item()) for value in (w0, h0, s, t[0], t[1], orig_left, orig_up, orig_crop_size)], dtype=np.float32)/' sadtalker_video2pose/src/face3d/util/preprocess.py
echo 'from tianyi.platforms.MLU_590.mofa_video_hybrid.softsplat import softsplat' >models/softsplat.py
