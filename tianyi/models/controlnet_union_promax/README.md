# ControlNet Union SDXL ProMax

Generate four 512 × 512 images from a text prompt and a relative-depth map. The A100 run used SDXL Base, depth conditioning, 20 denoising steps, and CFG 7.5. [ControlNet weights](https://huggingface.co/brad-twinkl/controlnet-union-sdxl-1.0-promax)

Example input · [room-depth-control.png](room-depth-control.png)

~~~bash
bash tianyi/models/controlnet_union_promax/run.sh --image /workspace/tianyi/models/controlnet_union_promax/room-depth-control.png \
    --prompt 'A sunlit room with oak floors.' --output /outputs/generated
~~~

## Evaluation

~~~bash
python3 evaluation/multigen_depth/evaluate.py
~~~

The archived mean pixel RMSE is **61.68033210754395** (lower is better). The evaluation compares DPT-Large depth predictions to the supplied depth maps using the ControlNet++ formula. It uses the first 50 validation rows and four generated images per row. [MultiGen depth dataset](https://huggingface.co/datasets/limingcv/MultiGen-20M_depth_eval) · [ControlNet++ evaluation](https://github.com/liming-ai/ControlNet_Plus_Plus/blob/9ffe2645059c548a107875859d23230588d7142b/eval/eval_depth.py)
