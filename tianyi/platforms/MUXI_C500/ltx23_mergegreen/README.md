# LTX-2.3 MergeGreen on MetaX C500

MergeGreen fills the 65 middle frames of a 97-frame clip using the first
and last 16 frames as context. It uses [LTX-2.3](https://huggingface.co/Lightricks/LTX-2.3)
with the [MergeGreen adapter](https://huggingface.co/siraxe/MergeGreen_IC-lora_ltx2.3).
The workflow uses eight Euler ancestral steps at 576 × 320 and 24 fps,
with BF16 denoising and both VAEs running in FP32 on the CPU.

Build the [shared C500 image](../../../../dockerfiles/Dockerfile_MUXIC500),
set `MUXI_RENDER_DEVICE` to the allocated render node and place the input
video in `outputs/input.mp4`. Run from the repository root. The launcher
downloads the pinned weights on first use.

```sh
tianyi/platforms/MUXI_C500/ltx23_mergegreen/run.sh --video /outputs/input.mp4 \
  --prompt 'Connect the beginning and ending smoothly' --seed 42 \
  --output /outputs/mergegreen.mp4
```

## Evaluation

The [VC-Bench evaluation](../../../../evaluation/vcbench_transition/README.md)
downloads the five source videos and measures RGB changes across the
generated frames and the two joins.

```sh
export TIANYI_COMFY_ROOT=/opt/ComfyUI-0.37
export TIANYI_MUXI_PYTHONPATH=/opt/tianyi/av-17.1:/opt/tianyi/transformers-4.57:/opt/tianyi/comfyui-0.37:/opt/tianyi/comfyui
bash scripts/run_muxic500.sh -m evaluation.vcbench_transition.evaluate_MUXIC500 \
  --output /outputs/ltx23_mergegreen
```
