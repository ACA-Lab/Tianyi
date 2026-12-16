# Storyboard Sketch on MetaX C500

[Storyboard Sketch](https://huggingface.co/blink7630/storyboard-sketch/tree/be328fecdfe3fb053a500376283013f34f99eebb)
is a LoRA for generating storyboard drawings with SDXL Base 1.0. C500 uses
the [A100 settings](../../../models/storyboard_sketch/config.json) with FP16
weights, LoRA scale 1, 20 Euler steps and guidance 5 at 512 × 512.

## Inference

Build the [shared image](../../../../dockerfiles/Dockerfile_MUXIC500) and set
`MUXI_RENDER_DEVICE` to your assigned card. Follow the [one-time A100 lookup
table export](../pyramid_flow_sd3/README.md#inference) and place `a100-trig.npz`
in `outputs/` to reproduce the initial noise for each seed. The launcher
downloads [SDXL Base 1.0](https://modelscope.cn/models/AI-ModelScope/stable-diffusion-xl-base-1.0)
from ModelScope and the LoRA from Hugging Face.

```sh
export TIANYI_ASSET_DIR="$PWD/outputs"
bash tianyi/platforms/MUXI_C500/storyboard_sketch/run.sh \
  --prompt 'a photo of a bench' --seed 42 --output /outputs/bench.png
```

## Evaluation

Keep `TIANYI_ASSET_DIR` set. [GenEval](../../../../evaluation/geneval/README.md)
generates one image for each of the first 100 prompts with seeds 42–141
and scores the images with the CPU detector.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model storyboard_sketch
```
