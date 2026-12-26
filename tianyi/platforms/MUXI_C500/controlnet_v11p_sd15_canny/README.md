# ControlNet 1.1 SD 1.5 Canny on MetaX C500

This ControlNet guides Stable Diffusion 1.5 with a Canny edge map and a caption. Both platforms load the FP16 variant of the [ControlNet checkpoint](https://huggingface.co/lllyasviel/control_v11p_sd15_canny/tree/115a470d547982438f70198e353a921996e2e819) and sample in FP16 at 512 × 512 with 20 UniPC steps, guidance 7 and control scale 1.

## Inference

Build the [shared C500 image](../../../../dockerfiles/Dockerfile_MUXIC500) and set `MUXI_RENDER_DEVICE` to the allocated render node. The loader downloads ControlNet from Hugging Face and the [SD 1.5 base](https://modelscope.cn/models/AI-ModelScope/stable-diffusion-v1-5) and [CLIP files](https://modelscope.cn/models/black-forest-labs/FLUX.1-dev) from ModelScope.

Example input · [canny.png](../../../models/controlnet_v11p_sd15_canny/canny.png)

```sh
bash tianyi/platforms/MUXI_C500/controlnet_v11p_sd15_canny/run.sh \
  --image /workspace/tianyi/models/controlnet_v11p_sd15_canny/canny.png \
  --prompt 'A wooden bench in a sunny park.' \
  --seed 42 --output /outputs/bridge.png
```

## Evaluation

The [COCO evaluation](../../../../evaluation/coco_control/README.md) measures how closely the generated edges follow 25 reference maps. Mean edge F1 with a two-pixel tolerance was 0.731387 on C500 and 0.731057 on A100.

```sh
python3 -m evaluation.coco_control.evaluate_MUXIC500 --model controlnet_v11p_sd15_canny
```
