# ControlNet 1.1 SD 1.5 Lineart on MetaX C500

[ControlNet Lineart](https://huggingface.co/lllyasviel/control_v11p_sd15_lineart/tree/8a158f547e031c5b8fbca19ead09a74767ff4db0) uses a line drawing to guide the shapes in a generated image. Both platforms sample in FP16 at 512 × 512 with 20 UniPC steps, guidance 7 and control scale 1.

## Inference

Build the [shared C500 image](../../../../dockerfiles/Dockerfile_MUXIC500) and set `MUXI_RENDER_DEVICE` to the allocated render node. Supply a line drawing as the condition. The first run downloads ControlNet from Hugging Face and the [SD 1.5 base](https://modelscope.cn/models/AI-ModelScope/stable-diffusion-v1-5) and [CLIP files](https://modelscope.cn/models/black-forest-labs/FLUX.1-dev) from ModelScope.

Example input · [drawing.png](../../../models/controlnet_sd15_lineart_coco25/drawing.png)

```sh
bash tianyi/platforms/MUXI_C500/controlnet_sd15_lineart_coco25/run.sh \
  --image /workspace/tianyi/models/controlnet_sd15_lineart_coco25/drawing.png \
  --prompt 'A wooden bench in a park in autumn.' \
  --seed 42 --output /outputs/lighthouse.png
```

## Evaluation

The [COCO evaluation](../../../../evaluation/coco_control/README.md) applies the fine Lineart detector to each of the 25 photos and its generated image. Mean edge F1 with a two-pixel tolerance was 0.642315 on C500 and 0.633521 on A100.

```sh
python3 -m evaluation.coco_control.evaluate_MUXIC500 --model controlnet_sd15_lineart_coco25
```
