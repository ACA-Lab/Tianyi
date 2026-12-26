# ControlNet 1.1 SD 1.5 SoftEdge on MetaX C500

[ControlNet SoftEdge](https://huggingface.co/lllyasviel/control_v11p_sd15_softedge/tree/b5bcad0c48e9b12f091968cf5eadbb89402d6bc9) uses a soft boundary map to guide the contours of a scene. Both platforms sample in FP16 at 512 × 512 with 20 UniPC steps, guidance 7 and control scale 1.

## Inference

Build the [shared C500 image](../../../../dockerfiles/Dockerfile_MUXIC500) and set `MUXI_RENDER_DEVICE` to the allocated render node. Supply a soft edge map as the condition. The first run downloads ControlNet from Hugging Face and the [SD 1.5 base](https://modelscope.cn/models/AI-ModelScope/stable-diffusion-v1-5) and [CLIP files](https://modelscope.cn/models/black-forest-labs/FLUX.1-dev) from ModelScope.

Example input · [soft-edges.png](../../../models/controlnet_sd15_softedge_coco25/soft-edges.png)

```sh
bash tianyi/platforms/MUXI_C500/controlnet_sd15_softedge_coco25/run.sh \
  --image /workspace/tianyi/models/controlnet_sd15_softedge_coco25/soft-edges.png \
  --prompt 'A wooden bench in a sunny park.' \
  --seed 42 --output /outputs/sailboat.png
```

## Evaluation

The [COCO evaluation](../../../../evaluation/coco_control/README.md) applies HED with continuous edge intensities to each of the 25 photos and its generated image. Mean edge F1 with a two-pixel tolerance was 0.858118 on C500 and 0.858642 on A100.

```sh
python3 -m evaluation.coco_control.evaluate_MUXIC500 --model controlnet_sd15_softedge_coco25
```
