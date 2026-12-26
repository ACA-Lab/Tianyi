# ControlNet 1.1 SD 1.5 Scribble on MetaX C500

[ControlNet Scribble](https://huggingface.co/lllyasviel/control_v11p_sd15_scribble/tree/3564ec7b87dd706d5fc760d21c9e90bb160d1e9f) uses sparse white strokes to specify the layout of a scene. Both platforms sample in FP16 at 512 × 512 with 20 UniPC steps, guidance 7 and control scale 1.

## Inference

Build the [shared C500 image](../../../../dockerfiles/Dockerfile_MUXIC500) and set `MUXI_RENDER_DEVICE` to the allocated render node. Supply a scribble map as the condition. The first run downloads ControlNet from Hugging Face and the [SD 1.5 base](https://modelscope.cn/models/AI-ModelScope/stable-diffusion-v1-5) and [CLIP files](https://modelscope.cn/models/black-forest-labs/FLUX.1-dev) from ModelScope.

Example input · [sailboat.png](../../../models/controlnet_sd15_scribble_coco25/sailboat.png)

```sh
bash tianyi/platforms/MUXI_C500/controlnet_sd15_scribble_coco25/run.sh \
  --image /workspace/tianyi/models/controlnet_sd15_scribble_coco25/sailboat.png \
  --prompt 'A blue sailboat on a calm sea.' \
  --seed 42 --output /outputs/cabin.png
```

## Evaluation

The [COCO evaluation](../../../../evaluation/coco_control/README.md) applies HED in scribble mode to each of the 25 photos and its generated image. Mean edge F1 with a two-pixel tolerance was 0.651717 on C500 and 0.625420 on A100.

```sh
python3 -m evaluation.coco_control.evaluate_MUXIC500 --model controlnet_sd15_scribble_coco25
```
