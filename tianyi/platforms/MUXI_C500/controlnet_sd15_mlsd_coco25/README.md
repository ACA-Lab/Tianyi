# ControlNet 1.1 MLSD on MetaX C500

[ControlNet 1.1 MLSD](https://huggingface.co/lllyasviel/control_v11p_sd15_mlsd)
guides Stable Diffusion 1.5 with straight lines. On C500 the line encoder
computes its 3 × 3 convolutions as FP16 matrix products. The pipeline uses
the [A100 settings](../../../models/controlnet_sd15_mlsd_coco25/config.json)
of 20 UniPC steps, guidance 7 and 512 × 512 pixels.

## Inference

Follow the [C500 setup](../whitebox_cartoonizer/README.md).
The first run downloads ControlNet from Hugging Face and the
[SD 1.5 checkpoint](https://modelscope.cn/models/AI-ModelScope/stable-diffusion-v1-5)
and [CLIP files](https://modelscope.cn/models/black-forest-labs/FLUX.1-dev)
from ModelScope.

Example input · [room-lines.png](../../../models/controlnet_sd15_mlsd_coco25/room-lines.png)

```sh
bash tianyi/platforms/MUXI_C500/controlnet_sd15_mlsd_coco25/run.sh \
  --image /workspace/tianyi/models/controlnet_sd15_mlsd_coco25/room-lines.png \
  --prompt 'A sunlit room with a sofa below a window.' \
  --seed 42 --output /outputs/kitchen.png
```

## Evaluation

The [COCO evaluation](../../../../evaluation/coco_control/README.md)
extracts line maps from 25 photographs, generates an image for each caption
and reports mean line F1 with a two-pixel tolerance.

```sh
python3 -m evaluation.coco_control.evaluate_MUXIC500 --model controlnet_sd15_mlsd_coco25
```
