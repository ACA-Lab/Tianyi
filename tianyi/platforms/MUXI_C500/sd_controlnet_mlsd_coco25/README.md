# SD 1.5 ControlNet MLSD on MetaX C500

[ControlNet MLSD](https://huggingface.co/lllyasviel/sd-controlnet-mlsd/tree/456fc1af4dc8f7d5fa6c949c5040d3828a24e3ad)
guides Stable Diffusion 1.5 with straight line segments from a scene.
The [A100 configuration](../../../models/sd_controlnet_mlsd_coco25/config.json)
sets 512 × 512 pixels, 20 UniPC steps and guidance 7. Inference runs in FP16.

## Inference

Follow the [C500 setup](../whitebox_cartoonizer/README.md) and supply a
512 × 512 MLSD map with white lines on a black background. The first run
downloads ControlNet from Hugging Face and the
[SD 1.5 checkpoint](https://modelscope.cn/models/AI-ModelScope/stable-diffusion-v1-5)
and [CLIP files](https://modelscope.cn/models/black-forest-labs/FLUX.1-dev)
from ModelScope.

Example input · [room-lines.png](../../../models/sd_controlnet_mlsd_coco25/room-lines.png)

```sh
bash tianyi/platforms/MUXI_C500/sd_controlnet_mlsd_coco25/run.sh \
  --image /workspace/tianyi/models/sd_controlnet_mlsd_coco25/room-lines.png \
  --prompt 'A sunlit room with a sofa below a window.' \
  --seed 42 --output /outputs/room.png
```

## Evaluation

The [COCO evaluator](../../../../evaluation/coco_control/README.md) extracts
line maps from 25 photographs and their generated images. It measures how
closely the generated lines follow each input map.

```sh
python3 -m evaluation.coco_control.evaluate_MUXIC500 --model sd_controlnet_mlsd_coco25
```
