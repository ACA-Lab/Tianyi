# ControlNet 1.1 SD 1.5 Depth on MetaX C500

[ControlNet Depth](https://huggingface.co/lllyasviel/control_v11f1p_sd15_depth/tree/539f99181d33db39cf1af2e517cd8056785f0a87)
guides Stable Diffusion 1.5 with a grayscale depth map and a caption.
The [A100 settings](../../../models/controlnet_sd15_depth_coco25/config.json)
use FP16, 20 UniPC steps, guidance 7 and control strength 1 at 512 × 512.

## Inference

[Set up the shared C500 image](../whitebox_cartoonizer/README.md). The first run downloads ControlNet from
Hugging Face and the [SD 1.5 checkpoint](https://modelscope.cn/models/AI-ModelScope/stable-diffusion-v1-5)
and [CLIP files](https://modelscope.cn/models/black-forest-labs/FLUX.1-dev) from ModelScope.

Example input · [room-depth-control.png](../../../models/controlnet_sd15_depth_coco25/room-depth-control.png)

```sh
bash tianyi/platforms/MUXI_C500/controlnet_sd15_depth_coco25/run.sh \
  --image /workspace/tianyi/models/controlnet_sd15_depth_coco25/room-depth-control.png \
  --prompt 'A sunlit room with oak floors.' \
  --seed 42 --output /outputs/boat.png
```

## Evaluation

The [COCO evaluation](../../../../evaluation/coco_control/README.md#relative-depth)
compares the depth ordering in 25 source photos and their generated images.
The mean Spearman correlation was **0.917369** on C500 and **0.923136** on A100.

```sh
python3 -m evaluation.coco_control.evaluate_MUXIC500 --model controlnet_sd15_depth_coco25
```
