# ControlNet 1.1 OpenPose on MetaX C500

[ControlNet 1.1 OpenPose](https://huggingface.co/lllyasviel/control_v11p_sd15_openpose/tree/9ae9f970358db89e211b87c915f9535c6686d5ba)
uses a pose map to guide the placement of people in a Stable Diffusion 1.5
image. The [A100 configuration](../../../models/controlnet_sd15_openpose_coco25/config.json)
sets the output to 512 × 512, with 20 UniPC steps and guidance 7 in FP16.

## Inference

Use the [shared C500 image](../whitebox_cartoonizer/README.md). The first run downloads ControlNet from
Hugging Face and the [SD 1.5 weights](https://modelscope.cn/models/AI-ModelScope/stable-diffusion-v1-5)
and [CLIP text encoder](https://modelscope.cn/models/black-forest-labs/FLUX.1-dev)
from ModelScope.

Example input · [pose.png](../../../models/controlnet_sd15_openpose_coco25/pose.png)

```sh
bash tianyi/platforms/MUXI_C500/controlnet_sd15_openpose_coco25/run.sh \
  --image /workspace/tianyi/models/controlnet_sd15_openpose_coco25/pose.png \
  --prompt 'A dancer on stage.' \
  --seed 42 --output /outputs/pose.png
```

## Evaluation

The [COCO evaluation](../../../../evaluation/coco_control/README.md#pose-and-caption-retrieval)
draws 25 pose maps from annotated keypoints. CLIP ranks all 25 captions
for each generated image. Both C500 and A100 retrieved 24 of 25 captions (0.96).

```sh
python3 -m evaluation.coco_control.evaluate_MUXIC500 --model controlnet_sd15_openpose_coco25
```
