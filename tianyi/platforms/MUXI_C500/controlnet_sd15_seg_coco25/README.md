# ControlNet 1.1 SD 1.5 Segmentation on MetaX C500

[ControlNet 1.1](https://huggingface.co/lllyasviel/control_v11p_sd15_seg)
guides Stable Diffusion 1.5 with a caption and an ADE20K segmentation
map. The [A100 pipeline](../../../models/controlnet_sd15_seg_coco25/infer.py)
runs in FP16 and uses 20 UniPC steps with guidance 7 at 512 × 512.

## Inference

Set `MUXI_RENDER_DEVICE` for the [shared C500 image](../../../../dockerfiles/Dockerfile_MUXIC500). The launcher downloads the
ControlNet weights from Hugging Face and the
[base checkpoint](https://modelscope.cn/models/AI-ModelScope/stable-diffusion-v1-5)
and [CLIP files](../../../models/sd15_controlnet/coco_clip.json) from ModelScope.

Example input · [mug-regions.png](../../../models/controlnet_sd15_seg_coco25/mug-regions.png)

```sh
bash tianyi/platforms/MUXI_C500/controlnet_sd15_seg_coco25/run.sh \
  --image /workspace/tianyi/models/controlnet_sd15_seg_coco25/mug-regions.png \
  --prompt 'A ceramic mug on a wooden table.' \
  --seed 42 --output /outputs/giraffes.png
```

## Evaluation

The [COCO evaluator](../../../../evaluation/coco_control/README.md)
uses UperNet to label each of 25 reference photos and each generated image.
It measures how closely the generated scene follows the segmentation map.

```sh
python3 -m evaluation.coco_control.evaluate_MUXIC500 --model controlnet_sd15_seg_coco25
```
