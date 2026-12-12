# SD 1.5 ControlNet Segmentation on MetaX C500

ControlNet guides Stable Diffusion 1.5 with a caption and a color map of
the objects in the scene. This model uses the ADE20K palette and generates
a 512 × 512 image in 20 UniPC steps with guidance 7.

## Inference

Follow the [C500 setup](../whitebox_cartoonizer/README.md) and place a
segmentation map in `outputs/scene.png`. The first run downloads the
[ControlNet weights](https://huggingface.co/lllyasviel/sd-controlnet-seg/tree/ecdcb5645b5099c9a7500a504fb9ab3f743c4d96),
[SD 1.5 checkpoint](https://modelscope.cn/models/AI-ModelScope/stable-diffusion-v1-5)
and [CLIP files](../../../models/sd15_controlnet/coco_clip.json).

```sh
bash tianyi/platforms/MUXI_C500/sd_controlnet_seg_coco25/run.sh \
  --image /outputs/scene.png --prompt 'two giraffes in a room' \
  --seed 42 --output /outputs/giraffes.png
```

## Evaluation

The [COCO evaluation](../../../../evaluation/coco_control/README.md) downloads
25 validation images and uses UperNet to label each source and output image.
ControlNet runs in FP16 and UperNet runs in FP32 on both platforms.

```sh
python3 -m evaluation.coco_control.evaluate_MUXIC500 --model sd_controlnet_seg_coco25
```
