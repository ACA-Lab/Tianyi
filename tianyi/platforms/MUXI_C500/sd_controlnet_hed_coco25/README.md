# SD 1.5 ControlNet HED on MetaX C500

[ControlNet HED](https://huggingface.co/lllyasviel/sd-controlnet-hed/tree/04473d9334ab44908daa66107bbfb6f710aa056d) follows the contours of a soft edge map.
The [A100 settings](../../../models/sd_controlnet_hed_coco25/config.json) use FP16,
512 × 512 images, 20 UniPC steps, guidance 7 and control scale 1.

## Inference

Follow the [C500 setup](../whitebox_cartoonizer/README.md) and supply a
HED edge map. The first run downloads ControlNet from Hugging Face,
then [Stable Diffusion 1.5](https://modelscope.cn/models/AI-ModelScope/stable-diffusion-v1-5)
and the [CLIP files](https://modelscope.cn/models/black-forest-labs/FLUX.1-dev) from ModelScope.

Example input · [soft-edges.png](../../../models/sd_controlnet_hed_coco25/soft-edges.png)

```sh
bash tianyi/platforms/MUXI_C500/sd_controlnet_hed_coco25/run.sh \
  --image /workspace/tianyi/models/sd_controlnet_hed_coco25/soft-edges.png \
  --prompt 'A wooden bench in a sunny park.' \
  --seed 42 --output /outputs/hed.png
```

## Evaluation

The [COCO evaluator](../../../../evaluation/coco_control/README.md) applies
HED to each source photo and its generated image.
It averages edge F1 over 25 pairs with a two-pixel tolerance.

```sh
python3 -m evaluation.coco_control.evaluate_MUXIC500 --model sd_controlnet_hed_coco25
```
