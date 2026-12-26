# SD 1.5 ControlNet Scribble on MetaX C500

[ControlNet Scribble](https://huggingface.co/lllyasviel/sd-controlnet-scribble/tree/864edcd5ccc6ee2695eeebea5b4512100c83e7b3) uses sparse white strokes to guide the layout of an image.
The [A100 settings](../../../models/sd_controlnet_scribble_coco25/config.json) use FP16,
512 × 512 images, 20 UniPC steps, guidance 7 and control scale 1.

## Inference

Follow the [C500 setup](../whitebox_cartoonizer/README.md) and supply a
white-on-black scribble map. The first run downloads ControlNet from Hugging Face,
then [Stable Diffusion 1.5](https://modelscope.cn/models/AI-ModelScope/stable-diffusion-v1-5)
and the [CLIP files](https://modelscope.cn/models/black-forest-labs/FLUX.1-dev) from ModelScope.

Example input · [sailboat.png](../../../models/sd_controlnet_scribble_coco25/sailboat.png)

```sh
bash tianyi/platforms/MUXI_C500/sd_controlnet_scribble_coco25/run.sh \
  --image /workspace/tianyi/models/sd_controlnet_scribble_coco25/sailboat.png \
  --prompt 'A blue sailboat on a calm sea.' \
  --seed 42 --output /outputs/scribble.png
```

## Evaluation

The [COCO evaluator](../../../../evaluation/coco_control/README.md) applies
HED in scribble mode to each source photo and its generated image.
It averages edge F1 over 25 pairs with a two-pixel tolerance.

```sh
python3 -m evaluation.coco_control.evaluate_MUXIC500 --model sd_controlnet_scribble_coco25
```
