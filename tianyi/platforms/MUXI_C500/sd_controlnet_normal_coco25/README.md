# SD 1.5 ControlNet Normal on MetaX C500

[ControlNet Normal](https://huggingface.co/lllyasviel/sd-controlnet-normal/tree/1cbed9b3ca84422e4a2f23c14b9f5a114742b31d)
guides Stable Diffusion 1.5 with a caption and an RGB map of surface normals.
It uses the [A100 settings](../../../models/sd_controlnet_normal_coco25/config.json)
of FP16, 20 UniPC steps, guidance 7 and control strength 1 at 512 × 512.

## Inference

[Set up the shared C500 image](../whitebox_cartoonizer/README.md) and place
a normal map in your input directory. The first run downloads ControlNet from
Hugging Face and the [SD 1.5 checkpoint](https://modelscope.cn/models/AI-ModelScope/stable-diffusion-v1-5)
and [CLIP files](https://modelscope.cn/models/black-forest-labs/FLUX.1-dev) from ModelScope.

```sh
TIANYI_ASSET_DIR=/path/to/inputs bash tianyi/platforms/MUXI_C500/sd_controlnet_normal_coco25/run.sh \
  --image /assets/normal.png --prompt "a wooden toy on a table" \
  --seed 42 --output /outputs/toy.png
```

## Evaluation

The [COCO evaluation](../../../../evaluation/coco_control/README.md#dpt-surface-normals)
estimates normals from 25 photos and their generated images with DPT Hybrid MiDaS.
Mean cosine similarity was **0.810112** on C500 and **0.807870** on A100.

```sh
python3 -m evaluation.coco_control.evaluate_MUXIC500 --model sd_controlnet_normal_coco25
```
