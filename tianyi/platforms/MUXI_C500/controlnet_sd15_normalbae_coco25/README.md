# ControlNet 1.1 NormalBae on MetaX C500

[ControlNet NormalBae](https://huggingface.co/lllyasviel/control_v11p_sd15_normalbae/tree/cb7296e6587a219068e9d65864e38729cd862aa8)
guides Stable Diffusion 1.5 with a caption and an RGB map of surface normals.
It uses the [A100 settings](../../../models/controlnet_sd15_normalbae_coco25/config.json)
of FP16, 30 UniPC steps, guidance 7 and control strength 1 at 512 × 512.

## Inference

[Set up the shared C500 image](../whitebox_cartoonizer/README.md). The first run downloads ControlNet from
Hugging Face and the [SD 1.5 checkpoint](https://modelscope.cn/models/AI-ModelScope/stable-diffusion-v1-5)
and [CLIP files](https://modelscope.cn/models/black-forest-labs/FLUX.1-dev) from ModelScope.

Example input · [mug-normals.png](../../../models/controlnet_sd15_normalbae_coco25/mug-normals.png)

```sh
bash tianyi/platforms/MUXI_C500/controlnet_sd15_normalbae_coco25/run.sh \
  --image /workspace/tianyi/models/controlnet_sd15_normalbae_coco25/mug-normals.png \
  --prompt 'A blue ceramic mug.' \
  --seed 42 --output /outputs/arch.png
```

## Evaluation

The [COCO evaluation](../../../../evaluation/coco_control/README.md#normalbae)
estimates normals from 25 photos and their generated images with NormalBae on CPU.
Mean cosine similarity was **0.884099** on C500 and **0.895660** on A100.

```sh
python3 -m evaluation.coco_control.evaluate_MUXIC500 --model controlnet_sd15_normalbae_coco25
```
