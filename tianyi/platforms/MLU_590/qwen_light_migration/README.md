# Qwen Edit 2509 Light Migration

This Qwen Image Edit workflow relights a source photo using the lighting
and color tone of a separate reference. The ComfyUI graph scales
both images to one megapixel and uses the lighting and eight-step Lightning
LoRAs at strength 1, with Euler sampling, the simple scheduler, and CFG 1.
The denoiser stores the original E4M3 FP8 weights and computes in BF16.

The launcher downloads the pinned weights to the Hugging Face cache.
[Lighting adapter](https://huggingface.co/dx8152/Qwen-Edit-2509-Light-Migration/tree/402a49e4afaf739e7dc21da3549ae9353db9759b)
· [FP8 weights](https://huggingface.co/aidiffuser/Qwen-Image-Edit-2509/tree/24b201bef83f0818a0470650c653541a9721dd41)

Example inputs · [material-preview.jpg](../../../models/qwen_light_migration/material-preview.jpg) · [warm-studio.jpg](../../../models/qwen_light_migration/warm-studio.jpg)

```sh
bash tianyi/platforms/MLU_590/qwen_light_migration/run.sh \
  --image /workspace/tianyi/models/qwen_light_migration/material-preview.jpg \
          /workspace/tianyi/models/qwen_light_migration/warm-studio.jpg \
  --seed 42 \
  --prompt '参考图2的色调和光照，对图1的场景重新照明。' \
  --output /outputs/relit.png
```

The PST50 evaluator pairs each source with the style image 25 positions
later, wrapping at 50. ImgEdit Judge scores the source, lighting reference,
and result in that order. [PST50 data and scoring](../../../../evaluation/pst50/README.md)

```sh
python3 evaluation/pst50/evaluate_MLU590.py --model qwen_light_migration
```
