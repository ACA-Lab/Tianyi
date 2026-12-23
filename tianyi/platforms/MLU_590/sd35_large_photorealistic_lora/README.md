# SD3.5 Large Photorealistic LoRA on MLU590

[SD3.5 Large Photorealistic LoRA](https://huggingface.co/prithivMLmods/SD3.5-Large-Photorealistic-LoRA)
adapts Stable Diffusion 3.5 Large for photography. The loader maps the
adapter’s joint blocks to Diffusers layers and fuses them at scale 1.
The author’s preset uses BF16, 24 steps and guidance 4 at 960 × 1280.

## Inference

Run from the repository root with the [MLU590 image](../../../../dockerfiles/README.md).
The launcher downloads [SD3.5 Large](https://modelscope.cn/models/AI-ModelScope/stable-diffusion-3.5-large)
from ModelScope and the LoRA from Hugging Face. The negative prompt is
`(lowres, low quality, worst quality)`.

```bash
bash tianyi/platforms/MLU_590/sd35_large_photorealistic_lora/run.sh \
    --prompt 'photorealistic portrait of a cellist in soft window light' --seed 42 --output /outputs/sd35_large_photorealistic_lora/sample.png
```

## Evaluation

[GenEval](../../../../evaluation/geneval/README.md) uses the first 100 prompts
without a prefix. The MLU generates each image from CPU noise seeded
with 42–141. The host CPU runs the detector.

```bash
python3 evaluation/geneval/evaluate_MLU590.py --model sd35_large_photorealistic_lora
```
