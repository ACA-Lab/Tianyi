# SD3.5 Large Photorealistic LoRA on A100

[SD3.5 Large Photorealistic LoRA](https://huggingface.co/prithivMLmods/SD3.5-Large-Photorealistic-LoRA)
adapts Stable Diffusion 3.5 Large for photography. The loader maps the
adapter’s joint blocks to Diffusers layers and fuses them at scale 1.
The author’s preset uses BF16, 24 steps and guidance 4 at 960 × 1280.

## Inference

Run from the repository root with the [A100 image](../../../dockerfiles/README.md).
The launcher downloads [SD3.5 Large](https://modelscope.cn/models/AI-ModelScope/stable-diffusion-3.5-large)
from ModelScope and the LoRA from Hugging Face. The negative prompt is
`(lowres, low quality, worst quality)`.

```bash
bash tianyi/models/sd35_large_photorealistic_lora/run.sh \
    --prompt 'photorealistic portrait of a cellist in soft window light' --seed 42 --output /outputs/sd35_large_photorealistic_lora/sample.png
```

## Evaluation

[GenEval](../../../evaluation/geneval/README.md) uses the first 100 prompts
without a prefix. The CPU generator uses seeds 42–141.

```bash
python3 evaluation/geneval/evaluate.py --model sd35_large_photorealistic_lora
```
