# XLabs FLUX Realism LoRA

[XLabs FLUX Realism LoRA](https://huggingface.co/XLabs-AI/flux-RealismLora/tree/1965e17d2e745fcbf8f4004bdbdf603421ef37a8) is a rank-16 adapter for generating photorealistic images with FLUX.1-dev. The [XLabs example](https://github.com/XLabs-AI/x-flux/blob/9d9a348afa7ef3d4e09a0a40c67a349af9e28a88/README.md#lora-1) uses a 1024 × 768 canvas. The [sampler](config.json) runs 50 steps with guidance 4. The text encoders and FLUX run in BF16 on one A100.

## Inference

Run from the repository root. The first run downloads the LoRA and T5 from Hugging Face and the FLUX.1-dev weights, autoencoder and CLIP from ModelScope. Allow about 69 GB for the cache.

```bash
bash tianyi/models/xlabs_flux_realism_lora/run.sh --prompt 'a photo of a wooden bench in a park on a misty morning' --seed 42 --output /outputs/xlabs_flux_realism_lora/sample.png
```

## GenEval

On A100, [GenEval](../../../evaluation/geneval/README.md) accepted 78/80 single-object images and 13/20 two-object images. Mean category accuracy was **0.81250**.

```bash
python3 evaluation/geneval/evaluate.py --model xlabs_flux_realism_lora
```
