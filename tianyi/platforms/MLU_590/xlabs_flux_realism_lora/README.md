# XLabs FLUX Realism LoRA on MLU590

[XLabs FLUX Realism LoRA](https://huggingface.co/XLabs-AI/flux-RealismLora/tree/1965e17d2e745fcbf8f4004bdbdf603421ef37a8) is a rank-16 adapter for generating photorealistic images with FLUX.1-dev. Both platforms use the same [model revisions and sampling settings](../../../models/xlabs_flux_realism_lora/config.json). The [XLabs sampler](https://github.com/XLabs-AI/x-flux/blob/9d9a348afa7ef3d4e09a0a40c67a349af9e28a88/README.md#lora-1) runs 50 steps at 1024 × 768 with guidance 4.

## Inference

Run from the repository root. The first run downloads the LoRA and T5 from Hugging Face and the FLUX.1-dev weights, autoencoder and CLIP from ModelScope. Allow about 69 GB for the cache.

The text encoders and FLUX run in BF16 on one MLU590. To match the initial noise on A100, run `python3 -m scripts.build_mlu590_sincos` once on an A100 and share `$HF_HOME/tianyi/a100-sincos` with the MLU host.

```bash
bash tianyi/platforms/MLU_590/xlabs_flux_realism_lora/run.sh \
    --prompt 'a photo of a wooden bench in a park on a misty morning' --seed 42 \
    --output /outputs/xlabs_flux_realism_lora/sample.png
```

## GenEval

The [GenEval script](../../../../evaluation/geneval/README.md) generates 100 images on MLU590 with seeds 42–141 and scores them on CPU. The run scored **0.84375** on MLU590 and **0.81250** on A100. Both scores include all 100 prompts.

```bash
python3 evaluation/geneval/evaluate_MLU590.py --model xlabs_flux_realism_lora
```
