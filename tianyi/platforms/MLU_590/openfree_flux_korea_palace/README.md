# FLUX Korea Palace LoRA on MLU590

The [Korea Palace LoRA](https://huggingface.co/openfree/flux-lora-korea-palace/tree/9b6a824f5f1b62f97ad4ade0d3a285057b0f2b6c) adapts FLUX.1-dev for Korean palace imagery. Both platforms run the BF16 base model with the FLUX.1-dev settings at 1024 × 1024, 50 steps and guidance 3.5. Model components move to the accelerator as they are needed.

```sh
bash tianyi/platforms/MLU_590/openfree_flux_korea_palace/run.sh --prompt 'a Korean palace in winter' --seed 42 --output /outputs/palace.png
```

```sh
python3 evaluation/geneval/evaluate_MLU590.py --model openfree_flux_korea_palace
```

The benchmark scores the first 100 GenEval prompts with the same seeds and generation settings as the A100 runner. [GenEval protocol](../../../../evaluation/geneval/README.md)
