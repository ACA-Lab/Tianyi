# Lumina-Next SFT on MLU590

[Lumina-Next SFT](https://huggingface.co/Alpha-VLLM/Lumina-Next-SFT) turns a text prompt into an image with Gemma 2B, NextDiT and the SDXL VAE. Gemma and NextDiT run in BF16 on MLU590. The CPU computes the small time embeddings from the checkpoint weights.

## Inference

Use the [shared MLU590 image](../../../../dockerfiles/README.md#mlu590-images). Accept the [Gemma terms](https://huggingface.co/google/gemma-2b) and sign in to Hugging Face. The launcher downloads the non-EMA checkpoint, encoder and VAE from the [A100 configuration](../../../models/lumina_next_sft/config.json).

For a new cache, run `python3 -m scripts.build_mlu590_sincos` once on an A100 and share `$HF_HOME/tianyi/a100-sincos` with the MLU host. The sampler uses the table to reproduce the initial noise for each seed.

```sh
bash tianyi/platforms/MLU_590/lumina_next_sft/run.sh \
  --prompt 'a sailboat on a quiet lake at dawn' --seed 42 --output /outputs/lumina_sft.png
```

## GenEval

The 100 prompts use seeds 42–141 and 1024 × 1024 images. The Euler schedule has 60 time points (59 updates), time shift 4 and guidance 4. GenEval scored **0.6875** on A100 and **0.7125** on MLU590.

```sh
python3 evaluation/geneval/evaluate_MLU590.py --model lumina_next_sft
```
