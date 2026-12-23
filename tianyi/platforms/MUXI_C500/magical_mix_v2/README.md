# MagicalMix v2 on MetaX C500

[MagicalMix v2](https://huggingface.co/mekabu/MagicalMix_v2) generates anime
illustrations. The Softer preset uses the pastel VAE, EasyNegative and
bad_prompt_version2. It samples at 512 × 768 with 40 Euler ancestral
steps, guidance 8 and CLIP skip 1. A second pass doubles the latent
resolution and refines it for 30 steps at strength 0.5.

## Inference

Follow the [C500 setup](../README.md#setup) and run from the repository
root. The first run downloads the weights listed in [config.json](config.json).

```sh
bash tianyi/platforms/MUXI_C500/magical_mix_v2/run.sh \
  --prompt 'a small red train beside a lake' --seed 42 --output /outputs/train.png
```

## Evaluation

[GenEval](../../../../evaluation/geneval/README.md) generates and scores
one image for each of the first 100 prompts using seeds 42–141.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model magical_mix_v2
```
