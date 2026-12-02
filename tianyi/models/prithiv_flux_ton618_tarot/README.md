# FLUX Ton618 Tarot Cards LoRA

Apply the Ton618 Tarot Cards LoRA to FLUX.1-dev on one A100. The archived settings used BF16 with model CPU offload, 512 × 512 pixels, 20 steps and a 256-token T5 limit. Guidance was 3.5 with a CUDA generator. [Adapter](https://huggingface.co/prithivMLmods/Ton618-Tarot-Cards-Flux-LoRA/tree/f10e3197a2de8581ab3917dea9954b4248931bfd) · [Sampling settings](config.json)

```sh
bash tianyi/models/prithiv_flux_ton618_tarot/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/prithiv_flux_ton618_tarot/bench.png
```

GenEval accepted 79/80 single-object images and 20/20 two-object images in the archived 100-prompt run. Mean category accuracy was **0.99375**. [Evaluation protocol](../../../evaluation/geneval/README.md)

```sh
python3 evaluation/geneval/evaluate.py --model prithiv_flux_ton618_tarot
```
