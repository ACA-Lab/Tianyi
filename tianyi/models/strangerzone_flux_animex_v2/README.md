# FLUX Animex v2 LoRA

Apply the Animex v2 LoRA to FLUX.1-dev on one A100. The archived settings used BF16 with model CPU offload, 512 × 512 pixels, 20 steps and a 256-token T5 limit. Guidance was 3.5 with a CUDA generator. [Adapter](https://huggingface.co/strangerzonehf/Flux-Animex-v2-LoRA/tree/a6efff529976ed297d5d81d4c8018c947cd9b637) · [Sampling settings](config.json)

```sh
bash tianyi/models/strangerzone_flux_animex_v2/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/strangerzone_flux_animex_v2/bench.png
```

GenEval accepted 79/80 single-object images and 17/20 two-object images in the archived 100-prompt run. Mean category accuracy was **0.91875**. [Evaluation protocol](../../../evaluation/geneval/README.md)

```sh
python3 evaluation/geneval/evaluate.py --model strangerzone_flux_animex_v2
```
