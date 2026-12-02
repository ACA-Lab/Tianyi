# FLUX Super Realism LoRA

Apply the Super Realism LoRA to FLUX.1-dev on one A100. The archived settings used BF16 with model CPU offload, 512 × 512 pixels, 20 steps and a 256-token T5 limit. Guidance was 3.5 with a CUDA generator. [Adapter](https://huggingface.co/strangerzonehf/Flux-Super-Realism-LoRA/tree/321693353a5c05fe013ad431578d97e866159515) · [Sampling settings](config.json)

```sh
bash tianyi/models/strangerzone_flux_super_realism/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/strangerzone_flux_super_realism/bench.png
```

GenEval accepted 78/80 single-object images and 18/20 two-object images in the archived 100-prompt run. Mean category accuracy was **0.9375**. [Evaluation protocol](../../../evaluation/geneval/README.md)

```sh
python3 evaluation/geneval/evaluate.py --model strangerzone_flux_super_realism
```
