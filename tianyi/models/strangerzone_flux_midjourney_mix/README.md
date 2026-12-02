# FLUX Midjourney Mix LoRA

Apply the Midjourney Mix LoRA to FLUX.1-dev on one A100. The archived settings used BF16 with model CPU offload, 512 × 512 pixels, 20 steps and a 256-token T5 limit. Guidance was 3.5 with a CUDA generator. [Adapter](https://huggingface.co/strangerzonehf/Flux-Midjourney-Mix-LoRA/tree/7403da5790dc799ac5343faf74b26d25dafc4c88) · [Sampling settings](config.json)

```sh
bash tianyi/models/strangerzone_flux_midjourney_mix/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/strangerzone_flux_midjourney_mix/bench.png
```

GenEval accepted 80/80 single-object images and 15/20 two-object images in the archived 100-prompt run. Mean category accuracy was **0.875**. [Evaluation protocol](../../../evaluation/geneval/README.md)

```sh
python3 evaluation/geneval/evaluate.py --model strangerzone_flux_midjourney_mix
```
