# FLUX Midjourney Mix2 LoRA

Apply the Midjourney Mix2 LoRA to FLUX.1-dev on one A100. The archived settings used BF16 with model CPU offload, 512 × 512 pixels, 20 steps and a 256-token T5 limit. Guidance was 3.5 with a CUDA generator. [Adapter](https://huggingface.co/strangerzonehf/Flux-Midjourney-Mix2-LoRA/tree/6b6aaf586f83fd2093519fb62015a771c7aff240) · [Sampling settings](config.json)

```sh
bash tianyi/models/strangerzone_flux_midjourney_mix2/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/strangerzone_flux_midjourney_mix2/bench.png
```

GenEval accepted 79/80 single-object images and 20/20 two-object images in the archived 100-prompt run. Mean category accuracy was **0.99375**. [Evaluation protocol](../../../evaluation/geneval/README.md)

```sh
python3 evaluation/geneval/evaluate.py --model strangerzone_flux_midjourney_mix2
```
