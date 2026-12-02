# FLUX Retro Pixel LoRA

Apply the Retro Pixel LoRA to FLUX.1-dev on one A100. The archived settings used BF16 with model CPU offload, 512 × 512 pixels, 20 steps and a 256-token T5 limit. Guidance was 3.5 with a CUDA generator. [Adapter](https://huggingface.co/prithivMLmods/Retro-Pixel-Flux-LoRA/tree/fd15150d154c9cf2ab68ce30dca7ee6c05729578) · [Sampling settings](config.json)

```sh
bash tianyi/models/prithiv_flux_retro_pixel/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/prithiv_flux_retro_pixel/bench.png
```

GenEval accepted 79/80 single-object images and 16/20 two-object images in the archived 100-prompt run. Mean category accuracy was **0.89375**. [Evaluation protocol](../../../evaluation/geneval/README.md)

```sh
python3 evaluation/geneval/evaluate.py --model prithiv_flux_retro_pixel
```
