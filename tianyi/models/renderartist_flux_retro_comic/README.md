# FLUX Retro Comic LoRA

Apply the Retro Comic LoRA to FLUX.1-dev on one A100. The archived settings used BF16 with model CPU offload, 512 × 512 pixels, 20 steps and a 256-token T5 limit. Guidance was 3.5 with a CUDA generator. [Adapter](https://huggingface.co/renderartist/retrocomicflux/tree/46f73222df6c97c9f56c3bef42a11979ba5d5aeb) · [Sampling settings](config.json)

```sh
bash tianyi/models/renderartist_flux_retro_comic/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/renderartist_flux_retro_comic/bench.png
```

GenEval accepted 79/80 single-object images and 18/20 two-object images in the archived 100-prompt run. Mean category accuracy was **0.94375**. [Evaluation protocol](../../../evaluation/geneval/README.md)

```sh
python3 evaluation/geneval/evaluate.py --model renderartist_flux_retro_comic
```
