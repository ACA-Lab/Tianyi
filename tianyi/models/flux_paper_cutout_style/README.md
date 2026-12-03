# FLUX Paper Cutout Style

Generate images on one A100 in BF16 with model CPU offload. The archived settings used 512 × 512 pixels, 20 steps, guidance 3.5 and a CUDA generator. Three independent A100 workers split the 100 prompts. Each image used one GPU and the unmodified prompt without the style trigger. [Weights](https://huggingface.co/Norod78/Flux_1_Dev_LoRA_Paper-Cutout-Style/tree/5cdd7ac47ad1b99f705ac2a03a39d480d34abb5d) · [Sampling settings](config.json)

```sh
bash tianyi/models/flux_paper_cutout_style/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/flux_paper_cutout_style/bench.png
```

GenEval accepted 79/80 single-object and 13/20 two-object images in the archived 100-prompt run. Mean category accuracy was **0.81875**. [GenEval protocol](../../../evaluation/geneval/README.md)

```sh
python3 evaluation/geneval/evaluate.py --model flux_paper_cutout_style
```
