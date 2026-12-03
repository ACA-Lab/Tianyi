# FLUX Coloring Book LoRA

Apply the Coloring Book LoRA to FLUX.1-dev on one A100. The archived settings used BF16 with model CPU offload, 512 × 512 pixels, 20 steps and a 256-token T5 limit. Guidance was 3.5 with a CUDA generator. [Adapter](https://huggingface.co/prithivMLmods/Coloring-Book-Flux-LoRA/tree/e2b797d774121d1d8c78873c6668dd5c45194e7c) · [Sampling settings](config.json)

```sh
bash tianyi/models/prithiv_flux_coloring_book/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/prithiv_flux_coloring_book/bench.png
```

GenEval accepted 78/80 single-object images and 18/20 two-object images in the archived 100-prompt run. Mean category accuracy was **0.9375**. [Evaluation protocol](../../../evaluation/geneval/README.md)

```sh
python3 evaluation/geneval/evaluate.py --model prithiv_flux_coloring_book
```
