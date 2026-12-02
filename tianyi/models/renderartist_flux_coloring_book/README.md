# FLUX Coloring Book LoRA

Apply the Coloring Book LoRA to FLUX.1-dev on one A100. The archived settings used BF16 with model CPU offload, 512 × 512 pixels, 20 steps and a 256-token T5 limit. Guidance was 3.5 with a CUDA generator. [Adapter](https://huggingface.co/renderartist/coloringbookflux/tree/88f377e5c690ebd28391b1253b25f5268fa939dd) · [Sampling settings](config.json)

```sh
bash tianyi/models/renderartist_flux_coloring_book/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/renderartist_flux_coloring_book/bench.png
```

GenEval accepted 79/80 single-object images and 16/20 two-object images in the archived 100-prompt run. Mean category accuracy was **0.89375**. [Evaluation protocol](../../../evaluation/geneval/README.md)

```sh
python3 evaluation/geneval/evaluate.py --model renderartist_flux_coloring_book
```
