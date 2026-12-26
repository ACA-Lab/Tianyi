# FLUX Coloring Book LoRA on MLU590

This adapter adds black outlines suitable for coloring pages with FLUX.1-dev. The runner adds the `Coloring Book, ` prefix.
It runs in BF16 at 1024 × 1024 with 28 FlowMatch Euler steps and guidance 3.5.
[Model card](https://huggingface.co/prithivMLmods/Coloring-Book-Flux-LoRA/tree/e2b797d774121d1d8c78873c6668dd5c45194e7c)

```bash
bash tianyi/platforms/MLU_590/prithiv_flux_coloring_book/run.sh \
    --prompt 'a lighthouse on a cliff' --seed 42 --output /outputs/sample.png
```

GenEval uses the first 100 prompts with the model trigger and CPU seeds 42–141.

```bash
python3 evaluation/geneval/evaluate_MLU590.py --model prithiv_flux_coloring_book
```
