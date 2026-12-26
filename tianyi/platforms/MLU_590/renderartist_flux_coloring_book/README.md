# FLUX Coloring Book on MLU590

[RenderArtist's LoRA](https://huggingface.co/renderartist/coloringbookflux/tree/88f377e5c690ebd28391b1253b25f5268fa939dd) turns FLUX.1-dev prompts into coloring book illustrations. The [A100 configuration](../../../models/renderartist_flux_coloring_book/config.json) uses 20 steps, guidance 3.5 and a 256-token T5 limit at 512 × 512.

## Inference

The first run downloads FLUX.1-dev from ModelScope and the LoRA from Hugging Face. The MLU runs the model in BF16 with inactive components in host memory. The CPU uses Philox to approximate the initial CUDA noise.

```sh
bash tianyi/platforms/MLU_590/renderartist_flux_coloring_book/run.sh \
    --prompt 'a photo of a bench' --seed 42 --output /outputs/bench.png
```

## Evaluation

[GenEval](../../../../evaluation/geneval/README.md) scores 100 images on the CPU using seeds 42–141. Both platforms passed 79 single-object prompts. MLU590 passed 17 two-object prompts and A100 passed 16, giving category means of **0.91875** and **0.89375**.

```sh
python3 evaluation/geneval/evaluate_MLU590.py --model renderartist_flux_coloring_book
```
