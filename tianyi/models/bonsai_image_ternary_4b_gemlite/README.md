# Bonsai Image Ternary 4B · 2-bit GemLite

PrismML’s GPU pipeline executes the packed 2-bit transformer and 4-bit HQQ text encoder in FP16, and decodes with its BF16 VAE. Generation uses one A100, a 1024 × 1024 canvas, four FlowMatch Euler steps, guidance 1 and CPU-seeded initial noise. [Checkpoint](https://huggingface.co/prism-ml/bonsai-image-ternary-4B-gemlite-2bit/tree/bf047aa80569f193d2c4960033af6ba2629988fa) · [Inference source](https://github.com/PrismML-Eng/image-studio/tree/31b02171634c16b5da0eec6aea075e7489d5fb39/backend_gpu)

```sh
bash tianyi/models/bonsai_image_ternary_4b_gemlite/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/bonsai_image_ternary_4b_gemlite/bench.png
```

GenEval accepted 79/80 single-object and 14/20 two-object images, yielding **0.84375** on the first 100 official prompts (seeds 42–141). [Evaluation](../../../evaluation/geneval/README.md)

```sh
python3 evaluation/geneval/evaluate.py --model bonsai_image_ternary_4b_gemlite
```
