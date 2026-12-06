# Bonsai Image Ternary 4B · 2-bit MLX

The packed 2-bit transformer, 4-bit text encoder and full VAE run on one A100 with MLX CUDA. Inference uses a 1024 × 1024 canvas, four FlowMatch Euler steps and guidance 1. [Checkpoint](https://huggingface.co/prism-ml/bonsai-image-ternary-4B-mlx-2bit/tree/2c24c81b934a658ba5590cf39088ba929985b4a8) · [Inference source](https://github.com/PrismML-Eng/image-studio/tree/31b02171634c16b5da0eec6aea075e7489d5fb39/backend)

```sh
bash tianyi/models/bonsai_image_ternary_4b_mlx/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/bonsai.png
```

The archived A100 run scored **0.925** on the first 100 official GenEval prompts (seeds 42–141), with 80/80 single-object and 17/20 two-object images accepted. A matched reference baseline is pending. [Evaluation](../../../evaluation/geneval/README.md)

```sh
python3 evaluation/geneval/evaluate.py --model bonsai_image_ternary_4b_mlx
```
