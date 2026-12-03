# Bonsai Image Binary 4B · 1-bit GemLite

PrismML’s GPU pipeline executes the packed 1-bit transformer and 4-bit HQQ text encoder in FP16, and decodes with its BF16 VAE. Generation uses one A100, a 1024 × 1024 canvas, four FlowMatch Euler steps, guidance 1 and CPU-seeded initial noise. [Checkpoint](https://huggingface.co/prism-ml/bonsai-image-binary-4B-gemlite-1bit/tree/121529b06562ff8c5b75aa34c54c371d2655929b) · [Inference source](https://github.com/PrismML-Eng/image-studio/tree/31b02171634c16b5da0eec6aea075e7489d5fb39/backend_gpu)

The publisher also provides this binary model in MLX format. Its archived A100 run (M001565) used this same CUDA companion and produced 100 byte-identical PNGs. [MLX model card](https://huggingface.co/prism-ml/bonsai-image-binary-4B-mlx-1bit/tree/d1b3ac11a7f1ba61d84b277339daeeed4a98e0e2)

```sh
bash tianyi/models/bonsai_image_binary_4b_gemlite/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/bonsai_image_binary_4b_gemlite/bench.png
```

GenEval accepted 80/80 single-object and 14/20 two-object images, yielding **0.85** on the first 100 official prompts (seeds 42–141). [Evaluation](../../../evaluation/geneval/README.md)

```sh
python3 evaluation/geneval/evaluate.py --model bonsai_image_binary_4b_gemlite
```
