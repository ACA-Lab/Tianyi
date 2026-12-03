# Shakker Labs FLUX.1-dev Union Pro 2.0

The [model release](https://huggingface.co/Shakker-Labs/FLUX.1-dev-ControlNet-Union-Pro-2.0/tree/5d700aaad96c5ddcdf8a38ef9b22a82aac2c38e5) supplies both the weights and the Canny image. The single-A100 run used 512 × 768 output, BF16 model CPU offload, 30 steps, guidance 3.5, and a seeded CUDA generator. [Generation settings](config.json)

```bash
bash tianyi/models/shakker_flux_union_pro_2/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/bench.png
```

```bash
python3 evaluation/geneval/evaluate.py --model shakker_flux_union_pro_2
```

The archived run reused the same author Canny image for all 100 prompts. GenEval accepted 6/80 single-object images and 0/20 two-object images, for a category mean of **0.0375**.
