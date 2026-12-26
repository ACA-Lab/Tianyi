# Tencent SRPO on MLU590

[SRPO](https://huggingface.co/tencent/SRPO/tree/1fb5c8025b3b7627323571e38c93e2bbba597432) replaces the FLUX.1-dev denoiser with Tencent's reward-optimized transformer. The entry loads the full transformer into BF16 and uses model CPU offload and tiled VAE decoding. It shares the A100 settings of 1024 × 1024 output, 50 steps, guidance 3.5 and CPU-seeded initial noise.

## Inference

```sh
bash tianyi/platforms/MLU_590/tencent_srpo/run.sh --prompt 'A photo of a bench' --seed 42 --output /outputs/bench.png
```

## Evaluation

```sh
python3 evaluation/geneval/evaluate_MLU590.py --model tencent_srpo
```

GenEval generates one image for each of the first 100 prompts with seeds 42–141.
