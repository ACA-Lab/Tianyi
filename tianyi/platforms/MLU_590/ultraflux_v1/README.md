# UltraFlux-v1 on MLU590

[UltraFlux-v1](https://huggingface.co/Owen777/UltraFlux-v1/tree/ca451fff6c7d6a8f51bf682a81ff3640fdd5117b) extends FLUX with a partitioned denoiser and tiled autoencoder for high-resolution images. This entry uses the authors' transformer and VAE. It shares the A100 settings of 1024 × 1024 output, 50 steps, guidance 4.0 and a seeded CPU noise generator. The BF16 model runs on the MLU with model CPU offload between stages.

## Inference

```sh
bash tianyi/platforms/MLU_590/ultraflux_v1/run.sh --prompt 'A photo of a bench' --seed 42 --output /outputs/bench.png
```

## Evaluation

```sh
python3 evaluation/geneval/evaluate_MLU590.py --model ultraflux_v1
```

GenEval generates one image for each of the first 100 prompts with seeds 42–141.
