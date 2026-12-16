# FLUX 80s Cyberpunk on MLU590

The [FLUX 80s Cyberpunk LoRA](https://huggingface.co/fofr/flux-80s-cyberpunk/tree/6dbd03d40f8bb045a77cbc4238e269b7c89490c2) adds an illustrated 1980s cyberpunk look to FLUX.1-dev images. Both platforms use the [same sampling settings](../../../models/fofr_flux_80s_cyberpunk/config.json) of 20 steps, guidance 3.5 and 512 × 512 pixels.

## Inference

The first run downloads FLUX.1-dev from ModelScope and the LoRA from Hugging Face. The model runs in BF16 on the MLU with inactive components in host memory. A CPU Philox implementation approximates the CUDA generator's initial noise.

```sh
bash tianyi/platforms/MLU_590/fofr_flux_80s_cyberpunk/run.sh \
    --prompt 'a photo of a bench' --seed 42 --output /outputs/bench.png
```

## Evaluation

[GenEval](../../../../evaluation/geneval/README.md) scores 100 images on the CPU with seeds 42–141. Both platforms passed 79 of 80 single-object prompts and 12 of 20 two-object prompts. The mean over the two categories was **0.79375** on both.

```sh
python3 evaluation/geneval/evaluate_MLU590.py --model fofr_flux_80s_cyberpunk
```
