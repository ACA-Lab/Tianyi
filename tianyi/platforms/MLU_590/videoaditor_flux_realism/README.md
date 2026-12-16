# VideoAditor FLUX Realism on MLU590

The [VideoAditor FLUX Realism LoRA](https://huggingface.co/VideoAditor/Flux-Lora-Realism/tree/50072ae210ff40b5763517864be0bcc9aeeb5f46) adds photographic detail to FLUX.1-dev images. Both platforms use the [same sampling settings](../../../models/videoaditor_flux_realism/config.json) of 2 steps, guidance 3.5 and 512 × 512 pixels.

## Inference

The first run downloads FLUX.1-dev from ModelScope and the LoRA from Hugging Face. The model runs in BF16 on the MLU with inactive components in host memory. A CPU Philox implementation approximates the CUDA generator's initial noise.

```sh
bash tianyi/platforms/MLU_590/videoaditor_flux_realism/run.sh \
    --prompt 'a photo of a bench' --seed 42 --output /outputs/bench.png
```

## Evaluation

[GenEval](../../../../evaluation/geneval/README.md) scores 100 images on the CPU with seeds 42–141. With the two-step schedule, MLU590 passed 27 of 80 single-object prompts and A100 passed 26. Neither passed a two-object prompt. The category means were **0.16875** and **0.1625**, respectively.

```sh
python3 evaluation/geneval/evaluate_MLU590.py --model videoaditor_flux_realism
```
