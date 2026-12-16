# Z-Image-Turbo training adapter v2 on MLU590

Ostris’s [training adapter v2](https://huggingface.co/ostris/zimage_turbo_training_adapter/tree/654cd1bf8b3589d9442cb1c5e35221879e1af4f3)
lets [Z-Image-Turbo](https://huggingface.co/Tongyi-MAI/Z-Image-Turbo/tree/f332072aa78be7aecdf3ee76d5c247082da564a6)
use a longer denoising schedule with classifier-free guidance. This example loads
the adapter at scale 1.0. The text encoder, transformer and VAE run in BF16 on
MLU590. Idle components move to host memory, and the CPU handles complex rotary
embeddings.

## Inference

Run from the repository root. The first run downloads both checkpoints from
Hugging Face. The [A100 configuration](../../../models/z_image_turbo_training_adapter/config.json)
sets the image size to 512 × 512 and uses 24 steps, guidance 2.5 and a CPU generator.

```bash
bash tianyi/platforms/MLU_590/z_image_turbo_training_adapter/run.sh \
    --prompt 'a photo of a bench' --seed 42 --output /outputs/z_image_turbo_training_adapter/bench.png
```

## Evaluation

```bash
python3 evaluation/geneval/evaluate_MLU590.py --model z_image_turbo_training_adapter
```

[GenEval](../../../../evaluation/geneval/README.md) uses 100 prompts with seeds
42–141. The CPU evaluator counted 79/80 single-object and 18/20 two-object prompts
as correct on both platforms, for a mean accuracy of **0.94375**.
