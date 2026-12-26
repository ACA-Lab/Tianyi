# OctaFuzz on MLU590

OctaFuzz is a merged Stable Diffusion 1.5 checkpoint for text-to-image
generation. Its text encoder, UNet and VAE all run in FP16.

## Inference

Run from the repository root. The first run fetches
[`OctaFuzz.safetensors`](https://huggingface.co/Lucetepolis/OctaFuzz/tree/401f79c15a08c7b33dddfb067ff94efdcac12ef3)
from Hugging Face and the SD 1.5 configuration from ModelScope.
The [A100 settings](../../../models/octafuzz/config.json) use 50 DDIM steps,
guidance 7.5 and a CPU generator at 512 × 512.

```bash
bash tianyi/platforms/MLU_590/octafuzz/run.sh \
    --prompt 'a photo of a bench' --seed 42 --output /outputs/octafuzz/bench.png
```

## Evaluation

```bash
python3 evaluation/geneval/evaluate_MLU590.py --model octafuzz
```

[GenEval](../../../../evaluation/geneval/README.md) generates 100 images with seeds
42–141. The CPU evaluator averages the accuracies for 80 single-object and
20 two-object prompts. MLU590 scored **0.675** and A100 scored **0.64375**.
