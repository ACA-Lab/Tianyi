# Ideogram 4 Arcane Style LoRA on MLU590

[DeverStyle's Arcane adapter](https://huggingface.co/DeverStyle/Ideogram-4.0-Loras/tree/54c5d62741ff58faa0a2e6b107c6a71ff272d617) changes the illustration style of [Ideogram 4 FP8](https://huggingface.co/ideogram-ai/ideogram-4-fp8). It updates 204 linear layers in the positive prompt branch. The [A100 configuration](../../../models/ideogram_4_arcane_lora/config.json) uses 12 steps and guidance 7 at 512 × 512.

## Inference

Prepare the [shared noise tables](../chronoedit_14b/README.md#inference) once. The first run downloads the base model and LoRA from Hugging Face. The loader expands FP8 weights to BF16 in host memory before moving the networks to the MLU.

```sh
bash tianyi/platforms/MLU_590/ideogram_4_arcane_lora/run.sh \
    --prompt 'A stone bridge above a river at sunset' --seed 42 --output /outputs/bridge.png
```

## Evaluation

[GenEval](../../../../evaluation/geneval/README.md) generates 100 images on the MLU with seeds 42–141 and scores them on the CPU. The mean across both categories was **0.1125** on each platform.

```sh
python3 evaluation/geneval/evaluate_MLU590.py --model ideogram_4_arcane_lora
```
