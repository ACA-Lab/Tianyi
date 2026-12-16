# Ideogram 4 Unconditional LoRA on MLU590

[Ostris's rank-16 adapter](https://huggingface.co/ostris/ideogram_4_unconditional_lora/tree/f56068df89a06d6ab4668cd39f1aab45dcb300b6) changes the negative guidance pass of [Ideogram 4 FP8](https://huggingface.co/ideogram-ai/ideogram-4-fp8). The [shared loader](../../../models/ideogram_4_unconditional_lora/infer.py) copies the positive transformer's weights to the negative branch, then applies the LoRA only to that copy.

## Inference

Prepare the [shared noise tables](../chronoedit_14b/README.md#inference) once. The first run downloads the model and LoRA from Hugging Face. Both platforms use [50 steps and guidance 7.5](../../../models/ideogram_4_unconditional_lora/config.json) at 512 × 512. The networks run in BF16 on the MLU.

```sh
bash tianyi/platforms/MLU_590/ideogram_4_unconditional_lora/run.sh \
    --prompt 'A red bicycle against a brick wall' --seed 42 --output /outputs/bicycle.png
```

## Evaluation

[GenEval](../../../../evaluation/geneval/README.md) scores 100 images on the CPU. With seeds 42–141, the mean across the two categories was **0.33125** on MLU590 and **0.3375** on A100.

```sh
python3 evaluation/geneval/evaluate_MLU590.py --model ideogram_4_unconditional_lora
```
