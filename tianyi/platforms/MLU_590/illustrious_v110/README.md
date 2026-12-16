# Illustrious v1.1.0 on MLU590

[Illustrious v1.1.0](https://huggingface.co/calcuis/illustrious/tree/869ad890d195b199a875a3db8951705ae61cb69e) generates illustrations from text. The adapter runs the [A100 ComfyUI workflow](../../../models/illustrious_v110/workflow.json) at 768 × 768 with 30 Euler steps, the normal schedule and CFG 6. It adjusts FP16 rounding in the UNet convolutions, normalization layers and GELU.

## Inference

The launcher downloads `illustrious_v110.safetensors` from Hugging Face. ComfyUI draws the initial noise on the CPU, then runs CLIP and the UNet in FP16 and decodes the image in BF16 on one MLU590.

```sh
bash tianyi/platforms/MLU_590/illustrious_v110/run.sh \
    --prompt 'a red fox beside a mountain lake, anime illustration' \
    --seed 42 --output /outputs/illustrious_v110/fox.png
```

## Evaluation

[GenEval](../../../../evaluation/geneval/README.md) uses the first 100 prompts and seeds 42–141. The CPU scorer counted 68/80 single-object and 8/20 two-object matches. Mean category accuracy was **0.625** on MLU590 and **0.600** on A100.

```sh
python3 evaluation/geneval/evaluate_MLU590.py --model illustrious_v110
```
