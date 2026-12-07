# Unsloth Qwen-Image-2512 Q4_K_M on MLU590

[Qwen-Image-2512 Q4_K_M](https://huggingface.co/unsloth/Qwen-Image-2512-GGUF/tree/1626d7531f84b4d2ea1cd6d2e69f41ec027dd354) is a quantized text-to-image model. It uses the scaled FP8 Qwen 2.5 VL text encoder and the Qwen-Image VAE. The shared ComfyUI graph generates 1664 × 928 images with 50 Euler steps, the simple schedule, shift 3.1 and CFG 4.

## Inference

Run from the repository root. The launcher downloads the pinned GGUF, text encoder and VAE.

```bash
tianyi/platforms/MLU_590/unsloth_qwen_image_2512_q4_k_m/run.sh \
    --prompt 'A photo of a bench.' --seed 42 --output /outputs/bench.png
```

## Evaluation

```bash
python3 evaluation/geneval/evaluate_MLU590.py --model unsloth_qwen_image_2512_q4_k_m
```

Both platforms scored 0.95 on the same 100 GenEval prompts in the archived runs.
