# Wuli Qwen-Image-2512 Turbo 2-step on MLU590

Wuli's Turbo V1.0 LoRA generates 1328 × 1328 images with two denoising steps. The runner downloads Qwen-Image-2512 from ModelScope and the pinned BF16 LoRA from Hugging Face. It applies the LoRA at weight 1.0 and uses CPU-seeded noise and sequential offload. [Model weights](https://huggingface.co/Wuli-art/Qwen-Image-2512-Turbo-LoRA-2-Steps/tree/85afdc701a730b8866d9aa7c7a2eb5bf019b8c00)

## Inference

```sh
bash tianyi/platforms/MLU_590/wuli_qwen_image_2512_turbo_2step/run.sh --prompt 'A yellow bicycle beside a blue door' --seed 42 --output /outputs/wuli-2step.png
```

## Evaluation

```sh
python3 evaluation/geneval/evaluate_MLU590.py --model wuli_qwen_image_2512_turbo_2step
```

The evaluator generates one image for each of the first 100 GenEval prompts.
