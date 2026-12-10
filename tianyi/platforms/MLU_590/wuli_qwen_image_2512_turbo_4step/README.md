# Wuli Qwen-Image-2512 Turbo 4-step on MLU590

Wuli's Turbo V3.0 LoRA generates 1328 × 1328 images with four denoising steps. The runner downloads Qwen-Image-2512 from ModelScope and the pinned BF16 LoRA from Hugging Face. It applies the LoRA at weight 1.0 and retains the CPU-seeded noise and sequential offload used in the benchmark. [Model weights](https://huggingface.co/Wuli-art/Qwen-Image-2512-Turbo-LoRA/tree/5f56f05d8c57093e1f2d27826bc9a6c8b16869f7)

## Inference

```sh
bash tianyi/platforms/MLU_590/wuli_qwen_image_2512_turbo_4step/run.sh --prompt 'A yellow bicycle beside a blue door' --seed 42 --output /outputs/wuli.png
```

## Evaluation

```sh
python3 evaluation/geneval/evaluate_MLU590.py --model wuli_qwen_image_2512_turbo_4step
```

The evaluator generates one image for each of the first 100 GenEval prompts.
