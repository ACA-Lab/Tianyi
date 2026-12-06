# Qwen-Image HeadshotX on MLU590

HeadshotX is a Qwen-Image LoRA for portrait photographs. The runner loads the BF16 base and applies the adapter at scale 1.0. The archived recipe generates 512 × 512 images in 50 steps with seeds on the CPU and no negative prompt. [Base model](https://huggingface.co/Qwen/Qwen-Image/tree/75e0b4be04f60ec59a75f475837eced720f823b6) · [LoRA](https://huggingface.co/prithivMLmods/Qwen-Image-HeadshotX/tree/6b4a5d201b96a4e417fd7791fc66935b4e9fbc42)

## Inference

Run from the repository root with the shared MLU590 image. The first run downloads the base model and adapter from Hugging Face.

```sh
bash tianyi/platforms/MLU_590/qwen_image_headshotx/run.sh \
  --prompt 'a studio headshot with soft light against a gray backdrop' \
  --seed 42 --output /outputs/qwen_image_headshotx/sample.png
```

## Evaluation

GenEval averages the single-object and two-object accuracies over 100 prompts. The archived MLU590 run scored **0.99375**, with 79/80 and 20/20 correct. [GenEval protocol](../../../../evaluation/geneval/README.md)

```sh
python3 evaluation/geneval/evaluate_MLU590.py --model qwen_image_headshotx
```

Images and scores go to `outputs/qwen_image_headshotx/geneval100-mlu590/`.
