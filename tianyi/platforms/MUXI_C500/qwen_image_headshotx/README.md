# Qwen Image HeadshotX on MetaX C500

HeadshotX generates close-up portraits from text using a LoRA for Qwen-Image. The C500 launcher uses the A100 inference configuration with the BF16 base, adapter weight 1, 20 sampling steps and true CFG 4 at 512 × 512. The first run downloads the pinned [Qwen-Image base](https://huggingface.co/Qwen/Qwen-Image/tree/75e0b4be04f60ec59a75f475837eced720f823b6) and [HeadshotX adapter](https://huggingface.co/prithivMLmods/Qwen-Image-HeadshotX/tree/6b4a5d201b96a4e417fd7791fc66935b4e9fbc42).

## Inference

Build the shared image using the [C500 setup](../whitebox_cartoonizer/README.md) and set `MUXI_RENDER_DEVICE` to your card's render node.

```sh
bash tianyi/platforms/MUXI_C500/qwen_image_headshotx/run.sh \
  --prompt "a headshot in soft window light" --seed 42 --output /outputs/headshot.png
```

## Evaluation

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model qwen_image_headshotx
```

[GenEval100](../../../../evaluation/geneval/README.md) uses the same 100 prompts and CPU generator seeds 42–141 as the A100 evaluation. The accepted C500 run scored **0.99375**.
