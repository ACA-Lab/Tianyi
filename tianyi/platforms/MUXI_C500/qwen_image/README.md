# Qwen-Image on MetaX C500

Qwen-Image generates images from text. This launcher loads the original BF16 Diffusers checkpoint on one C500 with sequential CPU offload and renders at 1664 × 928 in 50 steps. The model is downloaded from a fixed Hugging Face revision. [Checkpoint](https://huggingface.co/Qwen/Qwen-Image/tree/75e0b4be04f60ec59a75f475837eced720f823b6)

## Inference

Build the shared image using the [C500 setup](../whitebox_cartoonizer/README.md) and set `MUXI_RENDER_DEVICE` to your card's render node.

```sh
bash tianyi/platforms/MUXI_C500/qwen_image/run.sh \
  --prompt "a photo of a bench" --seed 42 --output /outputs/bench.png
```

## Evaluation

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model qwen_image
```

The [GenEval100 benchmark](../../../../evaluation/geneval/README.md) checks 80 single-object and 20 two-object prompts. The accepted C500 run scored **1.000**.
