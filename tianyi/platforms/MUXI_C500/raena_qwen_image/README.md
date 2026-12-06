# Raena Qwen-Image on MetaX C500

Raena is a text-to-image LoRA for Qwen-Image. The C500 launcher uses the A100 inference configuration with the BF16 base, adapter weight 1, 20 sampling steps and true CFG 4 at 512 × 512. The first run downloads the pinned [Qwen-Image base](https://huggingface.co/Qwen/Qwen-Image/tree/75e0b4be04f60ec59a75f475837eced720f823b6) and [Raena adapter](https://huggingface.co/Raelina/Raena-Qwen-Image/tree/77225b21fcf208d88ab47254361c754947d7c637).

## Inference

Build the shared image using the [C500 setup](../whitebox_cartoonizer/README.md) and set `MUXI_RENDER_DEVICE` to your card's render node.

```sh
bash tianyi/platforms/MUXI_C500/raena_qwen_image/run.sh \
  --prompt "a photo of a bench" --seed 42 --output /outputs/bench.png
```

## Evaluation

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model raena_qwen_image
```

[GenEval100](../../../../evaluation/geneval/README.md) uses the same 100 prompts and CPU generator seeds 42–141 as the A100 evaluation. The accepted C500 run scored **0.96875**.
