# Boreal Qwen-Image on MetaX C500

Boreal combines general and portrait LoRAs for text-to-image generation. The C500 launcher uses the A100 configuration with the BF16 base, adapter weights 1.0 and 0.7, 20 sampling steps and true CFG 4 at 512 × 512. The first run downloads the pinned [Qwen-Image base](https://huggingface.co/Qwen/Qwen-Image/tree/75e0b4be04f60ec59a75f475837eced720f823b6) and [Boreal adapters](https://huggingface.co/kudzueye/boreal-qwen-image/tree/4a028722116f0e858791db0642e6e763d8720662).

## Inference

Build the shared image using the [C500 setup](../whitebox_cartoonizer/README.md) and set `MUXI_RENDER_DEVICE` to your card's render node.

```sh
bash tianyi/platforms/MUXI_C500/boreal_qwen_image/run.sh \
  --prompt "a portrait in natural light" --seed 42 --output /outputs/portrait.png
```

## Evaluation

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model boreal_qwen_image
```

[GenEval100](../../../../evaluation/geneval/README.md) uses the same 100 prompts and CPU generator seeds 42–141 as the A100 evaluation. The accepted C500 run scored **0.575**.
