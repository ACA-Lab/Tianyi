# Qwen Image Realism on MetaX C500

Qwen Image Realism is a LoRA for generating photorealistic images from text. The C500 launcher uses the A100 inference entry point with the same Quanto INT8 weight quantization. The transformer output projection and VAE use BF16. Each prompt generates one 1024 × 1024 image in 50 steps at true CFG 5. The first run downloads the pinned [base checkpoint](https://huggingface.co/Qwen/Qwen-Image/tree/75e0b4be04f60ec59a75f475837eced720f823b6) and [LoRA](https://huggingface.co/flymy-ai/qwen-image-realism-lora/tree/9b5a5951d4f9c998349000aeb84bc2823fc7975f).

## Inference

Build the shared image using the [C500 setup](../whitebox_cartoonizer/README.md) and set `MUXI_RENDER_DEVICE` to your card's render node.

```sh
bash tianyi/platforms/MUXI_C500/qwen_image_realism/run.sh \
  --prompt "Super Realism photo of a bench in a city park" --seed 42 \
  --output /outputs/bench.png
```

## Evaluation

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model qwen_image_realism
```

[GenEval100](../../../../evaluation/geneval/README.md) uses the same prompts and seeds 42–141 as the A100 evaluation. The accepted C500 run scored **0.975**.
