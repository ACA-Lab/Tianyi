# Raena Qwen-Image on MetaX C500

[Raena](https://huggingface.co/Raelina/Raena-Qwen-Image) is a LoRA for
anime-style illustrations. The [workflow](workflow.json) combines Raena
and the eight-step Lightning LoRA with a Q4_K_M model and text encoder.
It uses Euler sampling with the `bong_tangent` scheduler and CFG 1.

## Inference

Build the [shared C500 image](../README.md#setup) and set
`MUXI_RENDER_DEVICE` to the card's render node. The first run downloads
the five files listed in [config.json](config.json) from Hugging Face.

```sh
bash tianyi/platforms/MUXI_C500/raena_qwen_image/run.sh \
    --prompt "a red bicycle under a cherry tree" --seed 42 --output /outputs/raena.png
```

## Evaluation

[GenEval](../../../../evaluation/geneval/README.md) generates one
1024 × 1408 image per prompt using the first 100 prompts and seeds 42–141.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model raena_qwen_image
```
