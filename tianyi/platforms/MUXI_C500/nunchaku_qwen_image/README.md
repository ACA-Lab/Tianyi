# Nunchaku Qwen-Image INT4 R32 on MetaX C500

Qwen-Image generates images from text prompts. The C500 backend runs the
original packed INT4 R32 checkpoint with its SVDQuant and AWQ layers and
BF16 encoders and VAE. It uses 50 steps at 1664 × 928 with true CFG 4, a
single-space negative prompt, and a seeded CPU generator.
[INT4 transformer](https://huggingface.co/nunchaku-ai/nunchaku-qwen-image/tree/4d9f4f667ea571ab172e0ee29ac2c27b82a41a6b) ·
[Qwen-Image base](https://huggingface.co/Qwen/Qwen-Image/tree/75e0b4be04f60ec59a75f475837eced720f823b6)

## Inference

Build the [shared C500 image](../../../../dockerfiles/Dockerfile_MUXIC500)
and set `MUXI_RENDER_DEVICE` to your allocated render node. The launcher
downloads the checkpoint and base components on first use.

```sh
bash tianyi/platforms/MUXI_C500/nunchaku_qwen_image/run.sh \
  --prompt 'a photo of a bench' --seed 42 --output /outputs/bench.png
```

## Evaluation

Follow the [GenEval guide](../../../../evaluation/geneval/README.md) to run
the same 100 prompts and CPU seeds on C500.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model nunchaku_qwen_image
```
