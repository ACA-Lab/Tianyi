# Raena Qwen-Image

Raena is a Qwen-Image LoRA for anime-style generation. The A100 entry uses the author's GGUF workflow with the Q4_K_M model and text encoder, plus the eight-step Lightning LoRA. It renders 1024 × 1408 with Euler, the `bong_tangent` scheduler and CFG 1. [Author's example](https://cdn-uploads.huggingface.co/production/uploads/64b24543eec33e27dc9a6eca/mFduWl-5lO2fBbrzfgNNd.png) · [Raena model](https://huggingface.co/Raelina/Raena-Qwen-Image)

## Inference

Run from the repository root with the [A100 image](../../../dockerfiles/README.md). The launcher downloads the five files listed in [config.json](config.json) from Hugging Face.

```sh
bash tianyi/models/raena_qwen_image/run.sh \
    --prompt 'Anime illustration of a girl in a blue kimono at night' --seed 42 --output /outputs/raena.png
```

## Evaluation

[GenEval](../../../evaluation/geneval/README.md) uses the first 100 prompts and seeds 42–141. Each prompt replaces the text in node 7 of the [workflow](workflow.json).

```sh
python3 evaluation/geneval/evaluate.py --model raena_qwen_image
```
