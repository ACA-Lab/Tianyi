# DrBaph Z-Image-Turbo FP8

Generate 512 × 512 images on one A100 with ComfyUI 0.18.5, 50 Euler steps and the simple schedule. The graph loads the E4M3FN transformer, Qwen3-4B text encoder and Z-Image VAE. The sampler uses CFG 7.5 with zeroed negative conditioning. [Checkpoint](https://huggingface.co/drbaph/Z-Image-Turbo-FP8/tree/935d8c79249cdf6053daa13c37bf8246e0f7d8f6) · [Workflow](workflow.json)

```sh
bash tianyi/models/drbaph_z_image_turbo_fp8/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/drbaph_z_image_turbo_fp8/bench.png
```

GenEval accepted 73/80 single-object images and 14/20 two-object images across 100 prompts. Mean category accuracy was **0.80625**. [GenEval protocol](../../../evaluation/geneval/README.md)

```sh
python3 evaluation/geneval/evaluate.py --model drbaph_z_image_turbo_fp8
```
