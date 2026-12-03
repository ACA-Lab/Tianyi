# T5B Z-Image-Turbo FP8

Generate 512 × 512 images on one A100 with ComfyUI 0.18.5, 50 Euler steps and the simple schedule. The graph loads the E4M3FN transformer, Qwen3-4B encoder and Z-Image VAE. The sampler uses CFG 7.5 with zeroed negative conditioning. [Checkpoint](https://huggingface.co/T5B/Z-Image-Turbo-FP8/tree/e523072dbf1bcc797fcd1908d331a4905e278ab8) · [Workflow](workflow.json)

```sh
bash tianyi/models/t5b_z_image_turbo_fp8/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/t5b_z_image_turbo_fp8/bench.png
```

GenEval accepted 73/80 single-object images and 14/20 two-object images across 100 prompts. Mean category accuracy was **0.80625**. [GenEval protocol](../../../evaluation/geneval/README.md)

```sh
python3 evaluation/geneval/evaluate.py --model t5b_z_image_turbo_fp8
```
