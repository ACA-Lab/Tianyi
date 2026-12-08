# BigLoveKlein1 FP8

Generate an image on one A100 with the collection’s `BigLoveKlein1_fp8.safetensors` checkpoint. The archived ComfyUI workflow used 768 × 768 pixels, four Euler steps and guidance 1. The runner merges the four original BF16 Qwen3-8B shards into a temporary 16.4 GB text encoder for ComfyUI. [Transformer](https://huggingface.co/Granddyser/flux-klein-9b-Biglove-Collection/tree/6f20a399ba143d389eb3a84621294d1a1253d18f) · [Text encoder](https://modelscope.cn/models/black-forest-labs/FLUX.2-klein-base-9B/files?Revision=7f8ed8ad7bf5edb595bd778bc91f3fb377134f8e) · [Workflow](workflow.json)

```sh
bash tianyi/models/biglove_klein_1_fp8/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/biglove_klein_1_fp8/bench.png
```

GenEval accepted 80/80 single-object and 20/20 two-object images in the archived 100-prompt run. Mean category accuracy was **1.0**. [GenEval protocol](../../../evaluation/geneval/README.md)

```sh
python3 evaluation/geneval/evaluate.py --model biglove_klein_1_fp8
```
