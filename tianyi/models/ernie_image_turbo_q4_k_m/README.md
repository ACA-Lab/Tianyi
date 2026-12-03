# ERNIE-Image Turbo Q4_K_M

The native prompt enhancer rewrites each caption with temperature 0.6, top-p 0.8, top-k 64 and seed 0. Negative conditioning is zeroed. The denoising seed is supplied separately. The A100 workflow used 1024 × 1024 images, 8 euler steps, the simple schedule and guidance 1. [Checkpoint](https://huggingface.co/unsloth/ERNIE-Image-Turbo-GGUF/tree/a38270280633a5d318a9f51c18ef95eefb07c423) · [Workflow](workflow.json)

```sh
bash tianyi/models/ernie_image_turbo_q4_k_m/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/ernie_image_turbo_q4_k_m/bench.png
```

GenEval accepted 76/80 single-object images and 19/20 two-object images. Mean category accuracy was **0.95**. [GenEval protocol](../../../evaluation/geneval/README.md)

```sh
python3 evaluation/geneval/evaluate.py --model ernie_image_turbo_q4_k_m
```
