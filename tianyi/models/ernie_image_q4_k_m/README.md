# ERNIE-Image Q4_K_M

The native prompt enhancer rewrites each caption with its own temperature 0.6, top-p 0.8, top-k 64 and seed 0. The denoiser receives that text and an empty negative prompt. The A100 workflow used 1024 × 1024 images, 50 euler steps, the simple schedule and guidance 4. [Checkpoint](https://huggingface.co/unsloth/ERNIE-Image-GGUF/tree/7b6dfaae7389b463d7fb4669e33c560d36ad108c) · [Workflow](workflow.json)

```sh
bash tianyi/models/ernie_image_q4_k_m/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/ernie_image_q4_k_m/bench.png
```

GenEval accepted 79/80 single-object images and 16/20 two-object images. Mean category accuracy was **0.89375**. [GenEval protocol](../../../evaluation/geneval/README.md)

```sh
python3 evaluation/geneval/evaluate.py --model ernie_image_q4_k_m
```
