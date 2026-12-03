# Stable Diffusion 3.5 Medium Q4_K_M

Generate 1024 × 1024 images on one A100. The archived workflow used the city96 checkpoint with CLIP-L, CLIP-G, T5-XXL FP16 and the SD3.5 VAE. It sampled at 28 euler steps, CFG 4.5 and shift 3 on the simple schedule. [Checkpoint](https://huggingface.co/city96/stable-diffusion-3.5-medium-gguf/tree/5aeb282c48bfe54f6557062640f65684811536c8) · [Workflow](workflow.json)

```sh
bash tianyi/models/sd35_medium_q4_k_m/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/sd35_medium_q4_k_m/bench.png
```

GenEval accepted 79/80 single-object images and 15/20 two-object images across 100 prompts. Mean category accuracy was **0.86875**. [GenEval protocol](../../../evaluation/geneval/README.md)

```sh
python3 evaluation/geneval/evaluate.py --model sd35_medium_q4_k_m
```
