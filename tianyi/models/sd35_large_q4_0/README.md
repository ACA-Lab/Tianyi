# Stable Diffusion 3.5 Large Q4_0

Generate 1024 × 1024 images on two A100 GPUs with the denoiser on the first GPU and text encoders on the second. The archived workflow used the city96 checkpoint with CLIP-L, CLIP-G, T5-XXL FP16 and the SD3.5 VAE. It sampled at 28 euler steps, CFG 4.5 and shift 3 on the simple schedule. [Checkpoint](https://huggingface.co/city96/stable-diffusion-3.5-large-gguf/tree/a2f64f3850d78119dbdae7fb81466fb1e2d8e8bd) · [Workflow](workflow.json)

```sh
bash tianyi/models/sd35_large_q4_0/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/sd35_large_q4_0/bench.png
```

GenEval accepted 80/80 single-object images and 19/20 two-object images across 100 prompts. Mean category accuracy was **0.975**. [GenEval protocol](../../../evaluation/geneval/README.md)

```sh
python3 evaluation/geneval/evaluate.py --model sd35_large_q4_0
```
