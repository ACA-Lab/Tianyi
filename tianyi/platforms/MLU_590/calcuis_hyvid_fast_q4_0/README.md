# Calcuis HyVid Fast Q4_0 on MLU590

[Calcuis HyVid](https://huggingface.co/calcuis/hyvid) pairs a Q4_0 Fast HunyuanVideo transformer with a LoRA at strength 1. The [A100 workflow](../../../models/calcuis_hyvid_fast_q4_0/workflow.json) generates 73 frames at 512 × 512 using 20 Euler steps and guidance 6. The VAE decodes overlapping tiles. ComfyUI saves a WebP animation, which the runner converts to H.264 at 24 fps.

## Inference

The first run downloads the five files listed in [config.json](../../../models/calcuis_hyvid_fast_q4_0/config.json) from Hugging Face.

```bash
bash tianyi/platforms/MLU_590/calcuis_hyvid_fast_q4_0/run.sh --prompt 'a person swimming in ocean' --seed 42 --output /outputs/calcuis_hyvid_fast_q4_0/sample.mp4
```

## Evaluation

[VBench](../../../../evaluation/vbench_t2v/README.md) generates 15 videos from the same prompts and seeds as A100. The mean across 16 dimensions was **0.648553** on MLU590 and **0.662052** on A100.

```bash
python3 evaluation/vbench_t2v/evaluate_MLU590.py --model calcuis_hyvid_fast_q4_0
```
