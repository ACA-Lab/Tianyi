# SDXL Little Tinies on MLU590

Little Tinies is a text-to-image LoRA for Stable Diffusion XL 1.0. The shared MLU590 image downloads the pinned base checkpoint and adapter from Hugging Face. Both platforms use FP16, LoRA weight 1, and 20 Euler steps with guidance 5 at 768 × 768. [Checkpoint and settings](../../../models/sdxl_little_tinies/config.json)

```sh
bash tianyi/platforms/MLU_590/sdxl_little_tinies/run.sh \
    --prompt 'a photo of a bench' --seed 42 --output /outputs/sdxl_little_tinies/bench.png
```

On the 100-prompt GenEval subset, MLU590 scored **0.81875** and A100 scored **0.80625**. [GenEval protocol](../../../../evaluation/geneval/README.md)

```sh
python3 evaluation/geneval/evaluate_MLU590.py --model sdxl_little_tinies
```
