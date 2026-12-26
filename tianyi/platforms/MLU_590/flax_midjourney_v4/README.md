# Flax Midjourney v4 Diffusion on MLU590

This text-to-image model uses the original FP32 Flax weights. The launcher maps those weights to Torch layers for MLU inference and keeps the original JAX random generator and PNDM scheduler on CPU. It generates 512 × 512 images with 50 steps and guidance 7.5. [Hugging Face](https://huggingface.co/flax/midjourney-v4-diffusion/tree/abd6b3fc366afcb7341dabe0073dd728f59e4c24) · [Configuration](../../../models/flax_midjourney_v4/config.json)

```sh
bash tianyi/platforms/MLU_590/flax_midjourney_v4/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/flax_midjourney_v4/bench.png
```

The 100-prompt GenEval run scored **0.70625** on both MLU590 and A100.

```sh
python3 evaluation/geneval/evaluate_MLU590.py --model flax_midjourney_v4
```
