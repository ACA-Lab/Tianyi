# Qwen-Image-2512 Lightning 4-step on MLU590

This text-to-image pipeline applies LightX2V's BF16 Lightning LoRA to Qwen-Image-2512 at weight 1. The benchmark uses 1328 × 1328 images, four Euler steps, and true CFG 1. The MLU path uses sequential CPU offload and computes the original rotary frequency tables on CPU. [Hugging Face](https://huggingface.co/lightx2v/Qwen-Image-2512-Lightning/tree/a52649c9d0f6e1a248bff13f0df33bb8a2abdb52) · [Configuration](../../../models/qwen_image_2512_lightning_4step/config.json)

```sh
bash tianyi/platforms/MLU_590/qwen_image_2512_lightning_4step/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/qwen_image_2512_lightning_4step/bench.png
```

The 100-prompt GenEval run scored **1.000** on both MLU590 and A100.

```sh
python3 evaluation/geneval/evaluate_MLU590.py --model qwen_image_2512_lightning_4step
```
