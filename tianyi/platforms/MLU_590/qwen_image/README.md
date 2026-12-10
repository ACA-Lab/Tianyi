# Qwen-Image on MLU590

Qwen-Image is a text-to-image model. This entry generates 1664 × 928 images in 50 FlowMatch Euler steps with true CFG 4. The BF16 weights stay in host memory between layers, and the MLU runs the active layers. The first run downloads the same pinned snapshot and uses the same sampling settings as the A100 entry. [Hugging Face](https://huggingface.co/Qwen/Qwen-Image/tree/75e0b4be04f60ec59a75f475837eced720f823b6) · [Generation settings](../../../models/qwen_image/config.json)

```bash
bash tianyi/platforms/MLU_590/qwen_image/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/qwen_image/bench.png
```

The 100-prompt GenEval run scored **0.99375** on MLU590 and **0.975** on A100.

```bash
python3 evaluation/geneval/evaluate_MLU590.py --model qwen_image
```
