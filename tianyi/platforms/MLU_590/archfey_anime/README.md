# Archfey Anime on MLU590

Archfey Anime is a LoRA for anime illustrations on Stable Diffusion XL.
The pipeline runs in FP16 on one MLU590 with the adapter at scale 1.0.
For the initial noise, the MLU adapter approximates the CUDA draw with
Philox and rounds the products in FP32 before converting the result to FP16.

## Inference

Run from the repository root. The first run downloads
[SDXL Base 1.0](https://modelscope.cn/models/AI-ModelScope/stable-diffusion-xl-base-1.0)
from ModelScope and [Archfey Anime](https://huggingface.co/alvdansen/archfey_anime/tree/d0781106c0b245de3527dfe63e73897c4672290b)
from Hugging Face. The [A100 configuration](../../../models/archfey_anime/config.json)
uses 768 × 768, 20 Euler steps, guidance 5 and eta 0.

```bash
bash tianyi/platforms/MLU_590/archfey_anime/run.sh \
    --prompt 'a traveler crossing a stone bridge in autumn' --seed 42 --output /outputs/archfey_anime/bridge.png
```

## Evaluation

```bash
python3 evaluation/geneval/evaluate_MLU590.py --model archfey_anime
```

[GenEval](../../../../evaluation/geneval/README.md) runs 100 prompts with seeds 42–141.
On MLU590 the CPU scorer accepted 73/80 single-object and 10/20 two-object
images. Mean accuracy was **0.70625** on MLU590 and **0.68125** on A100.
