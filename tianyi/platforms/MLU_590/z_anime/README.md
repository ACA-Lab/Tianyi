# Z-Anime on MLU590

Z-Anime generates anime-style images from text. This entry uses the author's alternate BF16 Qwen3 text encoder and the original BF16 denoiser and VAE. The archived run used the pipeline's default 1024 × 1024 size, 40 FlowMatch Euler steps and guidance 4. The launcher downloads the pinned Hugging Face files on first use. [Checkpoint](https://huggingface.co/SeeSee21/Z-Anime/tree/0f5fb51464638a2f7328a1d74590281e63e1fde2) · [Generation settings](../../../models/z_anime/config.json)

```bash
bash tianyi/platforms/MLU_590/z_anime/run.sh --prompt 'an anime illustration of a mountain village' --seed 42 --output /outputs/z_anime/village.png
```

The 100-prompt GenEval run scored **0.9125** on MLU590 and **0.950** on A100.

```bash
python3 evaluation/geneval/evaluate_MLU590.py --model z_anime
```
