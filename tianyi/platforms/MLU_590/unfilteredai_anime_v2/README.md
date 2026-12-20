# UnfilteredAI Anime v2 on MLU590

[UnfilteredAI Anime v2](https://huggingface.co/UnfilteredAI/NSFW-GEN-ANIME-v2/tree/747da7b12ef4799518fcd1fb47940803d02f73ee) is the second release of UnfilteredAI’s anime-style SDXL checkpoint. The launcher downloads the weights from Hugging Face on first use.

## Inference

Run from the repository root. The pipeline loads FP16 weights and follows the VAE’s built-in precision settings for decoding.

```bash
bash tianyi/platforms/MLU_590/unfilteredai_anime_v2/run.sh \
    --prompt 'a photo of a bench' --seed 42 --output /outputs/unfilteredai_anime_v2/bench.png
```

## GenEval

The [settings](../../../models/unfilteredai_anime_v2/config.json) match the A100 benchmark at 512 × 512 with 50 Euler ancestral steps, guidance 7.5 and CPU seeds 42–141. The evaluator generates 100 images on MLU590 and scores them on CPU using the same Docker image. The archived [GenEval](../../../../evaluation/geneval/README.md) scores were **0.80000** on MLU590 and **0.80625** on A100.

```bash
python3 evaluation/geneval/evaluate_MLU590.py --model unfilteredai_anime_v2
```
