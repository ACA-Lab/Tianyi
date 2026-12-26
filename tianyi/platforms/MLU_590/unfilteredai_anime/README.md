# UnfilteredAI Anime on MLU590

[UnfilteredAI Anime](https://huggingface.co/UnfilteredAI/NSFW-GEN-ANIME/tree/f87144a121504f9596f84ec83feb3bff3acd1f8a) is an SDXL checkpoint for anime-style illustrations. The launcher downloads the weights from Hugging Face on first use.

## Inference

Run from the repository root. The text encoders and U-Net use FP16. The VAE runs in FP32.

```bash
bash tianyi/platforms/MLU_590/unfilteredai_anime/run.sh \
    --prompt 'a photo of a bench' --seed 42 --output /outputs/unfilteredai_anime/bench.png
```

## GenEval

The [settings](../../../models/unfilteredai_anime/config.json) match the A100 benchmark at 512 × 512 with 50 Euler ancestral steps, guidance 7.5 and CPU seeds 42–141. The evaluator generates 100 images on MLU590 and scores them on CPU using the same Docker image. The archived [GenEval](../../../../evaluation/geneval/README.md) scores were **0.80000** on MLU590 and **0.80625** on A100.

```bash
python3 evaluation/geneval/evaluate_MLU590.py --model unfilteredai_anime
```
