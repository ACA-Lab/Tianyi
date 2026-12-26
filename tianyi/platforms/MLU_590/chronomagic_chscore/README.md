# ChronoMagic CHScore on MLU590

[ChronoMagic-Bench](https://github.com/PKU-YuanGroup/ChronoMagic-Bench) measures temporal coherence by tracking points across a video. CHScore uses [CoTracker 2](https://github.com/facebookresearch/co-tracker) on a 30 × 30 grid with a cut threshold of 0.1. The runner downloads the [checkpoint](https://huggingface.co/BestWishYsh/ChronoMagic-Bench) from Hugging Face.

## Inference

The MLU runs the feature convolutions, point sampling and coordinate updates. The three residual projections, normalization, correlation and attention run on the CPU to match the A100 reduction order. The CPU kernels require AVX2 and FMA.

For a new cache, run `python3 tianyi/platforms/MLU_590/ernie_image_q4_k_m/tables.py` once on an A100 with PyTorch 2.6.0+cu124. Share `$HF_HOME/tianyi/a100-ernie` with the MLU host. Skip this step if the tables are already present.

Put a video at `outputs/clip.mp4` and run from the repository root.

```sh
bash tianyi/platforms/MLU_590/chronomagic_chscore/run.sh --videos /outputs/clip.mp4 --output /outputs/scores.json
```

## Evaluation

```sh
python3 evaluation/chronomagic_vbench/evaluate_MLU590.py --model chronomagic_chscore
```

This downloads 30 videos and compares CHScore rankings with 15 VBench motion-smoothness preferences. Both platforms matched 10 of 15 preferences. Per-pair scores are in `outputs/chronomagic_chscore/vbench/agreement.json`.
