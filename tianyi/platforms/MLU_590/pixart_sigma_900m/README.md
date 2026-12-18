# PixArt-Sigma 900M (M000458)

[PixArt-Sigma 900M](https://huggingface.co/dataautogpt3/PixArt-Sigma-900M) generates 1024 × 1024 images from text. The MLU590 and A100 runners share the [checkpoint and sampling settings](../../../models/pixart_sigma_900m/config.json). Both use FP16, 20 DPM-Solver++ steps and guidance 4.5.

## Inference

Use the [shared A100 tables](../../../../scripts/build_mlu590_sincos.py) in `$HF_HOME/tianyi/a100-sincos` to reproduce the initial noise for each seed. Run from the repository root.

```bash
bash tianyi/platforms/MLU_590/pixart_sigma_900m/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/pixart_sigma_900m/bench.png
```

## GenEval

The [100-prompt evaluation](../../../../evaluation/geneval/README.md) uses seeds 42 through 141 and averages the single-object and two-object accuracy rates.

```bash
python3 evaluation/geneval/evaluate_MLU590.py --model pixart_sigma_900m
```
