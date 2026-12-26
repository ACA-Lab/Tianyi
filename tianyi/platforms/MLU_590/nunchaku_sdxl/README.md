# Nunchaku SDXL on MLU590

[Nunchaku SDXL](https://huggingface.co/nunchaku-ai/nunchaku-sdxl) combines an INT4 UNet with a rank-32 low-rank branch. The launcher downloads the UNet and the SDXL 1.0 text encoders, tokenizers and VAE from the [same revisions as A100](../../../models/nunchaku_sdxl/config.json). On MLU590, the linear layers accumulate groups of 64 values with BF16 rounding.

## Inference

Run `python3 -m scripts.build_mlu590_sincos` once on an A100 and share `$HF_HOME/tianyi/a100-sincos` with the MLU host. The launcher uses this table to reproduce the initial noise for each seed.

```sh
bash tianyi/platforms/MLU_590/nunchaku_sdxl/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/nunchaku_sdxl/bench.png
```

## GenEval

The evaluation generates one 768 × 768 image per prompt on a single MLU590, using 30 Euler steps and guidance 5. It scores the first 100 GenEval prompts (seeds 42–141) with the CPU detector.

```sh
python3 evaluation/geneval/evaluate_MLU590.py --model nunchaku_sdxl
```
