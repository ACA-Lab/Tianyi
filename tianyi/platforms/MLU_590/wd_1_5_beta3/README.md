# Waifu Diffusion 1.5 Beta 3 on MLU590

[Waifu Diffusion 1.5 Beta 3](https://huggingface.co/waifu-diffusion/wd-1-5-beta3/tree/9c7a5d539bb3e89481d9a6303bdb56cad535f37f) is a text-to-image model for anime illustrations. The launcher downloads the weights from Hugging Face on first use.

## Inference

Run from the repository root. The pipeline runs in FP16 on MLU590.

```bash
bash tianyi/platforms/MLU_590/wd_1_5_beta3/run.sh \
    --prompt 'a seaside railway station, anime illustration' --seed 42 --output /outputs/wd_1_5_beta3/sample.png
```

## GenEval

The [settings](../../../models/wd_1_5_beta3/config.json) match the A100 benchmark at 512 × 512 with 50 DPM-Solver++ steps, guidance 7.5 and seeds 42–141. GenEval generates one image per prompt on MLU590 and scores all 100 images on CPU in the same Docker image. The archived [GenEval](../../../../evaluation/geneval/README.md) scores were **0.64375** on MLU590 and **0.66875** on A100.

```bash
python3 evaluation/geneval/evaluate_MLU590.py --model wd_1_5_beta3
```
