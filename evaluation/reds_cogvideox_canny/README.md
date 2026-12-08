# CogVideoX Canny control on REDS

```bash
bash scripts/run_a100.sh a100-cu124-cogvideox-canny python -m evaluation.reds_cogvideox_canny.evaluate \
    --output-dir /outputs/reds_cogvideox_canny
```

On C500, set `MUXI_RENDER_DEVICE` and run with the shared C500 image.

```bash
python3 -m evaluation.reds_cogvideox_canny.evaluate_MUXIC500
```

The evaluator selects REDS validation sequences 000–009 and frames 0, 2, …, 96. Each frame is center-cropped to 3:2, resized to 720 × 480 with Lanczos, and converted to a Canny map with thresholds 100 and 200. The ten fixed scene captions were written for the evaluation. [REDS archive](https://huggingface.co/datasets/snah/REDS/tree/62dc25d16e6f43d2214f1b365023abda86f7a0ae) · [Fixtures](fixtures.json)

Scores compare output and control edges at each pixel. The evaluator averages frames within each clip and then averages the ten clips. The archived scores were **0.11835909716889785** edge F1 and **0.06345307968655309** edge IoU. These scores measure structural adherence. Pass `--predictions` to score existing `reds_val_000.mp4` through `reds_val_009.mp4` videos.
