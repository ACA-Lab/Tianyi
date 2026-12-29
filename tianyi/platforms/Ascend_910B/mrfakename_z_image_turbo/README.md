# Z-Image-Turbo (mrfakename) on Ascend 910B

The first run downloads [Z-Image-Turbo](https://huggingface.co/mrfakename/Z-Image-Turbo/tree/933e6f7abfd09c42df5236baf337d838e1d81997). Each image takes 9 steps at 1024 × 1024.

```bash
bash tianyi/platforms/Ascend_910B/mrfakename_z_image_turbo/run.sh \
    --prompt 'a photo of a bench' --seed 42 --output /outputs/bench.png
```

[GenEval](../../../../evaluation/geneval/) scored **0.95** on 910B (80/80 single-object and 18/20 two-object prompts) and **0.925** on A100.

```bash
python3 -m evaluation.geneval.evaluate_ascend910b --model mrfakename_z_image_turbo
```
