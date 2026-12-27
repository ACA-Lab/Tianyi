# Lumen author-example evaluation

The 2025 Lumen release includes a source clip and its aligned foreground mask. This evaluation uses clip `1217498`, the author's third prompt and seed 42. It scores the 49 generated frames at 832 × 480 on one A100. [Author media](https://github.com/Kunbyte-AI/Lumen/tree/e0334509001d99f8e1ebdf7743640c1627e45c7e/test/pachong_test)

```bash
python3 evaluation/lumen_relighting/evaluate.py prepare --work-dir outputs/lumen
GPU_ID=0 tianyi/models/lumen/run.sh \
  --video /outputs/lumen/source.mp4 --mask /outputs/lumen/mask.mp4 \
  --prompt '一个人, 在室内, 卧室, 白天, 阳光从窗户照射进来, 洒在屋子里的床上' \
  --seed 42 --output /outputs/lumen/generated.mp4
scripts/run_a100.sh a100-cu124-py310-cpu python evaluation/lumen_relighting/evaluate.py score --work-dir /outputs/lumen
```

The scorer computes global grayscale SSIM over the source foreground mask for each frame and averages the 49 scores. The archived mean was **0.8367854871722306**. It measures foreground structure relative to the input clip. The author example provides no target relighting video.

## MetaX C500

~~~sh
python3 -m evaluation.lumen_relighting.evaluate_MUXIC500
~~~

The C500 run used the same source, mask, prompt and seed. Its mean foreground SSIM was **0.8309199869390942**. Use `--score-only` to score an existing `generated.mp4` in `--output-dir`. [C500 inference](../../tianyi/platforms/MUXI_C500/lumen/README.md)

## Ascend 910B

```sh
python3 -m evaluation.lumen_relighting.evaluate_ascend910b
```

The 49-frame mean foreground SSIM was **0.837671873604785**. Use `--score-only` to rescore `generated.mp4`.
