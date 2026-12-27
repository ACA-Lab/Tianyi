# GigaTIME on Ascend 910B

Predict 23 marker masks from an H&E patch. The first run downloads the [checkpoint from ModelScope](https://modelscope.cn/models/prov-gigatime/GigaTIME).

```bash
bash tianyi/platforms/Ascend_910B/gigatime/run.sh \
  --image /workspace/tianyi/models/gigatime/synthetic-he-patch.png --output-dir /outputs/masks
```

The [evaluation](../../../../evaluation/gigatime/) downloads the authors’ 50 H&E and COMET pairs and scores marker counts in 8 × 8 blocks.

```bash
python3 -m evaluation.gigatime.evaluate_ascend910b
```
