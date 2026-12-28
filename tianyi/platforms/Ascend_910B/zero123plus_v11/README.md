# Zero123++ v1.1 on Ascend 910B

Generate six views in a 640 × 960 grid. The runner downloads the [checkpoint and pipeline](https://huggingface.co/sudo-ai/zero123plus-v1.1/tree/36df7de980afd15f80b2e1a4e9a920d7020e2654).

```bash
bash tianyi/platforms/Ascend_910B/zero123plus_v11/run.sh \
  --image /workspace/tianyi/models/zero123plus_v11/mug.png --seed 42 --output /outputs/views.png
```

Download the [GSO renders](https://drive.google.com/uc?id=1tKHhH-L1viCvTuBO1xg--B_ioK7JUrrE) and measure KID and FID on [100 objects](../../../../evaluation/gso_zero123plus/).

```bash
python3 -m evaluation.gso_zero123plus.evaluate_ascend910b
```
