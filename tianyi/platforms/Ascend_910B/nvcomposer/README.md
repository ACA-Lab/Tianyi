# NVComposer on Ascend 910B

The runner downloads [NVComposer V0.1](https://huggingface.co/TencentARC/NVComposer) and generates 14 views from two images.

```bash
bash tianyi/platforms/Ascend_910B/nvcomposer/run.sh \
  --images /workspace/tianyi/models/nvcomposer/view_a.jpg /workspace/tianyi/models/nvcomposer/view_b.jpg \
  --output /outputs/nvcomposer.mp4
```

Measure KID on the [RealEstate10K scene](../../../../evaluation/nvcomposer_re10k/). The evaluator downloads the [test shard](https://huggingface.co/datasets/yiren-lu/re10k_pixelsplat) and verifies all five input frames.

```bash
python3 -m evaluation.nvcomposer_re10k.evaluate_ascend910b --model nvcomposer
```
