# AnimateDiff SparseCtrl RGB on Ascend 910B

The first run downloads [SparseCtrl RGB](https://huggingface.co/guoyww/animatediff-sparsectrl-rgb) and the [other checkpoints](../../../models/animatediff_sparsectrl_rgb/config.json) from Hugging Face. The reference image guides the first of 16 frames at 384 × 384.

```bash
bash tianyi/platforms/Ascend_910B/animatediff_sparsectrl_rgb/run.sh \
    --image /workspace/tianyi/models/animatediff_sparsectrl_rgb/bear.jpg \
    --prompt 'a brown bear in the water with a fish in its mouth' \
    --seed 42 --output /outputs/bear.mp4
```

[VBench I2V](../../../../evaluation/vbench_i2v/) downloads 15 images. Keep them in order because the VAE shares one random stream across the run. The 10-dimension mean was **0.741618** on 910B and [0.739921 on A100 with the same seed](../../../models/animatediff_sparsectrl_rgb/).

```bash
python3 -m evaluation.vbench_i2v.evaluate_ascend910b --model animatediff_sparsectrl_rgb
```
