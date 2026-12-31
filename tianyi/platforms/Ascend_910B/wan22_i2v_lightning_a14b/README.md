# Wan2.2 I2V A14B Lightning on Ascend 910B

The first run downloads the [magespace Lightning checkpoint](https://huggingface.co/magespace/Wan2.2-I2V-A14B-Lightning-Diffusers/tree/c50a3127042289c1de9703c9d8df365f24b3a59a). The sampler uses 40 UniPC steps and guidance 4 to generate 81 frames at 1280 × 720 and 16 fps.

```bash
bash tianyi/platforms/Ascend_910B/wan22_i2v_lightning_a14b/run.sh \
    --image /workspace/tianyi/models/wan22_i2v_lightning_a14b/bear.jpg \
    --prompt 'a brown bear in the water with a fish in its mouth' \
    --seed 42 --output /outputs/bear.mp4
```

[VBench I2V](../../../../evaluation/vbench_i2v/) downloads 15 condition images. The mean over 10 dimensions was **0.836489** on 910B and **0.833124** on A100.

```bash
python3 -m evaluation.vbench_i2v.evaluate_ascend910b --model wan22_i2v_lightning_a14b
```
