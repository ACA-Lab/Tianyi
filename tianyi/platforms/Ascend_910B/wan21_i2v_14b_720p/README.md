# Wan2.1 I2V 14B 720p on Ascend 910B

The [checkpoint](https://huggingface.co/Wan-AI/Wan2.1-I2V-14B-720P-Diffusers/tree/eb849f76dfa246545b65774a9e25943ee69b3fa3) downloads on first use. With one transformer block per offload group, the [bear image](../../../models/wan21_i2v_14b_720p/bear.jpg) produces 81 frames at 960 × 960 and 16 fps.

```bash
bash tianyi/platforms/Ascend_910B/wan21_i2v_14b_720p/run.sh \
    --image /workspace/tianyi/models/wan21_i2v_14b_720p/bear.jpg \
    --prompt 'a brown bear in the water with a fish in its mouth' \
    --seed 42 --output /outputs/bear.mp4
```

[VBench I2V](../../../../evaluation/vbench_i2v/) downloads 15 condition images. The mean over 10 dimensions was **0.786757** on 910B and **0.783036** on A100.

```bash
python3 -m evaluation.vbench_i2v.evaluate_ascend910b --model wan21_i2v_14b_720p
```
