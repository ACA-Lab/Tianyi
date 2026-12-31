# Wan2.2 I2V A14B Q6_K on Ascend 910B

The [Q6_K checkpoints](https://huggingface.co/QuantStack/Wan2.2-I2V-A14B-GGUF/tree/6c6717459277b9cd1f72579d78a0fd62a79e57dc) download on first use. The high- and low-noise models each run 20 steps to generate 81 frames at 832 × 480 and 16 fps.

```bash
bash tianyi/platforms/Ascend_910B/wan22_i2v_a14b_q6_k/run.sh \
    --image /workspace/tianyi/models/wan22_i2v_a14b_q6_k/bear.jpg \
    --prompt 'a brown bear in the water with a fish in its mouth' \
    --seed 42 --output /outputs/bear.mp4
```

[VBench I2V](../../../../evaluation/vbench_i2v/) downloads 15 condition images. The mean over 10 dimensions was **0.871334** on 910B and **0.851489** on A100.

```bash
python3 -m evaluation.vbench_i2v.evaluate_ascend910b --model wan22_i2v_a14b_q6_k
```
