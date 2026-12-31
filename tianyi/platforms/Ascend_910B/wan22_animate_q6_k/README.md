# Wan2.2 Animate Q6_K on Ascend 910B

The [Q6_K checkpoint](https://huggingface.co/QuantStack/Wan2.2-Animate-14B-GGUF/tree/33c51bb84d4e70ffc0d088aeb6068d40d9446fa3) downloads on first use. Each process caches up to 32 GiB of decoded weights in host memory. Output is 33 frames at 480 × 832 and 16 fps.

```bash
bash tianyi/platforms/Ascend_910B/wan22_animate_q6_k/run.sh \
    --image /workspace/tianyi/models/wan22_animate_q6_k/bear.jpg \
    --prompt 'a brown bear in the water with a fish in its mouth' \
    --seed 42 --output /outputs/bear.mp4
```

[VBench I2V](../../../../evaluation/vbench_i2v/) downloads 15 condition images. The mean over 10 dimensions was **0.770344** on 910B and **0.747532** on A100.

```bash
python3 -m evaluation.vbench_i2v.evaluate_ascend910b --model wan22_animate_q6_k
```
