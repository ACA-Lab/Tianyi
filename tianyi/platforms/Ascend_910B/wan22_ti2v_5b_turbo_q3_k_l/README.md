# Wan2.2 TI2V 5B Turbo Q3_K_L on Ascend 910B

The [Q3_K_L checkpoint](https://huggingface.co/hum-ma/Wan2.2-TI2V-5B-Turbo-GGUF/tree/9873ba175b4b204a81f4a43c9644e6c385ee4459) downloads on first use. Four Euler steps and a tiled VAE decode produce 121 frames at 1280 × 704 and 16 fps.

```bash
bash tianyi/platforms/Ascend_910B/wan22_ti2v_5b_turbo_q3_k_l/run.sh \
    --image /workspace/tianyi/models/wan22_ti2v_5b_turbo_q3_k_l/bear.jpg \
    --prompt 'a brown bear in the water with a fish in its mouth' \
    --seed 42 --output /outputs/bear.mp4
```

[VBench I2V](../../../../evaluation/vbench_i2v/) downloads 15 condition images. The mean over 10 dimensions was **0.736362** on 910B and **0.734567** on A100.

```bash
python3 -m evaluation.vbench_i2v.evaluate_ascend910b --model wan22_ti2v_5b_turbo_q3_k_l
```
