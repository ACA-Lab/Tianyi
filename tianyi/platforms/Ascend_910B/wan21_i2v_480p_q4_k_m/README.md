# Wan2.1 I2V 480p Q4_K_M on Ascend 910B

The first run downloads the [checkpoint](https://huggingface.co/city96/Wan2.1-I2V-14B-480P-gguf/tree/b4b6b3b3f0f64975fb33b1d5d1a46ca24e065f03) from Hugging Face. The model reads an RGB PNG and decodes the Q4_K and Q6_K weights on the NPU at each step.

```bash
bash tianyi/platforms/Ascend_910B/wan21_i2v_480p_q4_k_m/run.sh \
    --image /workspace/tianyi/models/wan21_i2v_480p_q4_k_m/bear.jpg \
    --prompt 'a brown bear in the water with a fish in its mouth' \
    --seed 42 --output /outputs/bear.mp4
```

On the 15 [VBench I2V](../../../../evaluation/vbench_i2v/) clips (49 frames, 832 × 480, 16 fps), the ten scores averaged **0.799731** on 910B and **0.778129** on A100.

```bash
python3 -m evaluation.vbench_i2v.evaluate_ascend910b --model wan21_i2v_480p_q4_k_m
```
