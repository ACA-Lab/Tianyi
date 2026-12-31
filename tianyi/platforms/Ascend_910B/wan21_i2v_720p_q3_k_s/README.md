# Wan2.1 I2V 720p Q3_K_S on Ascend 910B

The first run downloads the [checkpoint](https://huggingface.co/city96/Wan2.1-I2V-14B-720P-gguf/tree/ea36d5421cc5f5c57e50067a432a8b2c16dd0dae) from Hugging Face. The model reads an RGB PNG and decodes the Q3_K weights on the NPU at each step.

```bash
bash tianyi/platforms/Ascend_910B/wan21_i2v_720p_q3_k_s/run.sh \
    --image /workspace/tianyi/models/wan21_i2v_720p_q3_k_s/bear.jpg \
    --prompt 'a brown bear in the water with a fish in its mouth' \
    --seed 42 --output /outputs/bear.mp4
```

On the 15 [VBench I2V](../../../../evaluation/vbench_i2v/) clips (49 frames, 720 × 1280, 16 fps), the ten scores averaged **0.815959** on 910B and **0.833193** on A100.

```bash
python3 -m evaluation.vbench_i2v.evaluate_ascend910b --model wan21_i2v_720p_q3_k_s
```
