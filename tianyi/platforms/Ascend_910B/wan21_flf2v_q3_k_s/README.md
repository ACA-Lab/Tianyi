# Wan2.1 FLF2V 720p Q3_K_S on Ascend 910B

The runner downloads the [checkpoint](https://huggingface.co/city96/Wan2.1-FLF2V-14B-720P-gguf/tree/0fef557a0a13cbe66000526d2161436e693de93a) from Hugging Face. It converts the first frame to RGB PNG and generates the remaining 48 frames.

```bash
bash tianyi/platforms/Ascend_910B/wan21_flf2v_q3_k_s/run.sh \
    --image /workspace/tianyi/models/wan21_flf2v_q3_k_s/bear.jpg \
    --prompt 'a brown bear in the water with a fish in its mouth' \
    --seed 42 --output /outputs/bear.mp4
```

On the 15 [VBench I2V](../../../../evaluation/vbench_i2v/) clips (49 frames, 720 × 1280, 16 fps), the ten scores averaged **0.781278** on 910B and **0.759646** on A100.

```bash
python3 -m evaluation.vbench_i2v.evaluate_ascend910b --model wan21_flf2v_q3_k_s
```
