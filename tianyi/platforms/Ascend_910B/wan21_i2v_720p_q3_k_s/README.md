# Wan2.1 I2V 720p Q3_K_S on Ascend 910B

The runner downloads the [checkpoint](https://huggingface.co/city96/Wan2.1-I2V-14B-720P-gguf/tree/ea36d5421cc5f5c57e50067a432a8b2c16dd0dae) from Hugging Face and generates 49 frames at 720 × 1280 and 16 fps.

```bash
bash tianyi/platforms/Ascend_910B/wan21_i2v_720p_q3_k_s/run.sh --image /workspace/tianyi/models/wan21_i2v_720p_q3_k_s/bear.jpg --prompt 'a brown bear in the water with a fish in its mouth' --seed 42 --output /outputs/wan21_i2v_720p_q3_k_s/sample.mp4
```

Evaluate the 15 [VBench I2V image and prompt pairs](../../../../evaluation/vbench_i2v/) across ten dimensions on CPU.

```bash
python3 -m evaluation.vbench_i2v.evaluate_ascend910b --model wan21_i2v_720p_q3_k_s
```
