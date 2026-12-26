# Wan2.1 I2V 480p Q4_K_M on Ascend 910B

The runner downloads the [checkpoint](https://huggingface.co/city96/Wan2.1-I2V-14B-480P-gguf/tree/b4b6b3b3f0f64975fb33b1d5d1a46ca24e065f03) from Hugging Face and generates 49 frames at 832 × 480 and 16 fps.

```bash
bash tianyi/platforms/Ascend_910B/wan21_i2v_480p_q4_k_m/run.sh --image /workspace/tianyi/models/wan21_i2v_480p_q4_k_m/bear.jpg --prompt 'a brown bear in the water with a fish in its mouth' --seed 42 --output /outputs/wan21_i2v_480p_q4_k_m/sample.mp4
```

Evaluate the 15 [VBench I2V image and prompt pairs](../../../../evaluation/vbench_i2v/) across ten dimensions on CPU.

```bash
python3 -m evaluation.vbench_i2v.evaluate_ascend910b --model wan21_i2v_480p_q4_k_m
```
