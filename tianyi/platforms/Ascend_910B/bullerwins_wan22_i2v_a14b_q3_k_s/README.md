# Bullerwins Wan2.2 I2V A14B Q3_K_S on Ascend 910B

The two [GGUF experts](https://huggingface.co/bullerwins/Wan2.2-I2V-A14B-GGUF/tree/c95ab6c210a60ff915aa3f7cb0fa07300b0b2f36) each run 20 UniPC steps. The [workflow](../../../models/bullerwins_wan22_i2v_a14b_q3_k_s/workflow.json) uses the [Wan text encoder and VAE](https://huggingface.co/Comfy-Org/Wan-2.1/tree/123acf1cc74bccbb9bfff8ac1ee72edc08c2341d). Allow about 64 GiB of host memory for cached weights alone.

```bash
bash tianyi/platforms/Ascend_910B/bullerwins_wan22_i2v_a14b_q3_k_s/run.sh \
    --image /workspace/tianyi/models/bullerwins_wan22_i2v_a14b_q3_k_s/bear.jpg \
    --prompt 'A bear in the water' --seed 42 --output /outputs/bear.mp4
```

Each clip has 81 frames at 480 × 832 and 16 fps. On 15 [VBench I2V pairs](../../../../evaluation/vbench_i2v/), the mean across 10 dimensions was **0.897239** on 910B and **0.875258** on A100.

```bash
python3 -m evaluation.vbench_i2v.evaluate_ascend910b --model bullerwins_wan22_i2v_a14b_q3_k_s
```
