# Bullerwins Wan2.2 I2V A14B Q3_K_S

Animate a reference with the high- and low-noise Q3_K_S experts in a two-stage UniPC workflow. Each clip contains 81 frames at 480 × 832 and 16 FPS. The archived run used one A100. [Checkpoint](https://huggingface.co/bullerwins/Wan2.2-I2V-A14B-GGUF/tree/c95ab6c210a60ff915aa3f7cb0fa07300b0b2f36) · [Workflow](workflow.json)

Example input · [bear.jpg](bear.jpg)

```bash
bash tianyi/models/bullerwins_wan22_i2v_a14b_q3_k_s/run.sh --image /workspace/tianyi/models/bullerwins_wan22_i2v_a14b_q3_k_s/bear.jpg --prompt 'A bear in the water' --seed 42 --output /outputs/bullerwins_wan22_i2v_a14b_q3_k_s/bear.mp4
```

All 15 videos decoded. The mean across 10 VBench dimensions was **0.875258**. [Evaluation protocol](../../../evaluation/vbench_i2v/README.md)

```bash
python3 evaluation/vbench_i2v/evaluate.py --model bullerwins_wan22_i2v_a14b_q3_k_s
```
