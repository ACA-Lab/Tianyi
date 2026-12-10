# Wan2.2 TI2V 5B Turbo Q3_K_L

Generate a video from a first frame and a prompt using the Q3_K_L Turbo checkpoint. The graph uses four Euler steps on the simple schedule, CFG 1 and flow shift 5. Each clip contains 121 frames at 1280 × 704 and 16 FPS. The archived run used one A100. [Checkpoint](https://huggingface.co/hum-ma/Wan2.2-TI2V-5B-Turbo-GGUF/tree/9873ba175b4b204a81f4a43c9644e6c385ee4459) · [Workflow](workflow.json)

Example input · [bear.jpg](bear.jpg)

```bash
bash tianyi/models/wan22_ti2v_5b_turbo_q3_k_l/run.sh --image /workspace/tianyi/models/wan22_ti2v_5b_turbo_q3_k_l/bear.jpg --prompt 'A bear in the water' --seed 42 --output /outputs/wan22_ti2v_5b_turbo_q3_k_l/bear.mp4
```

All 15 videos decoded. The mean across 10 VBench dimensions was **0.734567**. [Evaluation protocol](../../../evaluation/vbench_i2v/README.md)

```bash
python3 evaluation/vbench_i2v/evaluate.py --model wan22_ti2v_5b_turbo_q3_k_l
```
