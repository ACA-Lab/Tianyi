# LTX-Video 0.9.7 Dev Q4_K_M

The 13B Dev checkpoint runs the original LTX base sampler with the 13B Dynamic STG preset, 30 Euler steps and the beta schedule. The graph conditions on the first frame at strength 0.8 and uses the archived 10 Mbps H.264 output format. [Published weights](https://huggingface.co/ThePun1sher/ltxv-13b-0.9.7-dev-GGUF/tree/6c1d62ab2f33f8f0dc1fc525153ff73290ffb503) · [Workflow](workflow.json)

Example input · [bear.jpg](bear.jpg)

```bash
bash tianyi/models/ltxv_097_dev_q4_k_m/run.sh --image /workspace/tianyi/models/ltxv_097_dev_q4_k_m/bear.jpg --prompt 'a bear in the water' --seed 42 --output /outputs/ltxv_097_dev_q4_k_m/bear.mp4
```

All 15 clips decoded to 97 frames at 768 × 512 and 24 FPS. The mean over the 10 VBench I2V dimensions was **0.81688**. [Evaluation protocol](../../../evaluation/vbench_i2v/README.md)

```bash
python3 evaluation/vbench_i2v/evaluate.py --model ltxv_097_dev_q4_k_m
```
