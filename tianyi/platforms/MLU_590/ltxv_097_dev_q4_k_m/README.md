# LTX-Video 0.9.7 Dev Q4_K_M (M002253)

The [shared workflow](../../../models/ltxv_097_dev_q4_k_m/workflow.json) uses Dynamic STG and 30 Euler steps. FFmpeg 4.2.7 exports 97 frames at 768 × 512 and 24 fps with the 10 Mbps H.264 profile.

```bash
bash tianyi/platforms/MLU_590/ltxv_097_dev_q4_k_m/run.sh --image /outputs/reference.jpg --prompt 'A bear in the water' --output /outputs/ltxv-dev.mp4
python3 evaluation/vbench_i2v/evaluate_MLU590.py --model ltxv_097_dev_q4_k_m
```

Archived MLU590 VBench I2V macro mean **0.8174298035633436** over ten dimensions.
