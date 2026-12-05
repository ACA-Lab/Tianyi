# LTX-Video 0.9.7 Canny IC-LoRA (M001118)

The [shared workflow](../../../models/ltx097_canny_control/workflow.json) extracts Canny edges from a 17-frame repetition of the reference crop. The first sampling pass exports 17 frames at 896 × 512 and 24 fps.

```bash
bash tianyi/platforms/MLU_590/ltx097_canny_control/run.sh --image /outputs/reference.jpg --prompt 'A bear in the water' --output /outputs/ltx-canny.mp4
python3 evaluation/vbench_i2v/evaluate_MLU590.py --model ltx097_canny_control
```

The archived static-control VBench I2V proxy averaged **0.7146921338620682** across ten dimensions.
