# LTX-2 Hydraulic Press (M000983)

The [shared workflow](../../../models/ltx2_hydraulic_press/workflow.json) uses the 19B FP8 checkpoint and decodes the VAE on CPU. It produces 121 frames at 576 × 320 and 24 fps.

```bash
bash tianyi/platforms/MLU_590/ltx2_hydraulic_press/run.sh --image /outputs/reference.jpg --prompt 'A hydraulic press crushes a stack of paper.' --output /outputs/ltx2-hydraulic-press.mp4
python3 evaluation/vbench_i2v/evaluate_MLU590.py --model ltx2_hydraulic_press
```

Archived MLU590 VBench I2V macro mean **0.8435226444621708** over ten dimensions.
