# LTX-Video 0.9.7 Depth IC-LoRA (M001119)

Depth Anything V2 estimates a relative depth map from each reference image. The [shared workflow](../../../models/ltx097_depth_control/workflow.json) uses a 17-frame repetition of that map as its control.

```bash
bash tianyi/platforms/MLU_590/ltx097_depth_control/run.sh --image /outputs/reference.jpg --prompt 'A bear in the water' --output /outputs/ltx-depth.mp4
python3 evaluation/vbench_i2v/evaluate_MLU590.py --model ltx097_depth_control
```

The archived static-depth VBench I2V proxy averaged **0.6933867488967493** across ten dimensions.
