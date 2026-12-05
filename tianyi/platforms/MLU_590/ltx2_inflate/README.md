# LTX-2 Inflate It (M000984)

The [shared workflow](../../../models/ltx2_inflate/workflow.json) uses the 19B FP8 checkpoint and adds `infl4t3 it` before the prompt. It decodes the VAE on CPU and produces 121 frames at 576 × 320 and 24 fps.

```bash
bash tianyi/platforms/MLU_590/ltx2_inflate/run.sh --image /outputs/reference.jpg --prompt 'A small balloon inflates into a large sphere.' --output /outputs/ltx2-inflate.mp4
python3 evaluation/vbench_i2v/evaluate_MLU590.py --model ltx2_inflate
```

Archived MLU590 VBench I2V macro mean **0.7981808460487178** over ten dimensions.
