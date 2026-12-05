# LTX-2 Eat (M000982)

The [shared workflow](../../../models/ltx2_eat/workflow.json) uses the 19B FP8 checkpoint and decodes the VAE on CPU. It produces 65 frames at 512 × 512 and 24 fps.

```bash
bash tianyi/platforms/MLU_590/ltx2_eat/run.sh --image /outputs/reference.jpg --prompt 'a person eating a sandwich' --output /outputs/ltx2-eat.mp4
python3 evaluation/vbench_i2v/evaluate_MLU590.py --model ltx2_eat
```

Archived MLU590 VBench I2V macro mean **0.7170557150270549** over ten dimensions.
