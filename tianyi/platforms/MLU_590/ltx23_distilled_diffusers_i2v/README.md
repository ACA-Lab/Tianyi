# LTX-2.3 Distilled Diffusers (M000503)

The [pinned image-conditioned pipeline](../../../models/ltx23_distilled_diffusers_i2v/config.json) uses sequential CPU offload, BF16 and eight distilled steps. It exports 121 frames at 768 × 512 and 24 fps.

```bash
bash tianyi/platforms/MLU_590/ltx23_distilled_diffusers_i2v/run.sh --image /outputs/reference.jpg --prompt 'a bird taking flight' --output /outputs/ltx.mp4
python3 evaluation/vbench_i2v/evaluate_MLU590.py --model ltx23_distilled_diffusers_i2v
```

Archived MLU590 VBench I2V macro mean **0.8348893321093908** over ten dimensions.
