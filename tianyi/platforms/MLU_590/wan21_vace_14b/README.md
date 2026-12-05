# Wan2.1 VACE 14B (M002204)

The [pinned Diffusers pipeline](../../../models/wan21_vace_14b/config.json) uses grouped INT8 transformer weights, BF16 sampling and an FP32 VAE. The archived evaluation used 81 frames at 832 × 480 and 16 fps.

```bash
bash tianyi/platforms/MLU_590/wan21_vace_14b/run.sh --image /outputs/reference.jpg --prompt 'a bird taking flight' --output /outputs/wan.mp4
python3 evaluation/vbench_i2v/evaluate_MLU590.py --model wan21_vace_14b
```

Archived MLU590 VBench I2V macro mean **0.7779024403963938** over all ten dimensions.
