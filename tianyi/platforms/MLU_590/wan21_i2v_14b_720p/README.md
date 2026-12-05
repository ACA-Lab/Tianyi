# Wan2.1 I2V 14B 720P Diffusers (M002196)

The [pinned pipeline](../../../models/wan21_i2v_14b_720p/config.json) uses BF16 inference with an FP32 image encoder and VAE. Transformer blocks are moved to MLU one at a time. The 1:1 VBench inputs yield 960 × 960 clips with 81 frames at 16 fps.

```bash
bash tianyi/platforms/MLU_590/wan21_i2v_14b_720p/run.sh --image /outputs/reference.jpg --prompt 'a bird taking flight' --output /outputs/wan.mp4
python3 evaluation/vbench_i2v/evaluate_MLU590.py --model wan21_i2v_14b_720p
```

Archived MLU590 VBench I2V macro mean **0.7860050385414756** over all ten dimensions.
