# Wan2.2 I2V A14B Lightning (M001232)

The [pinned Diffusers pipeline](../../../models/wan22_i2v_lightning_a14b/config.json) uses two BF16 transformers and an FP32 VAE. The archived evaluation used 40 steps and guidance 4 for 81 frames at 1280 × 720 and 16 fps.

```bash
bash tianyi/platforms/MLU_590/wan22_i2v_lightning_a14b/run.sh --image /outputs/reference.jpg --prompt 'a bird taking flight' --output /outputs/wan.mp4
python3 evaluation/vbench_i2v/evaluate_MLU590.py --model wan22_i2v_lightning_a14b
```

Archived MLU590 VBench I2V macro mean **0.8561640230880949** over ten dimensions.
