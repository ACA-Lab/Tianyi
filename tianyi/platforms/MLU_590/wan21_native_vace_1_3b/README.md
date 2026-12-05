# Wan2.1 VACE 1.3B (M002201)

The [pinned author pipeline](../../../models/wan21_native_vace_1_3b/config.json) runs in BF16 at 832 × 480 for 81 frames with 50 Flow UniPC steps.

```bash
bash tianyi/platforms/MLU_590/wan21_native_vace_1_3b/run.sh --image /outputs/reference.jpg --prompt 'a bird taking flight' --output /outputs/wan.mp4
python3 evaluation/vbench_i2v/evaluate_MLU590.py --model wan21_native_vace_1_3b
```

Archived MLU590 VBench I2V macro mean **0.767168099735588** over all ten dimensions.
