# Wan2.1 VACE 1.3B Diffusers (M002202)

The [pinned pipeline](../../../models/wan21_vace_1_3b/config.json) conditions on the input image and the final frame of the linked UniAnimate video. The archived run used 81 frames at 480 × 768, 30 steps and guidance 5.

```bash
bash tianyi/platforms/MLU_590/wan21_vace_1_3b/run.sh --image /outputs/reference.jpg --prompt 'a bird taking flight' --output /outputs/wan.mp4
python3 evaluation/vbench_i2v/evaluate_MLU590.py --model wan21_vace_1_3b
```

Archived MLU590 VBench I2V macro mean **0.7269263860839926** over all ten dimensions.
