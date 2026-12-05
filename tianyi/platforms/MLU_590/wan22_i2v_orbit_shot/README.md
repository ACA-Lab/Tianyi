# Wan2.2 Orbit Shot (M001490)

The [pinned high- and low-noise LoRAs](../../../models/wan22_i2v_orbit_shot/config.json) run on the two BF16 Wan2.2 experts with an MLU generator. The archived run used 81 frames at 624 × 624, 40 steps and guidance 3.5.

```bash
bash tianyi/platforms/MLU_590/wan22_i2v_orbit_shot/run.sh --image /outputs/reference.jpg --prompt 'a bird taking flight' --output /outputs/wan.mp4
python3 evaluation/vbench_i2v/evaluate_MLU590.py --model wan22_i2v_orbit_shot
```

Archived MLU590 VBench I2V macro mean **0.8534054470188309** over ten dimensions.
