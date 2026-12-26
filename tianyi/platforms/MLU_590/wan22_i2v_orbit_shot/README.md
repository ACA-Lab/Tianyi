# Wan2.2 Orbit Shot on MLU590

[Wan2.2 Orbit Shot](https://huggingface.co/ostris/wan22_i2v_14b_orbit_shot_lora/tree/7b637fe0079bbf4ac0f977ff2c58971b8835b9c7) moves the camera around a subject. Each Wan2.2 expert uses its own Orbit Shot LoRA at strength 1. The BF16 pipeline runs 40 UniPC steps at guidance 3.5.

## Inference

The runner downloads the pinned weights and uses the [A100 configuration](../../../models/wan22_i2v_orbit_shot/config.json).

Example input · [bear.jpg](../../../models/wan22_i2v_orbit_shot/bear.jpg)

```bash
bash tianyi/platforms/MLU_590/wan22_i2v_orbit_shot/run.sh \
  --image /workspace/tianyi/models/wan22_i2v_orbit_shot/bear.jpg \
  --prompt 'a brown bear in the water with a fish in its mouth' \
  --seed 42 --output /outputs/wan22_i2v_orbit_shot/sample.mp4
```

## VBench I2V

The evaluator downloads the [15 reference images and prompts](../../../../evaluation/vbench_i2v/README.md) and generates a clip for each pair.
The archived clips contain 81 frames at 624 × 624 and 16 fps.

```bash
python3 evaluation/vbench_i2v/evaluate_MLU590.py --model wan22_i2v_orbit_shot
```

The mean across ten dimensions was **0.853405** on MLU590 and **0.831133** on A100.
Per-dimension scores are in `outputs/wan22_i2v_orbit_shot/vbench-i2v15-mlu590/vbench_metrics.json`.
