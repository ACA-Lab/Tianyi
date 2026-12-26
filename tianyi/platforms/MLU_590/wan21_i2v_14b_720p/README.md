# Wan2.1 I2V 14B 720P Diffusers on MLU590

[Wan2.1 I2V 14B 720P Diffusers](https://huggingface.co/Wan-AI/Wan2.1-I2V-14B-720P-Diffusers/tree/eb849f76dfa246545b65774a9e25943ee69b3fa3) animates a reference image while preserving its aspect ratio. The BF16 pipeline moves one transformer block at a time onto the MLU and keeps the image encoder and VAE in FP32. It runs 50 steps at guidance 5.

## Inference

The runner downloads the pinned weights and uses the [A100 configuration](../../../models/wan21_i2v_14b_720p/config.json).

Example input · [bear.jpg](../../../models/wan21_i2v_14b_720p/bear.jpg)

```bash
bash tianyi/platforms/MLU_590/wan21_i2v_14b_720p/run.sh \
  --image /workspace/tianyi/models/wan21_i2v_14b_720p/bear.jpg \
  --prompt 'a brown bear in the water with a fish in its mouth' \
  --seed 42 --output /outputs/wan21_i2v_14b_720p/sample.mp4
```

## VBench I2V

The evaluator downloads the [15 reference images and prompts](../../../../evaluation/vbench_i2v/README.md) and generates a clip for each pair.
The archived clips contain 81 frames at 960 × 960 and 16 fps.

```bash
python3 evaluation/vbench_i2v/evaluate_MLU590.py --model wan21_i2v_14b_720p
```

The mean across ten dimensions was **0.786005** on MLU590 and **0.783036** on A100.
Per-dimension scores are in `outputs/wan21_i2v_14b_720p/vbench-i2v15-mlu590/vbench_metrics.json`.
