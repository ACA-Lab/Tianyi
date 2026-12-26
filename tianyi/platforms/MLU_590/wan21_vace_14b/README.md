# Wan2.1 VACE 14B on MLU590

[Wan2.1 VACE 14B](https://huggingface.co/Wan-AI/Wan2.1-VACE-14B-diffusers/tree/db79b90c60bbb45ceec9e41b9d5a4df934538ac4) generates a clip from a single RGB subject reference. The pipeline quantizes the transformer weights to grouped INT8, samples in BF16 for 50 steps at guidance 5 and decodes with an FP32 VAE.

## Inference

The runner downloads the pinned weights and uses the [A100 configuration](../../../models/wan21_vace_14b/config.json).

Example input · [bear.jpg](../../../models/wan21_vace_14b/bear.jpg)

```bash
bash tianyi/platforms/MLU_590/wan21_vace_14b/run.sh \
  --image /workspace/tianyi/models/wan21_vace_14b/bear.jpg \
  --prompt 'a brown bear in the water with a fish in its mouth' \
  --seed 42 --output /outputs/wan21_vace_14b/sample.mp4
```

## VBench I2V

The evaluator downloads the [15 reference images and prompts](../../../../evaluation/vbench_i2v/README.md) and generates a clip for each pair.
The archived clips contain 81 frames at 832 × 480 and 16 fps.

```bash
python3 evaluation/vbench_i2v/evaluate_MLU590.py --model wan21_vace_14b
```

The mean across ten dimensions was **0.777902** on MLU590 and **0.780694** on A100.
Per-dimension scores are in `outputs/wan21_vace_14b/vbench-i2v15-mlu590/vbench_metrics.json`.
