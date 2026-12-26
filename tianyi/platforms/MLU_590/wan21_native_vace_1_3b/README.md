# Wan2.1 VACE 1.3B on MLU590

[Wan2.1 VACE 1.3B](https://huggingface.co/Wan-AI/Wan2.1-VACE-1.3B/tree/574e6a744642ce3bee319afc31496b88bde8aac4) uses the [Wan2.1 CLI](https://github.com/Wan-Video/Wan2.1/tree/9737cba9c1c3c4d04b33fcad41c111989865d315) to pass the subject image through `--src_ref_images`. The BF16 model takes 50 UniPC steps with shift 16 and guidance 5.

## Inference

The runner downloads the pinned weights and uses the [A100 configuration](../../../models/wan21_native_vace_1_3b/config.json).

Example input · [bear.jpg](../../../models/wan21_native_vace_1_3b/bear.jpg)

```bash
bash tianyi/platforms/MLU_590/wan21_native_vace_1_3b/run.sh \
  --image /workspace/tianyi/models/wan21_native_vace_1_3b/bear.jpg \
  --prompt 'a bear catching a fish' \
  --seed 42 --output /outputs/wan21_native_vace_1_3b/sample.mp4
```

## VBench I2V

The evaluator downloads the [15 reference images and prompts](../../../../evaluation/vbench_i2v/README.md) and generates a clip for each pair.
The archived clips contain 81 frames at 832 × 480 and 16 fps.

```bash
python3 evaluation/vbench_i2v/evaluate_MLU590.py --model wan21_native_vace_1_3b
```

The mean across ten dimensions was **0.767168** on MLU590 and **0.737794** on A100.
Per-dimension scores are in `outputs/wan21_native_vace_1_3b/vbench-i2v15-mlu590/vbench_metrics.json`.
