# Wan2.2 I2V A14B Lightning on MLU590

[Wan2.2 I2V A14B Lightning](https://huggingface.co/magespace/Wan2.2-I2V-A14B-Lightning-Diffusers/tree/c50a3127042289c1de9703c9d8df365f24b3a59a) animates an image with the merged Wan2.2 Lightning experts. The benchmark uses BF16 transformers, an FP32 VAE and 40 steps at CFG 4. The pipeline resizes the input to 1280 × 720.

## Inference

The runner downloads the pinned weights and uses the [A100 configuration](../../../models/wan22_i2v_lightning_a14b/config.json).

Example input · [bear.jpg](../../../models/wan22_i2v_lightning_a14b/bear.jpg)

```bash
bash tianyi/platforms/MLU_590/wan22_i2v_lightning_a14b/run.sh \
  --image /workspace/tianyi/models/wan22_i2v_lightning_a14b/bear.jpg \
  --prompt 'a bear in the water' \
  --seed 42 --output /outputs/wan22_i2v_lightning_a14b/sample.mp4
```

## VBench I2V

The evaluator downloads the [15 reference images and prompts](../../../../evaluation/vbench_i2v/README.md) and generates a clip for each pair.
The archived clips contain 81 frames at 1280 × 720 and 16 fps.

```bash
python3 evaluation/vbench_i2v/evaluate_MLU590.py --model wan22_i2v_lightning_a14b
```

The mean across ten dimensions was **0.856164** on MLU590 and **0.833124** on A100.
Per-dimension scores are in `outputs/wan22_i2v_lightning_a14b/vbench-i2v15-mlu590/vbench_metrics.json`.
