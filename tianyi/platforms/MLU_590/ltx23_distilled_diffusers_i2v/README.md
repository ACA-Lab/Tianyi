# LTX-2.3 Distilled Diffusers on MLU590

[LTX-2.3 Distilled Diffusers](https://huggingface.co/diffusers/LTX-2.3-Distilled-Diffusers/tree/432e0d3c2d1769aaa4d295f9243f7062bf6b47ee) uses the input image as the first frame at full strength. The distilled BF16 pipeline takes eight steps. It moves layers onto the MLU as they run to reduce device memory use.

## Inference

The runner downloads the pinned weights and uses the [A100 configuration](../../../models/ltx23_distilled_diffusers_i2v/config.json).

Example input · [bear.jpg](../../../models/ltx23_distilled_diffusers_i2v/bear.jpg)

```bash
bash tianyi/platforms/MLU_590/ltx23_distilled_diffusers_i2v/run.sh \
  --image /workspace/tianyi/models/ltx23_distilled_diffusers_i2v/bear.jpg \
  --prompt 'a brown bear in the water with a fish in its mouth' \
  --seed 42 --output /outputs/ltx23_distilled_diffusers_i2v/sample.mp4
```

## VBench I2V

The evaluator downloads the [15 reference images and prompts](../../../../evaluation/vbench_i2v/README.md) and generates a clip for each pair.
The archived clips contain 121 frames at 768 × 512 and 24 fps.

```bash
python3 evaluation/vbench_i2v/evaluate_MLU590.py --model ltx23_distilled_diffusers_i2v
```

The mean across ten dimensions was **0.834889** on MLU590 and **0.814110** on A100.
Per-dimension scores are in `outputs/ltx23_distilled_diffusers_i2v/vbench-i2v15-mlu590/vbench_metrics.json`.
