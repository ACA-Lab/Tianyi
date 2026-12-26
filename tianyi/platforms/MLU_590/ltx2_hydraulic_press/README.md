# LTX-2 Hydraulic Press on MLU590

[LTX-2 Hydraulic Press](https://huggingface.co/kabachuha/ltx2-hydraulic-press/tree/8039a35f20c2133969ed32b92af397b5f36d81d6) animates a hydraulic press crushing an object. The 19B FP8 workflow uses the adapter at strength 1, eight steps and CFG 4. The VAE decodes the clip on CPU.

## Inference

The runner downloads the pinned weights and uses the [A100 workflow](../../../models/ltx2_hydraulic_press/workflow.json).

Example input · [bear.jpg](../../../models/ltx2_hydraulic_press/bear.jpg)

```bash
bash tianyi/platforms/MLU_590/ltx2_hydraulic_press/run.sh \
  --image /workspace/tianyi/models/ltx2_hydraulic_press/bear.jpg \
  --prompt 'a brown bear in the water with a fish in its mouth' \
  --seed 42 --output /outputs/ltx2_hydraulic_press/sample.mp4
```

## VBench I2V

The evaluator downloads the [15 reference images and prompts](../../../../evaluation/vbench_i2v/README.md) and generates a clip for each pair.
The archived clips contain 121 frames at 576 × 320 and 24 fps.

```bash
python3 evaluation/vbench_i2v/evaluate_MLU590.py --model ltx2_hydraulic_press
```

The mean across ten dimensions was **0.843523** on MLU590 and **0.840442** on A100.
Per-dimension scores are in `outputs/ltx2_hydraulic_press/vbench-i2v15-mlu590/vbench_metrics.json`.
