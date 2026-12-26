# LTX-2 Inflate It on MLU590

[LTX-2 Inflate It](https://huggingface.co/kabachuha/ltx2-inflate-it/tree/19757ee504ca8f115a72e7ecc85101433bc09678) makes the subject of a photo swell like a balloon. The runner adds the trigger `infl4t3 it` to the prompt. The 19B FP8 workflow takes eight steps at CFG 4 and decodes on CPU.

## Inference

The runner downloads the pinned weights and uses the [A100 workflow](../../../models/ltx2_inflate/workflow.json).

Example input · [bear.jpg](../../../models/ltx2_inflate/bear.jpg)

```bash
bash tianyi/platforms/MLU_590/ltx2_inflate/run.sh \
  --image /workspace/tianyi/models/ltx2_inflate/bear.jpg \
  --prompt 'a brown bear in the water with a fish in its mouth' \
  --seed 42 --output /outputs/ltx2_inflate/sample.mp4
```

## VBench I2V

The evaluator downloads the [15 reference images and prompts](../../../../evaluation/vbench_i2v/README.md) and generates a clip for each pair.
The archived clips contain 121 frames at 576 × 320 and 24 fps.

```bash
python3 evaluation/vbench_i2v/evaluate_MLU590.py --model ltx2_inflate
```

The mean across ten dimensions was **0.798181** on MLU590 and **0.800328** on A100.
Per-dimension scores are in `outputs/ltx2_inflate/vbench-i2v15-mlu590/vbench_metrics.json`.
