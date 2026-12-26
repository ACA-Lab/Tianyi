# LTX-2 Eat on MLU590

[LTX-2 Eat](https://huggingface.co/kabachuha/ltx2-eat/tree/999b0a645d2c6802272caeeb5118b5a3bab332f3) animates a subject eating. The workflow applies the Eat LoRA at strength 1 to LTX-2 19B FP8, samples for eight steps at CFG 4 and decodes the clip on CPU.

## Inference

The runner downloads the pinned weights and uses the [A100 workflow](../../../models/ltx2_eat/workflow.json).

Example input · [bear.jpg](../../../models/ltx2_eat/bear.jpg)

```bash
bash tianyi/platforms/MLU_590/ltx2_eat/run.sh \
  --image /workspace/tianyi/models/ltx2_eat/bear.jpg \
  --prompt 'a brown bear in the water with a fish in its mouth' \
  --seed 42 --output /outputs/ltx2_eat/sample.mp4
```

## VBench I2V

The evaluator downloads the [15 reference images and prompts](../../../../evaluation/vbench_i2v/README.md) and generates a clip for each pair.
The archived clips contain 65 frames at 512 × 512 and 24 fps.

```bash
python3 evaluation/vbench_i2v/evaluate_MLU590.py --model ltx2_eat
```

The mean across ten dimensions was **0.717056** on MLU590 and **0.732558** on A100.
Per-dimension scores are in `outputs/ltx2_eat/vbench-i2v15-mlu590/vbench_metrics.json`.
