# LTX-2.3 Dev on MLU590

[LTX-2.3 Dev](https://huggingface.co/Lightricks/LTX-2.3/tree/c1521179de480464f366a98a9d9b2acc4cc097b9) turns a still image into video with sound. The 22B Dev workflow uses the Gemma FP4 text encoder and 15 Euler steps at CFG 4. The image conditioning strength is 0.7.

## Inference

The runner downloads the pinned weights and uses the [A100 workflow](../../../models/ltx23_image_to_video/workflow.json).

Example input · [bear.jpg](../../../models/ltx23_image_to_video/bear.jpg)

```bash
bash tianyi/platforms/MLU_590/ltx23_image_to_video/run.sh \
  --image /workspace/tianyi/models/ltx23_image_to_video/bear.jpg \
  --prompt 'a brown bear in the water with a fish in its mouth' \
  --seed 42 --output /outputs/ltx23_image_to_video/sample.mp4
```

## VBench I2V

The evaluator downloads the [15 reference images and prompts](../../../../evaluation/vbench_i2v/README.md) and generates a clip for each pair.
The archived clips contain 121 frames at 960 × 544 and 24 fps.

```bash
python3 evaluation/vbench_i2v/evaluate_MLU590.py --model ltx23_image_to_video
```

The mean across ten dimensions was **0.865259** on MLU590 and **0.861837** on A100.
Per-dimension scores are in `outputs/ltx23_image_to_video/vbench-i2v15-mlu590/vbench_metrics.json`.
