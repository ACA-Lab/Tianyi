# LTX-Video 0.9.7 Depth IC-LoRA on MLU590

[LTX-Video 0.9.7 Depth IC-LoRA](https://huggingface.co/Lightricks/LTX-Video-ICLoRA-depth-13b-0.9.7/tree/d66e00210d13c37ea36b93d57efca10a41c2245f) uses depth to guide motion. Depth Anything V2 Small runs on CPU and repeats one depth map for 17 frames. The 13B model uses that clip as its visual input and samples for 30 Euler steps at CFG 3.

## Inference

The runner downloads the pinned weights and uses the [A100 workflow](../../../models/ltx097_depth_control/workflow.json).

Example input · [bear.jpg](../../../models/ltx097_depth_control/bear.jpg)

```bash
bash tianyi/platforms/MLU_590/ltx097_depth_control/run.sh \
  --image /workspace/tianyi/models/ltx097_depth_control/bear.jpg \
  --prompt 'a brown bear in the water with a fish in its mouth' \
  --seed 42 --output /outputs/ltx097_depth_control/sample.mp4
```

## VBench I2V

This is a static-depth proxy for video control. The evaluator downloads the [15 reference images and prompts](../../../../evaluation/vbench_i2v/README.md) and generates a clip for each pair.
The archived clips contain 17 frames at 896 × 512 and 24 fps.

```bash
python3 evaluation/vbench_i2v/evaluate_MLU590.py --model ltx097_depth_control
```

The mean across ten dimensions was **0.693387** on MLU590 and **0.692225** on A100.
Per-dimension scores are in `outputs/ltx097_depth_control/vbench-i2v15-mlu590/vbench_metrics.json`.
