# Wan 2.2 I2Pee V4 on MLU590

This image-to-video workflow applies a V4 LoRA to each of the two FP16 Wan 2.2 experts at strength 1.0. UniPC runs 40 steps with CFG 5 and shift 7. The low-noise expert takes over after step 20. The MLU uses Flash Attention, with the small UniPC coefficient systems solved on CPU.

## Inference

The [A100 workflow](../../../models/wan22_i2pee_v4/workflow.json) uses the same [Hugging Face checkpoints](../../../models/wan22_i2pee_v4/config.json). The launcher downloads them on first use.

Example input · [bear.jpg](../../../models/wan22_i2pee_v4/bear.jpg)

```bash
bash tianyi/platforms/MLU_590/wan22_i2pee_v4/run.sh \
  --image /workspace/tianyi/models/wan22_i2pee_v4/bear.jpg \
  --prompt 'a brown bear in the water with a fish in its mouth' \
  --seed 42 --output /outputs/bear.mp4
```

The output contains 81 frames at 480 × 832 and 16 fps.

## Evaluation

```bash
python3 evaluation/vbench_i2v/evaluate_MLU590.py --model wan22_i2pee_v4
```

VBench I2V generates one video for each of 15 image and prompt pairs. The ten-dimension mean was 0.881779 on MLU590 and 0.880137 on A100.
