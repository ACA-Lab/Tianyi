# FlashPortrait on MLU590

[FlashPortrait](https://github.com/Francis-Rings/FlashPortrait/tree/32f01e74d031f9e616a594369931d3712f7de6d9)
animates a portrait using expressions from a driving video. The text prompt
describes the action. Two MLU590 cards share the sequence with Ulysses
and shard the transformer and text encoder with FSDP.

## Inference

Use the [shared MLU590 image](../../../../dockerfiles/README.md#mlu590-images).
The first run downloads
[FlashPortrait](https://huggingface.co/FrancisRing/FlashPortrait) and the
[Wan2.1 I2V 720P base](https://huggingface.co/Wan-AI/Wan2.1-I2V-14B-720P)
from the same revisions as the [A100 runner](../../../models/flashportrait/infer.py).

Example inputs · [portrait.jpg](../../../models/flashportrait/portrait.jpg) · [portrait-motion.mp4](../../../models/flashportrait/portrait-motion.mp4)

```bash
MLU_CARD=0 MLU_CARD2=1 bash tianyi/platforms/MLU_590/flashportrait/run.sh \
  --reference /workspace/tianyi/models/flashportrait/portrait.jpg \
  --driving /workspace/tianyi/models/flashportrait/portrait-motion.mp4 \
  --prompt 'A portrait with gentle camera movement' \
  --output /outputs/generated.mp4
```

The BF16 pipeline uses 30 denoising steps and seed 42. The author workflow
requests 49 frames and writes 48 frames at 512 × 512 and 25 fps.

## Evaluation

```bash
python3 evaluation/flashportrait_vbench/evaluate_MLU590.py --model flashportrait
```

The evaluator downloads the first author example and prepares the driving
clip with FFmpeg 4.4. It scores the video on the first card and writes
`vbench_metrics.json` under `outputs/flashportrait/vbench-mlu590/`. The mean
covers nine VBench dimensions. The example has no human-action label.
