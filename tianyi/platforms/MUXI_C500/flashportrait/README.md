# FlashPortrait on MetaX C500

[FlashPortrait](https://github.com/Francis-Rings/FlashPortrait) animates a portrait using a driving video and a text prompt. The runner downloads [FlashPortrait](https://huggingface.co/FrancisRing/FlashPortrait) and [Wan2.1 I2V](https://huggingface.co/Wan-AI/Wan2.1-I2V-14B-720P) from Hugging Face and runs 30 BF16 steps at 512×512 on two C500 GPUs.

Set `MUXI_RENDER_DEVICES` to the two allocated render nodes, separated by a comma.

Example inputs · [portrait.jpg](../../../models/flashportrait/portrait.jpg) · [portrait-motion.mp4](../../../models/flashportrait/portrait-motion.mp4)

```bash
tianyi/platforms/MUXI_C500/flashportrait/run.sh \
  --reference /workspace/tianyi/models/flashportrait/portrait.jpg \
  --driving /workspace/tianyi/models/flashportrait/portrait-motion.mp4 \
  --prompt 'A portrait with gentle camera movement' \
  --output /outputs/generated.mp4
```

To prepare the author's first example, generate the video and score it on [nine VBench dimensions](../../../../evaluation/flashportrait_vbench/), run

```bash
python -m evaluation.flashportrait_vbench.evaluate_MUXIC500
```
