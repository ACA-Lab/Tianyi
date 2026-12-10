# LTX-2.3 ICEdit Insight on MetaX C500

LTX-2.3 ICEdit Insight restores detail in a video from a text instruction.
It uses the published FP8 checkpoint and the restoration adapter at strength
1.0. The shared inference settings generate 17 frames at 320 × 512 and 24 fps
using the five-step workflow schedule. [Checkpoint and adapter](https://huggingface.co/joyfox/LTX2.3-ICEdit-Insight/tree/4e81eeb7b3d5addf773668b7c3911f0a30ee891d)

Use the shared C500 image, set `MUXI_RENDER_DEVICE`, and put the source video
in the mounted output directory. The launcher downloads the model files.

```sh
bash tianyi/platforms/MUXI_C500/ltx23_iced_insight/run.sh \
  --video /outputs/input.mp4 --prompt 'Remove compression artifacts and restore fine detail.' \
  --seed 42 --output /outputs/restored.mp4
```

The evaluator prepares the same 15 lossless control videos from the VBench-I2V
reference images. The ten-dimension scores were **0.713584** on C500 and
**0.713633** for the A100 clips using the same evaluator.
[VBench-I2V dataset and evaluation](../../../../evaluation/vbench_i2v/README.md)

```sh
python3 -m evaluation.vbench_i2v.evaluate_MUXIC500 --model ltx23_iced_insight
```
