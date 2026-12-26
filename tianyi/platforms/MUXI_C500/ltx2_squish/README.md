# LTX-2 Squish on MetaX C500

LTX-2 Squish animates a reference image with a squashing effect. The
shared A100 workflow uses the 19B FP8 checkpoint and applies the
distilled LoRA to the denoiser and text projection. It generates
65 frames at 512 × 512 and 24 fps using eight steps and CFG 4.
[Adapter weights](https://huggingface.co/ovi054/LTX-2-19b-Squish-LoRA/tree/70efbe5e6a3c87ff2dfe8f7ddea5d05185092c07) ·
[Workflow](../../../models/ltx2_squish/workflow.json)

Build the [shared C500 image](../../../../dockerfiles/Dockerfile_MUXIC500) and set `MUXI_RENDER_DEVICE` to the assigned card's render node.

Example input · [bear.jpg](../../../models/ltx2_squish/bear.jpg)

```sh
tianyi/platforms/MUXI_C500/ltx2_squish/run.sh \
  --image /workspace/tianyi/models/ltx2_squish/bear.jpg \
  --prompt 'a brown bear in the water with a fish in its mouth' \
  --seed 42 --output /outputs/squish.mp4
```

[VBench-I2V](../../../../evaluation/vbench_i2v/README.md) scores ten
dimensions across the same 15 single-image inputs, prompts and seeds
as on A100.

```sh
python3 -m evaluation.vbench_i2v.evaluate_MUXIC500 --model ltx2_squish
```
