# TurboWan 2.2 A14B on MetaX C500

[TurboWan](https://huggingface.co/TurboDiffusion/TurboWan2.2-I2V-A14B-720P)
animates an image with two INT8 experts for high and low noise levels.
The [shared A100 configuration](../../../models/turbowan22_a14b_i2v/config.json)
uses four ODE steps and sparse linear attention with a top-k ratio of 0.1.
The adaptive 720p setting preserves the image aspect ratio.

Build the [shared C500 image](../../../../dockerfiles/Dockerfile_MUXIC500)
and set `MUXI_RENDER_DEVICE` to the assigned render node. The first run downloads both experts
and the [Wan VAE, UMT5 encoder and tokenizer](https://huggingface.co/Wan-AI/Wan2.1-T2V-1.3B).

Example input · [bear.jpg](../../../models/turbowan22_a14b_i2v/bear.jpg)

```bash
tianyi/platforms/MUXI_C500/turbowan22_a14b_i2v/run.sh \
  --image /workspace/tianyi/models/turbowan22_a14b_i2v/bear.jpg \
  --prompt 'A bear fishing in a stream' \
  --seed 42 --output /outputs/turbowan.mp4
```

[VBench I2V](../../../../evaluation/vbench_i2v/README.md) uses 15 images
and seeds 42–56. Each clip contains 81 frames at 960 × 960 and 16 fps.
The CPU evaluator averaged 0.77532 on C500 and 0.79579 on A100 across
ten dimensions.

```bash
python3 -m evaluation.vbench_i2v.evaluate_MUXIC500 --model turbowan22_a14b_i2v
```
