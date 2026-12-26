# FancyVideo I2V on MetaX C500

FancyVideo animates a reference image from a text prompt. It uses the
published FancyVideo checkpoint with CV-VAE and ResAdapter v2. The C500
launcher uses the same 768 × 768 resolution, 61 frames and 25 fps as A100.
[Published weights](https://huggingface.co/qihoo360/FancyVideo/tree/4b4b3e8f74e06b2dd815c0b17d87018774d789c8)

Use the shared C500 image and set `MUXI_RENDER_DEVICE`. The launcher downloads the weights.

Example input · [bear.jpg](../../../models/fancyvideo_i2v/bear.jpg)

```sh
bash tianyi/platforms/MUXI_C500/fancyvideo_i2v/run.sh \
  --image /workspace/tianyi/models/fancyvideo_i2v/bear.jpg \
  --prompt 'A bear fishing in a stream' \
  --seed 42 --output /outputs/fancyvideo.mp4
```

The evaluator uses the same 15 VBench-I2V image and prompt pairs as A100.
Using the same ten-dimension scorer, C500 scored **0.714431** and the
A100 clips scored **0.707997**.
[VBench-I2V dataset and evaluation](../../../../evaluation/vbench_i2v/README.md)

```sh
python3 -m evaluation.vbench_i2v.evaluate_MUXIC500 --model fancyvideo_i2v
```
