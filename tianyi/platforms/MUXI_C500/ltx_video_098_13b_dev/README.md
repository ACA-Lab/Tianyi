# LTX-Video 0.9.8 13B Dev on MetaX C500

LTX-Video generates a video from a reference image and text prompt. The Dev
workflow uses 30 gradient-estimation steps at 768 × 512 and 12 refinement
steps after upscaling. It writes 97 frames at 1280 × 852 and 24 fps.
[Published checkpoint and upscaler](https://huggingface.co/Lightricks/LTX-Video/tree/8984fa25007f376c1a299016d0957a37a2f797bb)

## Inference

Build the shared C500 image and set `MUXI_RENDER_DEVICE`. The first run downloads
the weights. [C500 setup](../whitebox_cartoonizer/README.md)

Example input · [bear.jpg](../../../models/ltx_video_098_13b_dev/bear.jpg)

```sh
bash tianyi/platforms/MUXI_C500/ltx_video_098_13b_dev/run.sh \
  --image /workspace/tianyi/models/ltx_video_098_13b_dev/bear.jpg \
  --prompt 'a brown bear in the water with a fish in its mouth' \
  --seed 42 --output /outputs/ltx098-dev.mp4
```

## Evaluation

The 15-prompt VBench I2V run scored **0.829647** on C500 and **0.830635**
on A100. It uses the original reference JPEGs and seeds 42–56.
[VBench I2V evaluation](../../../../evaluation/vbench_i2v/README.md)

```sh
python3 -m evaluation.vbench_i2v.evaluate_MUXIC500 --model ltx_video_098_13b_dev
```
