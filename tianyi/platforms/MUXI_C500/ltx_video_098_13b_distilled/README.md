# LTX-Video 0.9.8 13B Distilled on MetaX C500

LTX-Video animates a reference image from a text prompt. Its two-stage
workflow uses eight Euler ancestral steps at 768 × 512, then a spatial
upscaler and four refinement steps to produce 97 frames at 1280 × 852
and 24 fps. [Published checkpoint and upscaler](https://huggingface.co/Lightricks/LTX-Video/tree/8984fa25007f376c1a299016d0957a37a2f797bb)

## Inference

Build the shared C500 image and set `MUXI_RENDER_DEVICE`. The launcher downloads
the model weights on first use. [C500 setup](../whitebox_cartoonizer/README.md)

Example input · [bear.jpg](../../../models/ltx_video_098_13b_distilled/bear.jpg)

```sh
bash tianyi/platforms/MUXI_C500/ltx_video_098_13b_distilled/run.sh \
  --image /workspace/tianyi/models/ltx_video_098_13b_distilled/bear.jpg \
  --prompt 'a brown bear in the water with a fish in its mouth' \
  --seed 42 --output /outputs/ltx098.mp4
```

## Evaluation

The evaluator uses the 15 fixed VBench I2V prompts, original reference
JPEGs, and seeds 42–56. It scores ten VBench I2V dimensions.
[VBench I2V evaluation](../../../../evaluation/vbench_i2v/README.md)

```sh
python3 -m evaluation.vbench_i2v.evaluate_MUXIC500 --model ltx_video_098_13b_distilled
```
