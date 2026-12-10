# LTX-2.3 Relight on MetaX C500

LTX-2.3 Relight edits a video's lighting to match a direction shown by a
reference ball in its upper-right corner. The workflow takes 33 frames
at 1280 × 704, uses eight Euler ancestral CFG++ steps at guidance 1,
and decodes the video with a FP32 CPU VAE.
[Relight adapter](https://modelscope.cn/models/Lightricks/LTX-2.3-22b-IC-LoRA-Relight)

## Inference

Build the shared C500 image and set `MUXI_RENDER_DEVICE`. Place the input
video with the light-reference ball under the host output directory.
The first run downloads the checkpoints. [C500 setup](../whitebox_cartoonizer/README.md)

```sh
bash tianyi/platforms/MUXI_C500/ltx23_relight/run.sh \
  --video /outputs/with-ball.mp4 \
  --prompt "relight the video to match the light-direction ball. hard directional sunlight from the right" \
  --seed 42 --output /outputs/relit.mp4
```

## Evaluation

The five-clip DAVIS synthetic relighting benchmark scored **17.514759 dB**
RGB PSNR and **0.654181** SSIM on C500. It compares generated videos against
synthetic exposure targets. [DAVIS evaluation](../../../../evaluation/davis_relight/README.md)

```sh
python3 -m evaluation.davis_relight.evaluate_MUXIC500 --model ltx23_relight
```
