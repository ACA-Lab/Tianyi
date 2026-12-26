# Live2Diff on MetaX C500

Live2Diff translates a video into the style described by a text prompt. It uses
depth estimates and cached temporal attention to keep the scene consistent as it
processes frames. C500 uses PyTorch attention with the same motion checkpoint,
full VAE, and four LCM timesteps as A100.
[Live2Diff weights](https://huggingface.co/Leoxing/Live2Diff/tree/0e6801b3e805e37a6e27f99aa9e8ee6574d748c6)

Use the shared C500 image, set `MUXI_RENDER_DEVICE` to the allocated render node,
and put your source video in the mounted output directory. The launcher downloads
the pinned weights on first use and saves the result at 512 × 512 and 16 fps.

```sh
bash tianyi/platforms/MUXI_C500/live2diff/run.sh \
  --video /outputs/car.mp4 --prompt 'watercolor illustration of a car driving along a mountain road' \
  --seed 42 --output /outputs/watercolor.gif
```

The edge retention evaluation downloads the public 49-frame car clip and compares
44 paired input and output frames. [Evaluation protocol](../../../../evaluation/live2diff_edge/README.md)

```sh
python3 -m evaluation.live2diff_edge.evaluate_MUXIC500 --model live2diff
```
