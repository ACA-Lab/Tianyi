# SwiftVR

SwiftVR restores a low-resolution video at 4× scale. C500 uses the same BF16
weights, PyTorch SDPA, 24-frame streaming chunks and zero overlap as A100.
[Published weights](https://huggingface.co/H-oliday/SwiftVR/tree/743ed2530c550764905400f38eb6cc41af5abc80)

Use the shared C500 image and set `MUXI_RENDER_DEVICE` to the allocated card's
render node. The launcher downloads the weights on first use.

```sh
TIANYI_ASSET_DIR=/path/to/videos bash tianyi/platforms/MUXI_C500/swiftvr/run.sh \
  --input /assets/clip.mp4 --output /outputs/restored.mp4
```

The REDS validation evaluator compares 97 restored frames per sequence
against the matching 1280 × 704 reference crops. The C500 archive scored
22.42473 dB RGB PSNR and 0.58082643 RGB SSIM across all 30 sequences.
[Dataset and evaluation](../../../../evaluation/reds_swiftvr/README.md)

```sh
python3 -m evaluation.reds_swiftvr.evaluate_MUXIC500
```
