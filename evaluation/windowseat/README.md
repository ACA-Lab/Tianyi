# WindowSeat reflection removal evaluation

The [authors' evaluation](https://github.com/huawei-bayerlab/windowseat-reflection-removal/tree/e5ccbebd583ba53f385092ff5cb02898f1645709) uses [Nature](https://github.com/ZhenboSong/RobustSIRR), [Real20](https://github.com/mingcv/YTMT-Strategy/releases/tag/data), and [SIR2-500](https://sir2data.github.io/). The evaluation downloads the datasets, runs the five splits in the authors' order, and writes PSNR, SSIM, MS-SSIM, and LPIPS to `metrics.json`. The primary result is PSNR weighted across the three SIR2-500 splits.

On A100, allocate two devices and run:

```sh
GPU_ID=0,1 python3 -m evaluation.windowseat.evaluate
```

On MetaX C500, build the [shared image](../../dockerfiles/Dockerfile_MUXIC500) and set `MUXI_RENDER_DEVICE` and `MUXI_SECOND_RENDER_DEVICE` to the allocated render nodes.

```sh
python3 -m evaluation.windowseat.evaluate_MUXIC500 --output-dir outputs/windowseat
```

Both platforms use BF16, 768-pixel short-edge tiles, batch size 2, and seed 42.
