# SwiftVR on Ascend 910B

Restore a video at 4× resolution with [SwiftVR](https://huggingface.co/H-oliday/SwiftVR). The first run downloads the weights.

```sh
bash tianyi/platforms/Ascend_910B/swiftvr/run.sh --input /workspace/tianyi/models/swiftvr/compressed-road.mp4 --output /outputs/restored.mp4
```

The evaluation downloads the [REDS validation set](https://huggingface.co/datasets/snah/REDS) and scores 97 frames per sequence against 1280 × 704 top-left crops. Across 30 sequences, mean RGB PSNR was **22.22906 dB** and SSIM was **0.581944**.

```sh
python3 -m evaluation.reds_swiftvr.evaluate_ascend910b --model swiftvr
```
