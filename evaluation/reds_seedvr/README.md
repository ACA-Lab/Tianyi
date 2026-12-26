# REDS sequence 027 video super-resolution

```sh
python3 evaluation/reds_seedvr/evaluate.py
```

The evaluator downloads frames 00000000 through 00000099 from the official 4× bicubic validation input and sharp reference for sequence 027. The low-resolution frames are 320 × 180 and the reference frames are 1280 × 720. [REDS](https://seungjunnah.github.io/Datasets/reds.html) · [Public archives](https://huggingface.co/datasets/snah/REDS/tree/62dc25d16e6f43d2214f1b365023abda86f7a0ae)

Both checkpoints use five-frame windows with stride four. The seeds are 42–66 in window order. The final window repeats frame 99 once for padding. Stitching keeps the first prediction at each shared boundary and drops the padded output.

The evaluator saves the restored frames and per-frame RGB PSNR and SSIM for both checkpoints. All pixels contribute, and SSIM uses a 7 × 7 uniform window with sample covariance. The primary score is the arithmetic mean of the 100 standard-checkpoint PSNR values. The recorded run used one A100 per checkpoint. The launcher evaluates the checkpoints in sequence on one A100.

## SeedVR2 Video Upscaler 7B on MetaX C500

```sh
python3 -m evaluation.reds_seedvr.evaluate_MUXIC500
```

Set `MUXI_RENDER_DEVICE` to the allocated render node. The evaluator packs the
100 low-resolution frames into a lossless 24 fps clip and passes it through the
[SeedVR2 standalone video runner](../../tianyi/platforms/MUXI_C500/seedvr2_comfy/README.md).
It writes per-frame scores and averages RGB PSNR and SSIM across the full clip.
The archived C500 result was 21.3583 dB PSNR and 0.58754 SSIM, compared with
21.1142 dB and 0.58212 on A100 using the same video runner and settings.

## SeedVR2 7B standard checkpoint on MetaX C500

Follow the [C500 setup](../../tianyi/platforms/MUXI_C500/seedvr2_7b/README.md).
The standard checkpoint uses the same 25 five-frame windows and seeds 42–66
as the A100 run. The evaluator averages RGB PSNR and SSIM over all 100 frames
without cropping. The C500 run scored 20.5582 dB and 0.56439, compared with
20.4678 dB and 0.55790 on A100.

```sh
python3 -m evaluation.reds_seedvr.evaluate_MUXIC500 --model seedvr2_7b
```
