# REDS sequence 027 video super-resolution

```sh
python3 evaluation/reds_seedvr/evaluate.py
```

The evaluator downloads frames 00000000 through 00000099 from the official 4× bicubic validation input and sharp reference for sequence 027. The low-resolution frames are 320 × 180 and the reference frames are 1280 × 720. [REDS](https://seungjunnah.github.io/Datasets/reds.html) · [Public archives](https://huggingface.co/datasets/snah/REDS/tree/62dc25d16e6f43d2214f1b365023abda86f7a0ae)

Both checkpoints use five-frame windows with stride four. The seeds are 42–66 in window order. The final window repeats frame 99 once for padding. Stitching keeps the first prediction at each shared boundary and drops the padded output.

The evaluator saves the restored frames and per-frame RGB PSNR and SSIM for both checkpoints. All pixels contribute, and SSIM uses a 7 × 7 uniform window with sample covariance. The primary score is the arithmetic mean of the 100 standard-checkpoint PSNR values. The recorded run used one A100 per checkpoint. The launcher evaluates the checkpoints in sequence on one A100.
