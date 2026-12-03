# Spectral Forcing JiT-700M

Generate a 256 × 256 image from an ImageNet class label. The sampler uses the first EMA from the 60-epoch checkpoint, 50 Heun steps, BF16 autocast and CFG 2.9 over the interval 0.1–1.0. [Checkpoint](https://huggingface.co/weepiess2383/Spectral_Forcing/tree/e79fff1674b9d1dbee3ad61ceb16b5b7995dcd44) · [Author implementation](https://github.com/WeichenFan/Spectral_Forcing/tree/32ab16849f72625bebc05a9ebeca5acda45b2ea0)

```sh
bash tianyi/models/spectral_forcing_700m/run.sh --class-labels 207 --seed 42 --output-dir /outputs/spectral_forcing
python3 evaluation/imagenet_class_fid/evaluate.py --model spectral_forcing_700m
```

The original one-A100 run scored FID **179.794687** and KID **0.00663432** across 100 generated images and 100 class-matched ImageNet validation photographs. [Evaluation](../../../evaluation/imagenet_class_fid/README.md)
