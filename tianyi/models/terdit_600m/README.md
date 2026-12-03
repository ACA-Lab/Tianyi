# TerDiT 600M

Generate 256 × 256 ImageNet images from the 1,750,000-step ternary EMA weights. The single-rank sampler uses the author's class mapping, 50 diffusion steps, guidance 4 and the EMA VAE. The A100 implementation unpacks four 2-bit weights from each byte in most-significant-bit order and uses PyTorch RMSNorm. [TerDiT weights](https://huggingface.co/lucky-lance/TerDiT/tree/95795f0e2af93e93b8759b78dabd815d4a55efe3/600M_1750000) · [Author implementation](https://github.com/Lucky-Lance/TerDiT/tree/825f1f2d96544ba2558f5b2d765368670848ddfd)

```sh
bash tianyi/models/terdit_600m/run.sh --class-labels 207 --seed 42 --output-dir /outputs/terdit_600m
python3 evaluation/imagenet_class_fid/evaluate.py --model terdit_600m
```

The one-A100 TF32 run generated 100 images and obtained FID **162.542626** and KID **0.01801623** against 100 class-matched ImageNet validation photographs. The VAE weights and configuration match the ModelScope copy used for the recorded run. [Evaluation](../../../evaluation/imagenet_class_fid/README.md) · [EMA VAE](https://huggingface.co/stabilityai/sd-vae-ft-ema/tree/f04b2c4b98319346dad8c65879f680b1997b204a)
