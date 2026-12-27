# TerDiT 600M on Ascend 910B

Generate a 256 × 256 image in 50 steps. The runner downloads the [ternary EMA checkpoint](https://huggingface.co/lucky-lance/TerDiT/tree/main/600M_1750000) and [VAE](https://huggingface.co/stabilityai/sd-vae-ft-ema).

```sh
bash tianyi/platforms/Ascend_910B/terdit_600m/run.sh --class-labels 207 --seed 42 --output-dir /outputs/terdit
```

Compute Clean-FID and KID on the [100-class ImageNet subset](../../../../evaluation/imagenet_class_fid/).

```sh
python3 -m evaluation.imagenet_class_fid.evaluate_ascend910b --model terdit_600m
```
