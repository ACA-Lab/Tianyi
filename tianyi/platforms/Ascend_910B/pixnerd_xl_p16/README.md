# PixNerd XL/16 on Ascend 910B

Generate a 256 × 256 image with the [EMA checkpoint](https://huggingface.co/MCG-NJU/PixNerd-XL-P16-C2I), 100 Euler steps and guidance 3.5.

```sh
bash tianyi/platforms/Ascend_910B/pixnerd_xl_p16/run.sh --label 207 --seed 42 --output-dir /outputs/pixnerd
```

Compute Clean-FID and KID against [100 ImageNet validation images](https://huggingface.co/datasets/benjamin-paine/imagenet-1k-256x256). The evaluator downloads both validation shards and checks each reference image.

```sh
python3 -m evaluation.imagenet100.evaluate_ascend910b --model pixnerd_xl_p16
```
