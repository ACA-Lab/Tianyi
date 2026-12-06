# PixNerd XL/16 on MLU590

PixNerd XL/16 generates 256 × 256 images conditioned on ImageNet classes. The MLU590 runner uses the EMA checkpoint with 100 Euler steps and BF16 autocast.

## Inference

Pass the numeric ImageNet class with `--label`. The command writes one image under `outputs/pixnerd/`.

```sh
tianyi/platforms/MLU_590/pixnerd_xl_p16/run.sh \
  --label 207 --output-dir /outputs/pixnerd
```

## Evaluation

The evaluator generates one image for each of 100 fixed classes and compares them with class-matched ImageNet references. It saves FID and KID in `outputs/pixnerd_xl_p16/imagenet100-mlu590/metrics.json`.

```sh
python3 evaluation/imagenet100/evaluate_MLU590.py --model pixnerd_xl_p16
```
