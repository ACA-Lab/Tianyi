# PixNerd XL/16 ImageNet

PixNerd generates a 256 × 256 image from an ImageNet class label. Both platforms use the published EMA checkpoint, BF16 autocast, 100 Euler steps and guidance 3.5 from timestep 0.1 through 1.0. C500 uses the eager execution path from the acceptance run. [Author implementation](https://github.com/MCG-NJU/PixNerd/tree/6da060bd4b11a4a0ac2443a31b79701090e23c23) · [Published checkpoint](https://huggingface.co/MCG-NJU/PixNerd-XL-P16-C2I/tree/edd8adfd6b2f433a02543094f331c9207f40b9db)

Use the shared C500 image and set `MUXI_RENDER_DEVICE` to the allocated card's render node. The launcher downloads the checkpoint from Hugging Face on first use.

```sh
bash tianyi/platforms/MUXI_C500/pixnerd_xl_p16/run.sh \
  --label 207 --seed 42 --output-dir /outputs/pixnerd
```

The separate evaluator uses the same 100 validation classes and seeds as A100. The archived Clean-FID values were 174.836 on C500 and 173.822 on A100. [Dataset and evaluation](../../../../evaluation/imagenet100/README.md)

```sh
python3 -m evaluation.imagenet100.evaluate_MUXIC500
```
