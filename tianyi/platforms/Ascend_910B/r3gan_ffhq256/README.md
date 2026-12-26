# R3GAN FFHQ 256 on Ascend 910B

Generate an image with the [EMA checkpoint](https://huggingface.co/brownvc/R3GAN-FFHQ-256x256/tree/e7531a7070ab263b406e6b1d746638046cde741e).

```bash
bash tianyi/platforms/Ascend_910B/r3gan_ffhq256/run.sh --seed 42 --output-dir /outputs/r3gan_ffhq256
```

Measure full-sample KID against 63 Wikimedia Commons portrait crops.

```bash
python3 -m evaluation.commons_event_portraits.evaluate_ascend910b --model r3gan_ffhq256
```
