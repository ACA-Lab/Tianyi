# R3GAN FFHQ 64 on Ascend 910B

Generate an image with the [EMA checkpoint](https://huggingface.co/brownvc/R3GAN-FFHQ-64x64/tree/feea49de185a0d47acff108fe0cacf0b3c827619).

```bash
bash tianyi/platforms/Ascend_910B/r3gan_ffhq64/run.sh --seed 42 --output-dir /outputs/r3gan_ffhq64
```

Measure full-sample KID against 63 Wikimedia Commons portrait crops.

```bash
python3 -m evaluation.commons_event_portraits.evaluate_ascend910b --model r3gan_ffhq64
```
