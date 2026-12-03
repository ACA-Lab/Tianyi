# PixNerd XL/16 ImageNet

```bash
bash tianyi/models/pixnerd_xl_p16/run.sh --label 207 --output-dir /outputs/pixnerd_xl_p16
```

The original prediction entry point uses the 256-pixel EMA checkpoint with
100 Euler steps, guidance 3.5 and bfloat16 autocast.
[Author implementation](https://github.com/MCG-NJU/PixNerd/tree/6da060bd4b11a4a0ac2443a31b79701090e23c23)
[Checkpoint](https://huggingface.co/MCG-NJU/PixNerd-XL-P16-C2I/tree/edd8adfd6b2f433a02543094f331c9207f40b9db)
