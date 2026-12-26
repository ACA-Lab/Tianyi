# R3GAN FFHQ 64 on MetaX C500

The [R3GAN EMA checkpoint](https://huggingface.co/brownvc/R3GAN-FFHQ-64x64) generates 64 × 64 portraits from Gaussian noise. Both launchers use the authors’ PyTorch reference operators and a NumPy random generator seeded per image.

Build the [shared C500 image](../../../../dockerfiles/Dockerfile_MUXIC500) and set `MUXI_RENDER_DEVICE` to the allocated render node.

```sh
bash tianyi/platforms/MUXI_C500/r3gan_ffhq64/run.sh --seed 42 --output-dir /outputs/r3gan_ffhq64
```

The [evaluation](../../../../evaluation/commons_event_portraits/README.md) compares 100 outputs with 63 public Wikimedia portrait crops. The archived full-sample KID was 0.221385 on C500 and 0.220046 on A100.

```sh
python3 -m evaluation.commons_event_portraits.evaluate_MUXIC500
```
