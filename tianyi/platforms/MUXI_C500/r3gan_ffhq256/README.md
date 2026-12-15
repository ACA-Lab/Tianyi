# R3GAN FFHQ 256 on MetaX C500

[R3GAN FFHQ 256](https://huggingface.co/brownvc/R3GAN-FFHQ-256x256) generates a 256 × 256 portrait from Gaussian noise. The C500 launcher uses the same EMA generator, NumPy seeds and PyTorch reference operators as the A100 launcher.

Build the [shared C500 image](../../../../dockerfiles/Dockerfile_MUXIC500) and set `MUXI_RENDER_DEVICE` to the allocated render node. The first run downloads the checkpoint from Hugging Face.

```sh
bash tianyi/platforms/MUXI_C500/r3gan_ffhq256/run.sh --seed 42 --output-dir /outputs/r3gan_ffhq256
```

The [event portrait evaluation](../../../../evaluation/commons_event_portraits/README.md) computes full-sample KID on 100 generated portraits and 63 Wikimedia Commons crops.

```sh
python3 -m evaluation.commons_event_portraits.evaluate_MUXIC500 --model r3gan_ffhq256
```
