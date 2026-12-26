# CryptoGAN on MetaX C500

CryptoGAN generates 24 × 24 pixel-art avatars from random noise. It
takes a seed and needs no text prompt. The launcher downloads the
[original SavedModel](https://huggingface.co/huggan/crypto-gan) and reads
its weights directly into a PyTorch generator. Only the first transposed
convolution uses TF32 rounding. The other layers run in FP32.

## Inference

Use the shared C500 image and set `MUXI_RENDER_DEVICE` to the assigned
render node. Each seed produces a transparent PNG in `rgba/` and a copy
on a white background in `rgb/`.

```sh
bash tianyi/platforms/MUXI_C500/crypto_gan/run.sh \
  --seed 42 --output-dir /outputs/crypto_gan
```

## Evaluation

The [Nouns evaluation](../../../../evaluation/nouns/README.md) compares
10,000 generated avatars with 49,859 unique CC0 Nouns images. It resizes
both collections to 32 × 32 and reports FID and KID using Inception
features. The reference collection differs from CryptoGAN's training data.

```sh
python3 -m evaluation.nouns.evaluate_MUXIC500 --model crypto_gan
```
