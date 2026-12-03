# CryptoGAN

Generate an unconditional 24×24 sprite on one A100. The launcher downloads the [original TensorFlow SavedModel](https://huggingface.co/huggan/crypto-gan/tree/f15a53dfc26030ce6b27599e57fbeb4f4893ac21) and writes both native RGBA and RGB on white.

```bash
tianyi/models/crypto_gan/run.sh --seed 42 --output-dir /outputs/crypto_gan
python3 -m evaluation.nouns.evaluate --model crypto_gan
```

The archived evaluation compared 10,000 generated sprites (seeds 42–10041) with 49,859 CC0 Nouns images at 32×32. [Nouns FID/KID](../../../evaluation/nouns/README.md) measures distance between collections and does not use a CryptoPunks holdout. The archived FID was **187.0874455** and KID was **0.2246294544 ± 0.0034969104**.
