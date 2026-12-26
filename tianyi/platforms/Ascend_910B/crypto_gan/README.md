# CryptoGAN on Ascend 910B

Generate a 24 × 24 sprite with [CryptoGAN](https://huggingface.co/huggan/crypto-gan). The generator saves the original RGBA image and an RGB copy on white.

```bash
bash tianyi/platforms/Ascend_910B/crypto_gan/run.sh --seed 42 --output-dir /outputs/crypto_gan
```

Compare 10,000 sprites with 49,859 [Nouns images](../../../../evaluation/nouns/) at 32 × 32.

```bash
python3 -m evaluation.nouns.evaluate_ascend910b --model crypto_gan
```
