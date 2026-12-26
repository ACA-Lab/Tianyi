# CryptoGAN on MLU590

CryptoGAN generates 24×24 pixel sprites. The PyTorch port reads the original FP32 generator weights from the published TensorFlow SavedModel and uses the same NumPy seed sequence as A100. [Checkpoint](https://huggingface.co/huggan/crypto-gan/tree/f15a53dfc26030ce6b27599e57fbeb4f4893ac21)

## Inference

With the shared MLU590 image, run from the repository root. The command writes the native RGBA sprite and its RGB version composited on white.

```sh
bash tianyi/platforms/MLU_590/crypto_gan/run.sh --seed 42 --output-dir /outputs/crypto_gan
```

## Evaluation

The evaluator compares 10,000 sprites with 49,859 CC0 Nouns avatars on a 32×32 canvas. The archived MLU590 run recorded **FID 187.0282** and **KID 0.224528 ± 0.003495**. [Dataset and scoring](../../../../evaluation/nouns/README.md)

```sh
python3 evaluation/nouns/evaluate_MLU590.py --model crypto_gan
```
