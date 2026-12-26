# HuggingNFT CryptoPunks on MLU590

This Lightweight GAN generates 128 × 128 pixel-art portraits from 256-dimensional noise. The launcher downloads the same checkpoint used on A100 and runs the generator in FP32. [Checkpoint](https://huggingface.co/huggingnft/cryptopunks/tree/009f3dd9148d7878c259a1a76a8568250551a962)

```bash
bash tianyi/platforms/MLU_590/huggingnft_cryptopunks/run.sh --seed 42 --count 1 --output-dir /outputs/huggingnft_cryptopunks
```

```bash
python3 evaluation/nouns/evaluate_MLU590.py --model huggingnft_cryptopunks
```

The evaluator generates 10,000 samples in batches of 32 and compares them with 49,859 Nouns avatars. It resizes both sets to 256 × 256 with nearest-neighbour interpolation. The archived FID was 193.7683 on MLU590 and 195.0345 on A100. [Reference data and scoring](../../../../evaluation/nouns/README.md)
