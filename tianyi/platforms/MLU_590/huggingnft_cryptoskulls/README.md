# HuggingNFT CryptoSkulls on MLU590

CryptoSkulls is a Lightweight GAN that generates 256 × 256 skull avatars from 256-dimensional noise. It loads the same FP32 generator checkpoint as A100. [Checkpoint](https://huggingface.co/huggingnft/cryptoskulls/tree/24eb420cbc0e8a87956aefbcd3ab43c32fc56fad)

```bash
bash tianyi/platforms/MLU_590/huggingnft_cryptoskulls/run.sh --seed 42 --count 1 --output-dir /outputs/huggingnft_cryptoskulls
```

```bash
python3 evaluation/nouns/evaluate_MLU590.py --model huggingnft_cryptoskulls
```

The evaluator generates 10,000 images in batches of 32 and compares their Inception features with 49,859 Nouns avatars on a 256 × 256 canvas. The archived FID was 174.0904 on MLU590 and 174.8667 on A100. [Reference data and scoring](../../../../evaluation/nouns/README.md)
