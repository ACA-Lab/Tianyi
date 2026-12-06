# HuggingNFT CryptoAdz on MLU590

This Lightweight GAN generates 128 × 128 CryptoAdz-style avatars from 256-dimensional noise. It uses the same FP32 generator weights and 32-image batch size as A100. [Checkpoint](https://huggingface.co/huggingnft/cryptoadz-by-gremplin/tree/4961183b1e0e1ba58f81233556a1c89b35c3cdb7)

```bash
bash tianyi/platforms/MLU_590/huggingnft_cryptoadz/run.sh --seed 42 --count 1 --output-dir /outputs/huggingnft_cryptoadz
```

```bash
python3 evaluation/nouns/evaluate_MLU590.py --model huggingnft_cryptoadz
```

The evaluator generates 10,000 avatars and compares them with the frozen set of 49,859 Nouns avatars. Both sets are resized to 256 × 256 with nearest-neighbour interpolation before feature extraction. The archived MLU590 FID was 255.5359, compared with 255.6773 on A100. [Reference data and scoring](../../../../evaluation/nouns/README.md)
