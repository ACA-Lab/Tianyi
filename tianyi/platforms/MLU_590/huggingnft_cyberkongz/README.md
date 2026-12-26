# HuggingNFT CyberKongz on MLU590

This Lightweight GAN generates 256 × 256 CyberKongz-style portraits. It uses the published FP32 generator and native MLU noise with one seed per sample. [Checkpoint](https://huggingface.co/huggingnft/cyberkongz/tree/87809a0e65e69a2d567f4a2041ad10b1278b09f6)

```bash
bash tianyi/platforms/MLU_590/huggingnft_cyberkongz/run.sh --seed 42 --count 1 --output-dir /outputs/huggingnft_cyberkongz
```

```bash
python3 evaluation/nouns/evaluate_MLU590.py --model huggingnft_cyberkongz
```

The evaluator generates 10,000 portraits in batches of 32 and compares them with the same 49,859 Nouns avatars used on A100. It reports FID and KID from Inception pool3 features on a 256 × 256 canvas. The archived FID was 253.5491 on MLU590 and 253.3549 on A100. [Reference data and scoring](../../../../evaluation/nouns/README.md)
