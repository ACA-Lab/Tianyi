# HuggingNFT NFTREX on MLU590

NFTREX is a Lightweight GAN for dinosaur avatars. It keeps the checkpoint's native 1024 × 1024 output and generates with the same FP32 weights and latent size as A100. [Checkpoint](https://huggingface.co/huggingnft/nftrex/tree/9100d0f5f3c0f29f5b516e521394ac52598b080a)

```bash
bash tianyi/platforms/MLU_590/huggingnft_nftrex/run.sh --seed 42 --count 1 --output-dir /outputs/huggingnft_nftrex
```

```bash
python3 evaluation/nouns/evaluate_MLU590.py --model huggingnft_nftrex
```

The evaluation produces 10,000 samples in batches of 32. It resizes generated images and the 49,859 Nouns references to 256 × 256 for feature extraction. The archived FID was 198.8868 on MLU590 and 198.8450 on A100. [Reference data and scoring](../../../../evaluation/nouns/README.md)
