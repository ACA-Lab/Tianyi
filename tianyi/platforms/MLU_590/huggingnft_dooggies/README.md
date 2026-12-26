# HuggingNFT Dooggies on MLU590

Dooggies is a Lightweight GAN that generates 256 × 256 dog-themed avatars. The inference launcher uses the same FP32 checkpoint, latent size and batch size as A100. [Checkpoint](https://huggingface.co/huggingnft/dooggies/tree/47e0f2f29e6839f79ba6858c581e01d0d4460f9d)

```bash
bash tianyi/platforms/MLU_590/huggingnft_dooggies/run.sh --seed 42 --count 1 --output-dir /outputs/huggingnft_dooggies
```

```bash
python3 evaluation/nouns/evaluate_MLU590.py --model huggingnft_dooggies
```

The evaluation samples 10,000 avatars from seeds starting at 42 and uses the fixed set of 49,859 Nouns reference images. The archived FID was 248.9641 on MLU590 and 248.4357 on A100. [Reference data and scoring](../../../../evaluation/nouns/README.md)
