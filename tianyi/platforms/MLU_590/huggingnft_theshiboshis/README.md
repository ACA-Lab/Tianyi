# HuggingNFT The Shiboshis on MLU590

The Shiboshis is a Lightweight GAN that generates 128 × 128 dog-themed avatars. It runs the published generator in FP32 on MLU590. [Checkpoint](https://huggingface.co/huggingnft/theshiboshis/tree/dbac8d64f7a967254c2dd377e76c706249913dd3)

```bash
bash tianyi/platforms/MLU_590/huggingnft_theshiboshis/run.sh --seed 42 --count 1 --output-dir /outputs/huggingnft_theshiboshis
```

```bash
python3 evaluation/nouns/evaluate_MLU590.py --model huggingnft_theshiboshis
```

The evaluation generates 10,000 samples in batches of 32 and resizes them to 256 × 256 for comparison with 49,859 Nouns avatars. The archived FID was 330.5804 on MLU590 and 329.8737 on A100. [Reference data and scoring](../../../../evaluation/nouns/README.md)
