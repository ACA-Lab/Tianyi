# HuggingNFT Trippy Toadz on MLU590

Trippy Toadz is a Lightweight GAN for 256 × 256 toad avatars. The launcher uses the pinned FP32 generator with a 256-dimensional latent. [Checkpoint](https://huggingface.co/huggingnft/trippytoadznft/tree/41a967dbf0c0f9e00495b728b1159e3dbb4498dd)

```bash
bash tianyi/platforms/MLU_590/huggingnft_trippytoadznft/run.sh --seed 42 --count 1 --output-dir /outputs/huggingnft_trippytoadznft
```

```bash
python3 evaluation/nouns/evaluate_MLU590.py --model huggingnft_trippytoadznft
```

The evaluator uses the same seeds, batch size of 32 and 49,859 Nouns references as the A100 run. The archived FID was 322.8343 on MLU590 and 323.3345 on A100. [Reference data and scoring](../../../../evaluation/nouns/README.md)
