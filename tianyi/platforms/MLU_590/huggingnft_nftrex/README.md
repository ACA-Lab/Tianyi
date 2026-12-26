# HuggingNFT NFTREX on MLU590

NFTREX generates pixel-art NFT avatars using the published HuggingNFT GAN. The A100 and MLU590 evaluations generate one image per forward call with independent per-image seeds. [Checkpoint](https://huggingface.co/huggingnft/nftrex/tree/9100d0f5f3c0f29f5b516e521394ac52598b080a)

```bash
bash tianyi/platforms/MLU_590/huggingnft_nftrex/run.sh --seed 42 --count 1 --output-dir /outputs/huggingnft_nftrex
```

```bash
python3 evaluation/nouns/evaluate_MLU590.py --model huggingnft_nftrex
```

The evaluation scores 10,000 generated images against the 49,859 Nouns references using the same pinned Inception model. [Reference data and scoring](../../../../evaluation/nouns/README.md)
