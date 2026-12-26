# HuggingNFT HAPE Prime on MLU590

HAPE Prime is a Lightweight GAN for 256 × 256 ape portraits. Inference uses the published FP32 generator and one native MLU random generator per seed. [Checkpoint](https://huggingface.co/huggingnft/hapeprime/tree/69cd7bb08beef1f509219010692481dc6e2cf4d4)

```bash
bash tianyi/platforms/MLU_590/huggingnft_hapeprime/run.sh --seed 42 --count 1 --output-dir /outputs/huggingnft_hapeprime
```

```bash
python3 evaluation/nouns/evaluate_MLU590.py --model huggingnft_hapeprime
```

The evaluator samples 10,000 portraits in batches of 32 and scores their Inception features against the fixed Nouns collection. The archived FID was 396.4102 on MLU590 and 396.5261 on A100. [Reference data and scoring](../../../../evaluation/nouns/README.md)
