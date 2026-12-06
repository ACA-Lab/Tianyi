# HuggingNFT Mini Mutants on MLU590

Mini Mutants generates 256 × 256 mutant avatars with a Lightweight GAN. The launcher uses the original FP32 checkpoint and draws 256-dimensional noise on MLU590. [Checkpoint](https://huggingface.co/huggingnft/mini-mutants/tree/10e5e05cc8317b67f31080ecf6775c58b751d872)

```bash
bash tianyi/platforms/MLU_590/huggingnft_mini_mutants/run.sh --seed 42 --count 1 --output-dir /outputs/huggingnft_mini_mutants
```

```bash
python3 evaluation/nouns/evaluate_MLU590.py --model huggingnft_mini_mutants
```

The evaluation follows the A100 protocol with 10,000 samples, a batch size of 32 and 49,859 Nouns references. The archived FID was 141.6514 on MLU590 and 141.7526 on A100. [Reference data and scoring](../../../../evaluation/nouns/README.md)
