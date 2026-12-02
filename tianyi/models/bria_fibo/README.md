# FIBO

Accept Bria’s terms on the Hugging Face model page and sign in with the authorized account before running the gated release. The archived A100 run used the FIBO transformer and SmolLM3 encoder in BF16 with the original prompts. It generated 1024 × 1024 images with 50 flow-matching steps, guidance scale 5 and a seeded CUDA generator. [Model release](https://huggingface.co/briaai/FIBO/tree/7c7e00ca081f6cd24bbbd745d13cc214484c9199) · [Generation settings](config.json)

```bash
bash tianyi/models/bria_fibo/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/bria_fibo/bench.png
```

Run all 100 GenEval prompts from the repository root. The archived score was **0.725**, with 68 of 80 single-object prompts and 12 of 20 two-object prompts correct. [GenEval protocol](../../../evaluation/geneval/README.md)

```bash
python3 evaluation/geneval/evaluate.py --model bria_fibo
```
