# CogView4 6B

The archived A100 benchmark used CogView4 in BF16 with model CPU offload, VAE slicing and VAE tiling. It generated 1024 × 1024 images with 50 flow-matching Euler steps, guidance scale 3.5 and a seeded CPU generator. [Model release](https://huggingface.co/zai-org/CogView4-6B/tree/63a52b7f6dace7033380cd6da14d0915eab3e6b5) · [Generation settings](config.json)

```bash
bash tianyi/models/cogview4_6b/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/cogview4_6b/bench.png
```

Run all 100 GenEval prompts from the repository root. The archived score was **0.9**, with 80 of 80 single-object prompts and 16 of 20 two-object prompts correct. [GenEval protocol](../../../evaluation/geneval/README.md)

```bash
python3 evaluation/geneval/evaluate.py --model cogview4_6b
```
