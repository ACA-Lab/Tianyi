# Karlo v1 Alpha

The archived A100 benchmark used Karlo’s image-embedding prior, decoder and both super-resolution networks in FP16. It used 25 prior steps at guidance scale 4, 50 decoder steps at guidance scale 7.5 and 7 super-resolution steps. Both super-resolution stages used a 512 × 512 canvas and the generation used a seeded CPU generator. [Model release](https://huggingface.co/kakaobrain/karlo-v1-alpha/tree/5ee45298e0956749e621bcb30c799a0b599afa83) · [Generation settings](config.json)

```bash
bash tianyi/models/karlo_v1_alpha/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/karlo_v1_alpha/bench.png
```

Run all 100 GenEval prompts from the repository root. The archived score was **0.66875**, with 75 of 80 single-object prompts and 8 of 20 two-object prompts correct. [GenEval protocol](../../../evaluation/geneval/README.md)

```bash
python3 evaluation/geneval/evaluate.py --model karlo_v1_alpha
```
