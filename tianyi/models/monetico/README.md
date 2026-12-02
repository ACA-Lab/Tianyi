# Monetico

Monetico generates discrete image tokens with Meissonic's transformer and cosine masking scheduler. The A100 run used Monetico's CLIP text encoder, tokenizer, transformer and VQ decoder in FP16 at 512 × 512, with 50 steps, guidance scale 7.5 and a CPU generator. The pinned public release supplies the same component files used by the archived run. [Model release](https://huggingface.co/Collov-Labs/Monetico/tree/13db19e6858051bb3ec4eb375cf3605c0ff6ac51) · [Meissonic source](https://github.com/viiika/Meissonic/tree/a9de06ca8c02c467aec3da275605fc59380299e2) · [Generation settings](config.json)

```bash
bash tianyi/models/monetico/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/monetico/bench.png
```

Run all 100 GenEval prompts from the repository root. The archived score was **0.80625**, with 77 of 80 single-object prompts and 13 of 20 two-object prompts correct. [GenEval protocol](../../../evaluation/geneval/README.md)

```bash
python3 evaluation/geneval/evaluate.py --model monetico
```
