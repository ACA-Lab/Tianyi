# Playground v2 512px Base

The archived A100 run used the full SDXL pipeline in FP16 and its Euler ancestral scheduler. It generated 512 × 512 images with 50 steps, guidance scale 7.5, an empty negative prompt and a seeded CPU generator. [Model release](https://huggingface.co/playgroundai/playground-v2-512px-base/tree/c89d27faa6c9c6cf393dbec85dd7df4a34f5399a) · [Generation settings](config.json)

```bash
bash tianyi/models/playground_v2_512px_base/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/playground_v2_512px_base/bench.png
```

Run all 100 GenEval prompts from the repository root. The archived score was **0.7875**, with 78 of 80 single-object prompts and 12 of 20 two-object prompts correct. [GenEval protocol](../../../evaluation/geneval/README.md)

```bash
python3 evaluation/geneval/evaluate.py --model playground_v2_512px_base
```
