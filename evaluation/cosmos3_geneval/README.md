# Cosmos3 GenEval

```bash
GPU_ID=0 python -m evaluation.cosmos3_geneval.evaluate
```

The archived A100 run scored 0.99375 on the first 100 prompts of [GenEval](https://github.com/djghosh13/geneval). This subset covers single-object and two-object prompts. The evaluator keeps their original order and uses seeds 42–141, CUDA 12.4 for generation and CUDA 11.7 for GenEval scoring.

The archive combines 99 samples generated with the native prompt check and one recovered sample at zero-based position 73. The output of the recovered fixture goes through the native output check after decoding. Add `--score-only` to evaluate existing images and write `geneval_metrics.json`.
