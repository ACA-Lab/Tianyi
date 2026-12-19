# Cosmos3 GenEval

```bash
GPU_ID=0 python -m evaluation.cosmos3_geneval.evaluate
```

The archived A100 run scored 0.99375 on the first 100 prompts of [GenEval](https://github.com/djghosh13/geneval). This subset covers single-object and two-object prompts. The evaluator keeps their original order and uses seeds 42–141, CUDA 12.4 for generation and CUDA 11.7 for GenEval scoring.

The archive combines 99 samples generated with the native prompt check and one recovered sample at zero-based position 73. The output of the recovered fixture goes through the native output check after decoding. Add `--score-only` to evaluate existing images and write `geneval_metrics.json`.

## MetaX C500

Follow the [C500 setup](../../tianyi/platforms/MUXI_C500/cosmos3_super_t2i/README.md#inference)
and run from the repository root. Add `--score-only` to reuse the 99 images.

```sh
python3 -m evaluation.cosmos3_geneval.evaluate_MUXIC500
```

The paired comparison includes only samples that went through both native
safety checks on both platforms. It excludes the recovered A100 sample at
zero-based position 73. Seeds remain `42 + original position`, so position
74 uses seed 116. The CPU scorer averages accuracy over the 79 single-object
and 20 two-object prompts with equal weight for each group.

| Paired subset | Single object | Two objects | GenEval |
| --- | ---: | ---: | ---: |
| A100 | 78/79 | 20/20 | 0.99367 |
| C500 | 78/79 | 19/20 | 0.96867 |
