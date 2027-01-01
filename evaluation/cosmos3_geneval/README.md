# Cosmos3 GenEval

A100, MLU590 and MetaX C500 use the same 99 prompts from the first 100
[GenEval](https://github.com/djghosh13/geneval) rows. The [selection](protocol.py) omits row 74, which failed a native safety check.
The model checks both the input prompt and the output image on every run.

Seeds are `42 + original position`. The output folders use consecutive indices
`00000` through `00098`. For example, folder `00073` holds original position
74 with seed 116. GenEval averages the accuracy of the 79 single-object
prompts and the accuracy of the 20 two-object prompts with equal weight.

Run the corresponding command from the repository root. Use a separate output
directory for each platform. Add `--score-only` to score an existing batch
of 99 images and write `geneval_metrics.json`.

## A100

```sh
GPU_ID=0 python -m evaluation.cosmos3_geneval.evaluate
```

Generation uses CUDA 12.4 and scoring uses CUDA 11.7.

## MLU590

```sh
MLU_CARD=0 python3 evaluation/cosmos3_geneval/evaluate_MLU590.py --model cosmos3_super_t2i
```

## MetaX C500

Follow the [C500 setup](../../tianyi/platforms/MUXI_C500/cosmos3_super_t2i/README.md#inference).

```sh
python3 -m evaluation.cosmos3_geneval.evaluate_MUXIC500
```
