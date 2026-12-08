# ZipMo on Pexels

The evaluation uses ten fixed videos and their original track annotations. It predicts four 64-frame tracks per query condition at 1, 2, 4, 8 and 16 pokes, with 50 sampling steps and seed 43. The primary metric is the authors' Min_MSE at four pokes. [Author evaluation data](https://drive.google.com/drive/folders/1ddt4gPIbfnvnARRjL1YdWYpGS0J3tASN) · [Frozen files](files.csv)

```sh
python3 -m evaluation.zipmo_pexels.evaluate
```

On MetaX C500, build the shared image and set `MUXI_RENDER_DEVICE` to the allocated render node. The C500 evaluator downloads the same clips and annotations and scores the predictions with the same author code.

```sh
python3 -m evaluation.zipmo_pexels.evaluate_MUXIC500
```

Pass `--score-only` to score an existing `results.pt` in the output directory. [C500 inference](../../tianyi/platforms/MUXI_C500/zipmo_sparse/README.md)
