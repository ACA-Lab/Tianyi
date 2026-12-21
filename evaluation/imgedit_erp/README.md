# ImgEdit panorama outpainting

The benchmark downloads [ImgEdit](https://huggingface.co/datasets/sysuyy/ImgEdit)
and projects the [50 fixed images](../imgedit/samples.json) onto green
2048 × 1024 canvases with a 30° horizontal field of view. Both platforms use
the same instruction and seeds 42–91.

## MetaX C500

Follow the [Klein 9B setup](../../tianyi/platforms/MUXI_C500/klein_9b_360_erp_outpaint/README.md#inference)
and run from the repository root. Evaluation prepares its own inputs.

```sh
python3 -m evaluation.imgedit_erp.evaluate_MUXIC500 --model klein_9b_360_erp_outpaint
```

The ImgEdit Judge compares each projected input with its panorama and scores
instruction compliance, visual seamlessness and physical consistency. The
benchmark rounds each three-score mean and the overall mean to two decimals,
then divides by five. The C500 run scored 4.22/5 (0.844) and the A100 run
scored 4.05/5 (0.810).

Use `--phase prepare`, `--phase generate` or `--phase score` to run one stage.
The default output directory is
`outputs/klein_9b_360_erp_outpaint/imgedit_erp50_muxic500/`.
See `raw_scores.jsonl` for individual responses and `metrics.json` for the summary.

## A100

```sh
python3 -m evaluation.imgedit_erp.evaluate --model klein_9b_360_erp_outpaint
```
