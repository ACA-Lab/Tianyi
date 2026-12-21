# LongCat-Image-Edit on MLU590

[LongCat-Image-Edit](https://huggingface.co/meituan-longcat/LongCat-Image-Edit/tree/7b54ef423aa7854be7861600024be5c56ab7875a) edits an RGB image from a text instruction. The BF16 pipeline chooses the output size from the input and runs 50 steps at guidance 4.5 with an empty negative prompt.

## Inference

Save the source image as `outputs/input.jpg`.
Run from the repository root. The launcher downloads the weights on first use.

```bash
tianyi/platforms/MLU_590/longcat_image_edit/run.sh \
  --image /outputs/input.jpg \
  --prompt 'Change the color of the coat to dark blue.' --seed 42 --output /outputs/longcat_image_edit/edit.png
```

## ImgEdit evaluation

The evaluator downloads the [ImgEdit benchmark and Judge](../../../../evaluation/imgedit/README.md), generates 50 edits and scores each one against its source. The benchmark uses the original 50 instructions with seeds 42 through 91.

```bash
python3 evaluation/imgedit/evaluate_MLU590.py --model longcat_image_edit
```

The normalized Judge score was **0.800** on MLU590 and **0.790** on A100.
See `outputs/longcat_image_edit/imgedit50-mlu590/metrics.json` for the aggregate and `raw_scores.jsonl` in the same directory for individual ratings.
