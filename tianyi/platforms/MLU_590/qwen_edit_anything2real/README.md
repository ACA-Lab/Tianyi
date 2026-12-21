# Qwen Edit 2511 Anything2Real on MLU590

[Qwen Edit 2511 Anything2Real](https://huggingface.co/lrzjason/Anything2Real/tree/b547e090d255ac10b190204c7868b03a61faf15e) renders illustrations as photographs with [Qwen-Image-Edit-2511](https://huggingface.co/Qwen/Qwen-Image-Edit-2511/tree/6f3ccc0b56e431dc6a0c2b2039706d7d26f22cb9). The runner loads the final patched A adapter at strength 0.8 and generates a 512 × 512 image in 12 steps with true CFG 4.

## Inference

Save the source image as `outputs/input.jpg`.
Run from the repository root. The launcher downloads the weights on first use.

```bash
tianyi/platforms/MLU_590/qwen_edit_anything2real/run.sh \
  --image /outputs/input.jpg \
  --prompt 'Render this illustration as a photograph in natural light.' --seed 42 --output /outputs/qwen_edit_anything2real/edit.png
```

## ImgEdit evaluation

The evaluator downloads the [ImgEdit benchmark and Judge](../../../../evaluation/imgedit/README.md), generates 50 edits and scores each one against its source. The benchmark uses the original 50 editing instructions.

```bash
python3 evaluation/imgedit/evaluate_MLU590.py --model qwen_edit_anything2real
```

The normalized Judge score was **0.710** on MLU590 and **0.726** on A100.
See `outputs/qwen_edit_anything2real/imgedit50-mlu590/metrics.json` for the aggregate and `raw_scores.jsonl` in the same directory for individual ratings.
