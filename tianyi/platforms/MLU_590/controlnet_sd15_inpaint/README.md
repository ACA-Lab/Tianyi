# ControlNet 1.1 Inpaint on MLU590

[ControlNet 1.1 Inpaint](https://huggingface.co/lllyasviel/control_v11p_sd15_inpaint/tree/c96e03a807e64135568ba8aecb66b3a306ec73bd) uses Stable Diffusion 1.5 to regenerate the full 512 × 512 image. The runner creates a white mask covering the entire canvas and sets every control pixel to −1. It uses 20 DDIM steps, guidance 7.5 and ControlNet scale 0.5.

## Inference

Save the source image as `outputs/input.jpg`.
Run from the repository root. The launcher downloads the weights on first use.

```bash
tianyi/platforms/MLU_590/controlnet_sd15_inpaint/run.sh \
  --image /outputs/input.jpg \
  --prompt 'Replace the sky with pink sunset clouds.' --seed 42 --output /outputs/controlnet_sd15_inpaint/edit.png
```

## ImgEdit evaluation

The evaluator downloads the [ImgEdit benchmark and Judge](../../../../evaluation/imgedit/README.md), generates 50 edits and scores each one against its source. The full-frame mask is also used for all benchmark edits.

```bash
python3 evaluation/imgedit/evaluate_MLU590.py --model controlnet_sd15_inpaint
```

The normalized Judge score was **0.470** on MLU590 and **0.450** on A100.
See `outputs/controlnet_sd15_inpaint/imgedit50-mlu590/metrics.json` for the aggregate and `raw_scores.jsonl` in the same directory for individual ratings.
