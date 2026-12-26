# FLUX.2 Multi-Angles LoRA v2 on MLU590

[FLUX.2 Multi-Angles LoRA v2](https://huggingface.co/lovis93/Flux-2-Multi-Angles-LoRA-v2/tree/16098eba70ba42d9da780a7974259930782c144c) changes the camera viewpoint with the 72-pose adapter at strength 1 on [FLUX.2-dev](https://huggingface.co/black-forest-labs/FLUX.2-dev/tree/26afe3a78bb242c0a8bb181dcc8937bb16e5c66c). It resizes the reference to 512 × 512 and samples for 20 steps at guidance 4.

## Inference

Save the source image as `outputs/input.jpg`. Accept the FLUX.2-dev license on Hugging Face and export `HF_TOKEN` before running.
Run from the repository root. The launcher downloads the weights on first use.

```bash
tianyi/platforms/MLU_590/flux2_multi_angles_v2/run.sh \
  --image /outputs/input.jpg \
  --prompt 'Move the camera to the left for a side view.' --seed 42 --output /outputs/flux2_multi_angles_v2/edit.png
```

## ImgEdit evaluation

The evaluator downloads the [ImgEdit benchmark and Judge](../../../../evaluation/imgedit/README.md), generates 50 edits and scores each one against its source. The benchmark uses the original editing instructions, including tasks unrelated to camera motion.

```bash
python3 evaluation/imgedit/evaluate_MLU590.py --model flux2_multi_angles_v2
```

The normalized Judge score was **0.764** on MLU590 and **0.760** on A100.
See `outputs/flux2_multi_angles_v2/imgedit50-mlu590/metrics.json` for the aggregate and `raw_scores.jsonl` in the same directory for individual ratings.
