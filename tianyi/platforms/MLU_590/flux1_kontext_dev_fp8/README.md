# FLUX.1 Kontext Dev FP8 on MLU590

[6chan’s FLUX.1 Kontext checkpoint](https://huggingface.co/6chan/flux1-kontext-dev-fp8/tree/0f93f8921068e0136987d3e5dae1cd7fee2753d8) edits an image from a text instruction using the original Kontext resolution selection. The launcher downloads the FP8 checkpoint from Hugging Face and the pinned base components from ModelScope. Denoising runs in BF16 with 20 Euler steps, the simple schedule and guidance 2.5.

## Inference

Example input · [castle.jpg](../../../models/flux1_kontext_dev_fp8/castle.jpg)

```bash
tianyi/platforms/MLU_590/flux1_kontext_dev_fp8/run.sh \
  --image /workspace/tianyi/models/flux1_kontext_dev_fp8/castle.jpg \
  --prompt 'Turn the castle into a watercolor painting.' \
  --seed 42 --output /outputs/edit.png
```

## Evaluation

```bash
python3 evaluation/imgedit/evaluate_MLU590.py --model flux1_kontext_dev_fp8
```

The evaluation uses the same 50 ImgEdit images, instructions and scorer weights as the A100 run.
