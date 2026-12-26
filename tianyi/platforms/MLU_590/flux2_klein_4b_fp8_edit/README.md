# FLUX.2 Klein 4B FP8 on MLU590

[FLUX.2 Klein 4B FP8](https://huggingface.co/black-forest-labs/FLUX.2-klein-4b-fp8) edits an image from a text instruction. The loader applies the checkpoint's weight scales and runs the transformer in BF16. The [shared settings](../../../models/flux2_klein_4b_fp8_edit/config.json) use four steps and guidance 1 at 1024 × 1024.

## Inference

The first run downloads the FP8 checkpoint and [Klein 4B pipeline components](https://huggingface.co/black-forest-labs/FLUX.2-klein-4B) from Hugging Face.

Example input · [castle.jpg](../../../models/flux2_klein_4b_fp8_edit/castle.jpg)

```bash
bash tianyi/platforms/MLU_590/flux2_klein_4b_fp8_edit/run.sh \
  --image /workspace/tianyi/models/flux2_klein_4b_fp8_edit/castle.jpg \
  --prompt 'Turn the castle into a watercolor painting.' \
  --seed 42 --output /outputs/edit.png
```

## Evaluation

```bash
python3 evaluation/imgedit/evaluate_MLU590.py --model flux2_klein_4b_fp8_edit
```

[ImgEdit](../../../../evaluation/imgedit/README.md) runs 50 edits with seeds 42–91. The normalized Judge mean was **0.788** on MLU590 and **0.806** on A100.
