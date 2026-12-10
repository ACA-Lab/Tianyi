# FLUX.2 Klein Base 9B FP8 on MLU590

FLUX.2 Klein Base 9B edits an RGB reference using a text instruction. The pipeline restores the FP8 transformer weights with their per-weight scales and runs in BF16. It produces 1024 × 1024 images with 50 steps and guidance 4.

Place the source image at `outputs/input.jpg`. Sign in to Hugging Face with access to the [FP8 checkpoint](https://huggingface.co/black-forest-labs/FLUX.2-klein-base-9b-fp8/tree/5fe9c6fba7d9726cf82304f4986c51144ae5c2d7) and the [base pipeline components](https://huggingface.co/black-forest-labs/FLUX.2-klein-base-9B/tree/32773329fbe7e81a90ef971740e8ba4b0364ecf3). The launcher downloads the pinned files.

```sh
TIANYI_OUTPUT_DIR="$PWD/outputs" tianyi/platforms/MLU_590/flux2_klein_base_9b_fp8_edit/run.sh \
  --image /outputs/input.jpg --prompt "Turn it into a watercolor" --output /outputs/edit.png
```

```sh
python3 evaluation/imgedit/evaluate_MLU590.py --model flux2_klein_base_9b_fp8_edit
```

Evaluation downloads the ImgEdit benchmark, runs 50 edits, and writes the Judge results under `outputs/flux2_klein_base_9b_fp8_edit/imgedit50-mlu590/`.
