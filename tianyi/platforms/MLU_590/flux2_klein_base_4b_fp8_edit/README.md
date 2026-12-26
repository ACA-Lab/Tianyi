# FLUX.2 Klein Base 4B FP8 on MLU590

FLUX.2 Klein Base 4B edits an RGB reference using a text instruction. The pipeline restores the FP8 transformer weights with their per-weight scales and runs in BF16. It produces 1024 × 1024 images with 50 steps and guidance 4.

Sign in to Hugging Face with access to the [FP8 checkpoint](https://huggingface.co/black-forest-labs/FLUX.2-klein-base-4b-fp8/tree/103db268c10d4d3921101b46057671f9ac460da6) and the [base pipeline components](https://huggingface.co/black-forest-labs/FLUX.2-klein-base-4B/tree/a3b4f4849157f664bdbc776fd7453c2783562f4d). The launcher downloads the pinned files.

Example input · [castle.jpg](../../../models/flux2_klein_base_4b_fp8_edit/castle.jpg)

```sh
TIANYI_OUTPUT_DIR="$PWD/outputs" tianyi/platforms/MLU_590/flux2_klein_base_4b_fp8_edit/run.sh \
  --image /workspace/tianyi/models/flux2_klein_base_4b_fp8_edit/castle.jpg \
  --prompt 'Turn the castle into a watercolor painting.' \
  --output /outputs/edit.png
```

```sh
python3 evaluation/imgedit/evaluate_MLU590.py --model flux2_klein_base_4b_fp8_edit
```

Evaluation downloads the ImgEdit benchmark, runs 50 edits, and writes the Judge results under `outputs/flux2_klein_base_4b_fp8_edit/imgedit50-mlu590/`.
