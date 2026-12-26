# FLUX.2 Klein Base 9B on MLU590

[FLUX.2 Klein Base 9B](https://huggingface.co/black-forest-labs/FLUX.2-klein-base-9B) edits a reference image from a text instruction. The [shared configuration](../../../models/flux2_klein_base_9b_edit/config.json) runs 50 steps with guidance 4 at 1024 × 1024. The pipeline moves each component to the MLU as needed for BF16 inference.

## Inference

Sign in to Hugging Face with access to the model. The launcher downloads the pinned revision.

Example input · [castle.jpg](../../../models/flux2_klein_base_9b_edit/castle.jpg)

```bash
bash tianyi/platforms/MLU_590/flux2_klein_base_9b_edit/run.sh \
  --image /workspace/tianyi/models/flux2_klein_base_9b_edit/castle.jpg \
  --prompt 'Turn the castle into a watercolor painting.' \
  --seed 42 --output /outputs/sunset.png
```

## Evaluation

```bash
python3 evaluation/imgedit/evaluate_MLU590.py --model flux2_klein_base_9b_edit
```

[ImgEdit](../../../../evaluation/imgedit/README.md) runs 50 edits with seeds 42–91. The normalized Judge mean was **0.758** on MLU590 and **0.770** on A100.
