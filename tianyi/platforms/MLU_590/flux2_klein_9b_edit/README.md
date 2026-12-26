# FLUX.2 Klein 9B on MLU590

[FLUX.2 Klein 9B](https://huggingface.co/black-forest-labs/FLUX.2-klein-9B/tree/92196c8e11f7b6cf2b7493e037d8c5345c559216) edits a reference photo from a text instruction. Accept the model terms on Hugging Face and run `hf auth login` on the host before the first download.

## Inference

Example input · [castle.jpg](../../../models/flux2_klein_9b_edit/castle.jpg)

```bash
bash tianyi/platforms/MLU_590/flux2_klein_9b_edit/run.sh \
  --image /workspace/tianyi/models/flux2_klein_9b_edit/castle.jpg \
  --prompt 'Turn the castle into a watercolor painting.' \
  --seed 42 --output /outputs/klein.png
```

The MLU runs the BF16 pipeline and returns idle components to host memory. The [shared settings](../../../models/flux2_klein_9b_edit/config.json) produce a 1024 × 1024 image in four steps with guidance 1.0.

## ImgEdit

```bash
python3 evaluation/imgedit/evaluate_MLU590.py --model flux2_klein_9b_edit
```

[ImgEdit](../../../../evaluation/imgedit/README.md) uses 50 image and instruction pairs with seeds 42–91. The normalized Judge scores were **0.790** on MLU590 and **0.788** on A100.

Results go to `outputs/flux2_klein_9b_edit/imgedit50-mlu590/metrics.json`.
