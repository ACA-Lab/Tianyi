# Depth Anything 3 Nested Giant-Large 1.1

[DA3NESTED-GIANT-LARGE-1.1](https://huggingface.co/depth-anything/DA3NESTED-GIANT-LARGE-1.1)
predicts metric depth from an RGB image. The inference entry downloads the
nested checkpoint from Hugging Face and uses BF16 autocast at a processing
resolution of 504.

## Inference

Run with an image under the repository. The output is a NumPy depth map in
metres.

```bash
bash tianyi/platforms/MLU_590/da3_nested_giant_large/run.sh \
  --image /workspace/input.png --output /outputs/depth.npy
```

## Evaluation

```bash
python3 evaluation/nyuv2_metric_depth/evaluate_MLU590.py --model da3_nested_giant_large
```

The evaluator downloads the labeled NYUv2 MAT file and official test split.
It measures raw metric depth on the first 100 test frames, without scaling
the predictions to match the references.
