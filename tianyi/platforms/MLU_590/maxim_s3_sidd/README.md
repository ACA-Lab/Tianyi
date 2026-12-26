# MAXIM S-3 SIDD on MLU590

Google's MAXIM S-3 SIDD removes noise from photos. Both platforms
resize the input to 256 × 256 RGB, scale pixels to [0, 1] and save the
final stage's output. On MLU590 the 54 antialiased resizes accumulate
rows and columns in TensorFlow's FP32 order.

## Inference

The first run downloads the [SIDD SavedModel](https://huggingface.co/google/maxim-s3-denoising-sidd/tree/141a836202bc55ec1a669f85307a560a1b045fb9)
and caches the converted ONNX graph. PyTorch runs the graph on the MLU.

Example input · [bench-noisy.png](../../../models/maxim_s3_sidd/bench-noisy.png)

```bash
bash tianyi/platforms/MLU_590/maxim_s3_sidd/run.sh \
  --image /workspace/tianyi/models/maxim_s3_sidd/bench-noisy.png \
  --output /outputs/maxim_s3_sidd/denoised.png
```

## Evaluation

```bash
python3 evaluation/imgedit/evaluate_MLU590.py --model maxim_s3_sidd
```

MAXIM takes only the image. [ImgEdit Judge](../../../../evaluation/imgedit/README.md)
uses each editing instruction to score the denoised result. Across 50
images the mean was **2.21/5 (0.442)** on MLU590 and **2.26/5 (0.452)**
on A100. This measures instruction alignment on ImgEdit.
