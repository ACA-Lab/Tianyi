# MAXIM S-3 SIDD

Denoise an RGB image with the final stage of the [Google MAXIM SIDD SavedModel](https://huggingface.co/google/maxim-s3-denoising-sidd/tree/141a836202bc55ec1a669f85307a560a1b045fb9). The A100 run used TensorFlow 2.17.1, FP32 and 256 × 256 output.

Example input · [bench-noisy.png](bench-noisy.png)

```bash
bash tianyi/models/maxim_s3_sidd/run.sh --image /workspace/tianyi/models/maxim_s3_sidd/bench-noisy.png --output /outputs/denoised.png
```

```bash
python3 evaluation/imgedit/evaluate.py --model maxim_s3_sidd
```

The SavedModel takes only an image. ImgEdit50 gives the editing instruction to the Judge when scoring the denoised output. The archived transfer-test mean was **2.26/5**, normalized to **0.452**, with 12 Judge score-order violations. This score measures alignment with the ImgEdit instructions. The SIDD denoising benchmark uses paired noisy and clean images.
