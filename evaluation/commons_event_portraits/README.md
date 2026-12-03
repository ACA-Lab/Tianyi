# Wikimedia event portraits

```sh
GPU_ID=0 python3 evaluation/clean_fid/evaluate.py --model ncsnpp_ffhq_256
```

The evaluator downloads the frozen Wikimedia thumbnails and applies each recorded crop box before resizing to 256 × 256 with OpenCV area interpolation. The [reference manifest](references.json) includes the source pages, authors, and licenses.

Clean-FID 0.1.35 extracts Inception pool3 features on CPU. The reported KID uses the full 100 generated and 63 reference feature sets with a cubic polynomial kernel and removes same-image diagonal terms. The reference set is a small collection of public-event portraits dated 2023–2024 according to Wikimedia metadata.
