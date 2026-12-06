# DINOv2 Large on MLU590

DINOv2 Large encodes an image as a 1,024-dimensional CLS embedding. The encoder runs in FP16 and normalizes the output in FP32. [Checkpoint](https://huggingface.co/facebook/dinov2-large/tree/47b73eefe95e8d44ec3623f8890bd894b6ea2d6c)

```bash
bash tianyi/platforms/MLU_590/dinov2_large/run.sh --image /outputs/orchid.jpg --output /outputs/orchid.npy
```

```bash
python3 evaluation/inaturalist_images/evaluate_MLU590.py --model dinov2_large
```

The evaluation uses 26 iNaturalist photos across 13 taxa. Each photo queries the other 25, with its same-taxon photo as the matching result. [Dataset and scoring](../../../../evaluation/inaturalist_images/README.md)
