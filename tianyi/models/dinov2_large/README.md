# DINOv2 Large

The image processor reads RGB at the checkpoint resolution. DINOv2 runs in FP16 and normalizes the 1,024-dimensional final CLS token in FP32. The original A100 run used batches of eight and retrieved the matching taxon at rank one for **20/26** photos. [Checkpoint](https://huggingface.co/facebook/dinov2-large/tree/47b73eefe95e8d44ec3623f8890bd894b6ea2d6c) · [iNaturalist evaluation](../../../evaluation/inaturalist_images/README.md)

Example input · [orchid.jpg](orchid.jpg)

```sh
bash tianyi/models/dinov2_large/run.sh --image /workspace/tianyi/models/dinov2_large/orchid.jpg --output /outputs/bench.npy
python3 evaluation/inaturalist_images/evaluate.py --model dinov2_large
```
