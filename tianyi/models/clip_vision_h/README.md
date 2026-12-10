# CLIP ViT-H/14 Vision

The image-only encoder resizes RGB directly to 224 × 224 with bicubic interpolation, applies CLIP channel normalization and projects to 1,024 dimensions. One A100 encoded all 26 images in FP16, with FP32 normalization. The paired flower appeared at rank one for **18/26** photos. The Comfy-Org file matches the original wanabmeya FP16 checkpoint byte for byte. [Checkpoint](https://huggingface.co/Comfy-Org/Wan-2.1/tree/d6258323e18f14c60d37899da97ca555f3118259) · [iNaturalist evaluation](../../../evaluation/inaturalist_images/README.md)

Example input · [orchid.jpg](orchid.jpg)

```sh
bash tianyi/models/clip_vision_h/run.sh --image /workspace/tianyi/models/clip_vision_h/orchid.jpg --output /outputs/bench.npy
python3 evaluation/inaturalist_images/evaluate.py --model clip_vision_h
```
