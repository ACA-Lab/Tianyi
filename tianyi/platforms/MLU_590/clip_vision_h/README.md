# CLIP Vision ViT-H/14 on MLU590

The [FP16 vision checkpoint](https://huggingface.co/Comfy-Org/Wan-2.1/blob/d6258323e18f14c60d37899da97ca555f3118259/split_files/clip_vision/clip_vision_h.safetensors) maps a 224 × 224 RGB image to a normalized 1,024-dimensional embedding.

```sh
bash tianyi/platforms/MLU_590/clip_vision_h/run.sh --image /outputs/orchid.jpg --output /outputs/orchid.npy
```

```sh
python3 evaluation/inaturalist_images/evaluate_MLU590.py --model clip_vision_h
```

The benchmark ranks 26 public iNaturalist photos by cosine similarity and measures how often the matching species appears at rank one or in the top five. [Dataset and scoring](../../../../evaluation/inaturalist_images/README.md)
