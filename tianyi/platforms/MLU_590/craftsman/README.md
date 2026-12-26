# CraftsMan on MLU590

[CraftsMan](https://github.com/HKUST-SAIL/CraftsMan3D/tree/f87d6a54ef7e818581b1c97a2aa962dc731306a0) reconstructs a 3D mesh from one image. It uses CLIP and DINOv2 image features to guide shape diffusion. The MLU590 entry runs in FP32 with 25 DDIM steps, guidance 7.5 and marching cubes depth 7. It keeps the input background.

## Inference

The first run downloads the [checkpoint and configuration](https://huggingface.co/craftsman3d/craftsman/tree/df4ddf7544cc2e75c5d24cb8605d8e91f0fa4abc) and the CLIP and DINOv2 configuration files from Hugging Face. The OBJ mesh is written to `outputs/mug.obj`.

Example input · [mug.png](../../../models/craftsman/mug.png)

```bash
bash tianyi/platforms/MLU_590/craftsman/run.sh \
  --image /workspace/tianyi/models/craftsman/mug.png --output /outputs/mug.obj \
  --seed 417
```

## GSO

```bash
python3 evaluation/gso_craftsman/evaluate_MLU590.py --model craftsman
```

The evaluator fetches 30 Google Scanned Objects renders and resets the seed to 417 for each mesh. It scores the 27 objects with verified reference transforms. Each surface contributes 10,000 points for trimmed ICP and symmetric squared Chamfer distance. See `outputs/craftsman/gso_craftsman/metrics.json` for per-object scores and their mean.
