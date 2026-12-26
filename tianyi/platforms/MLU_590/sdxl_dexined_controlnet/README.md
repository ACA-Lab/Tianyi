# SDXL DexiNed Soft-Edge ControlNet on MLU590

SargeZT's ControlNet generates a 512 × 512 image from a DexiNed soft-edge map and a caption. It uses the same SDXL weights, 30 Euler ancestral steps and guidance 7.5 as A100. [ControlNet weights](https://huggingface.co/SargeZT/controlnet-sd-xl-1.0-softedge-dexined/tree/8d5a5ada1875299b771016abc6fa583245095b21)

## Inference

Example input · [soft-edges.png](../../../models/sdxl_dexined_controlnet/soft-edges.png)

```bash
bash tianyi/platforms/MLU_590/sdxl_dexined_controlnet/run.sh \
  --image /workspace/tianyi/models/sdxl_dexined_controlnet/soft-edges.png \
  --prompt 'A wooden bench in a park' \
  --seed 42 --output /outputs/giraffes.png
```

## Evaluation

```bash
python3 evaluation/coco_control/evaluate_MLU590.py --model sdxl_dexined_controlnet
```

The evaluator downloads the 25 COCO validation images and uses the same DexiNed BIPED weights for both the source and generated images. It reports mean edge F1 with a two-pixel tolerance.
