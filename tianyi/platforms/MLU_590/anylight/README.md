# AnyLight (M001144)

MLU runs the BF16 Qwen 2511 model with CPU offload, the AnyLight adapter and the eight-step Lightning adapter.

```bash
bash tianyi/platforms/MLU_590/anylight/run.sh --image /outputs/preview.png /outputs/lighting.png --prompt 'Apply the lighting from image 2 to image 1.' --output /outputs/edited.png
python3 evaluation/anylight_relighting/evaluate_MLU590.py --model anylight
```

Evaluation downloads HY3D-Bench and Blender, then recreates the 50 reference pairs. Pass `--dataset-dir` with the original `inputs/material_preview` and `references/blender_cycles` directories to reproduce the archived input set. The archived ImgEdit Judge score was **0.734**. Results record which reference set was used.
