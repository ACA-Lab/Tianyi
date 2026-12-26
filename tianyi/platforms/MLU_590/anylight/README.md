# AnyLight (M001144)

AnyLight applies the lighting from the second image to the subject in the first. It runs Qwen-Image-Edit-2511 in BF16 with the AnyLight and eight-step Lightning adapters. The first image sets the aspect ratio, with 1,080 pixels on the short side.

Example inputs · [material-preview.jpg](../../../models/anylight/material-preview.jpg) · [warm-studio.jpg](../../../models/anylight/warm-studio.jpg)

```bash
bash tianyi/platforms/MLU_590/anylight/run.sh \
  --image /workspace/tianyi/models/anylight/material-preview.jpg \
          /workspace/tianyi/models/anylight/warm-studio.jpg \
  --prompt 'Apply the lighting from image 2 to image 1.' \
  --seed 42 --output /outputs/edited.png
```

```bash
python3 evaluation/anylight_relighting/evaluate_MLU590.py --model anylight
```

Evaluation downloads HY3D-Bench and Blender, then recreates the 50 reference pairs. Pass `--dataset-dir` with the original `inputs/material_preview` and `references/blender_cycles` directories to reproduce the archived input set. The archived ImgEdit Judge score was **0.734**. Results record which reference set was used.
