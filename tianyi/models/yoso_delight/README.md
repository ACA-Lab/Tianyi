# YOSO StableDelight

M001942 estimates a diffuse image by removing illumination from an RGB input. The original predictor runs the FP16 YOSO pipeline on one A100 at processing resolution 2048. The A100 image contains the pinned author modules. The first run downloads the frozen weights. [Predictor](https://github.com/Stable-X/StableDelight/tree/b94737cf03ac03763e9bf95f415a82b3ba3f452d) · [Checkpoint](https://huggingface.co/Stable-X/yoso-delight-v0-4-base/tree/a06a968fbc59830ad36f2a7256d191bd0c20d3ce)

Example input · [warm-studio.jpg](warm-studio.jpg)

```sh
bash tianyi/models/yoso_delight/run.sh \
  --image /workspace/tianyi/models/yoso_delight/warm-studio.jpg \
  --prompt 'Remove shadows and recover the surface colors.' \
  --seed 42 --output /outputs/edited.png
```

The shared launcher requires a prompt. This model uses only the image inputs.

## Evaluation

```bash
python3 evaluation/imgedit/evaluate.py --model yoso_delight
```

The ImgEdit-Bench run used seeds 42–91 and scored all 50 outputs against the original benchmark instructions. The predictor accepts an image and processing resolution, so its output reflects illumination removal across all requested edit types. The archived judge mean was **2.19/5 = 0.438**, including 14 responses with a score-order violation. [Evaluation protocol](../../../evaluation/imgedit/README.md)
