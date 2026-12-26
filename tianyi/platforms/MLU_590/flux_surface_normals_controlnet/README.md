# FLUX.1-dev Surface Normals ControlNet on MLU590

Jasper's ControlNet generates a 512 × 512 image from a caption and RGB surface-normal map. The MLU port keeps the A100 settings with BF16, 28 steps, guidance 3.5 and control strength 0.6. The pipeline moves components to the MLU as needed. [ControlNet](https://huggingface.co/jasperai/Flux.1-dev-Controlnet-Surface-Normals/tree/fa201645ed8290f441b4abf4c6cc6389eede1cf2) · [FLUX.1-dev](https://modelscope.cn/models/black-forest-labs/FLUX.1-dev)

## Inference

Put an RGB normal map in `outputs/`.

```bash
bash tianyi/platforms/MLU_590/flux_surface_normals_controlnet/run.sh \
  --image /outputs/normals.png --prompt "Two giraffes in a room" \
  --seed 42 --output /outputs/giraffes.png
```

## Evaluation

```bash
python3 evaluation/coco_control/evaluate_MLU590.py --model flux_surface_normals_controlnet
```

The evaluator downloads ten COCO validation images, estimates normals with NormalBae, and reports mean cosine similarity between the input and generated normals.
