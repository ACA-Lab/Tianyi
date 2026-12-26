# Jasper FLUX Surface Normals on Ascend 910B

Use an RGB normal map to guide [FLUX.1-dev](https://modelscope.cn/models/black-forest-labs/FLUX.1-dev) with [Jasper ControlNet](https://huggingface.co/jasperai/Flux.1-dev-Controlnet-Surface-Normals).

```bash
bash tianyi/platforms/Ascend_910B/flux_surface_normals_controlnet/run.sh --image /workspace/tianyi/models/flux_surface_normals_controlnet/normals.png --prompt 'A ceramic mug' --seed 42 --output /outputs/result.png
```

Compare NormalBae estimates for 10 [COCO val2014](../../../../evaluation/coco_control/) image pairs.

```bash
python3 -m evaluation.coco_control.evaluate_ascend910b --model flux_surface_normals_controlnet
```
