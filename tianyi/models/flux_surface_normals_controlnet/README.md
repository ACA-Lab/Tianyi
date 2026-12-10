# FLUX.1-dev Surface Normals ControlNet

Generate from a caption and an RGB normal map with [Jasper's ControlNet](https://huggingface.co/jasperai/Flux.1-dev-Controlnet-Surface-Normals/tree/fa201645ed8290f441b4abf4c6cc6389eede1cf2) on [FLUX.1-dev](https://modelscope.cn/models/black-forest-labs/FLUX.1-dev). The launcher uses BF16 with model CPU offload.

Example input · [normals.png](normals.png)

```bash
bash tianyi/models/flux_surface_normals_controlnet/run.sh --image /workspace/tianyi/models/flux_surface_normals_controlnet/normals.png \
    --prompt "A ceramic mug" --seed 42 --output /outputs/normals.png
```

```bash
python3 evaluation/coco_control/evaluate.py --model flux_surface_normals_controlnet
```

The archived single-A100 run used 512 × 512 outputs, 28 steps, guidance 3.5 and ControlNet scale 0.6. The benchmark takes ten evenly spaced entries across the frozen 25-image COCO val2014 subset. NormalBae estimates normals on both the source and generated images. The mean per-image cosine similarity was **0.8817450643**. This score compares estimates from the same detector.
