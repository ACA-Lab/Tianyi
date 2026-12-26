# TripoSR on Ascend 910B

The runner downloads [TripoSR](https://huggingface.co/stabilityai/TripoSR) and its [DINO encoder](https://huggingface.co/facebook/dino-vitb16).

```bash
bash tianyi/platforms/Ascend_910B/triposr/run.sh --image /workspace/tianyi/models/triposr/mug.png --output /outputs/triposr/mesh.obj
```

Generate 50 Google Scanned Objects meshes and measure squared Chamfer distance on the 44 with registered references.

```bash
python3 evaluation/gso_triposr/evaluate_ascend910b.py --model triposr
```
