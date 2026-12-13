# En3D human animation on MLU590

[En3D](https://github.com/menyifang/En3D) applies the SwingDancing motion to a textured
avatar and exports a GLB file. The [shared exporter](../../../models/en3d_animation/infer.py)
downloads the avatar, motion and rig from the [Hugging Face release](https://huggingface.co/dylanebert/En3D-human-animation/tree/54b7826c0d32d7f813d13fc9347d0db77c19f63e).
Skeleton generation and Blender 3.1.2 both run on the host CPU inside the MLU590
container, as in the A100 example. No model weights or accelerator are required.

## Export

Run from the repository root. The GLB appears under `outputs/en3d_animation/` on the host.

```bash
bash tianyi/platforms/MLU_590/en3d_animation/run.sh --output /outputs/en3d_animation/swing_dancing.glb
```

## Evaluation

The evaluation exports the same example and checks it with the [A100 scorer](../../../../evaluation/en3d_animation/evaluate.py).
A valid file has one mesh, one skin and one animation with 38 channels.

```bash
python3 evaluation/en3d_animation/evaluate_MLU590.py --model en3d_animation
```

The result is saved in `outputs/en3d_animation/metrics.json`.
