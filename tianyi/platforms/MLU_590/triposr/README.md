# TripoSR on MLU590

TripoSR reconstructs a colored 3D mesh from a single foreground image.
The inference entry writes an OBJ mesh with vertex colors. Both platforms
use volume resolution 128 and run marching cubes on the CPU.
[Checkpoint](https://huggingface.co/stabilityai/TripoSR/tree/5b521936b01fbe1890f6f9baed0254ab6351c04a) · [Author source](https://github.com/VAST-AI-Research/TripoSR/tree/107cefdc244c39106fa830359024f6a2f1c78871)

## Inference

Pass an RGBA image with the foreground isolated, or an RGB image that
already has its background removed or composited.

Example input · [mug.png](../../../models/triposr/mug.png)

```sh
bash tianyi/platforms/MLU_590/triposr/run.sh \
  --image /workspace/tianyi/models/triposr/mug.png --output /outputs/object.obj \
  --seed 42
```

## Evaluation

```sh
python3 evaluation/gso_triposr/evaluate_MLU590.py --model triposr
```

The evaluator reconstructs 50 objects and reports mean symmetric squared
Chamfer distance over the 44 objects with registered reference meshes.
[GSO evaluation](../../../../evaluation/gso_triposr/README.md)
