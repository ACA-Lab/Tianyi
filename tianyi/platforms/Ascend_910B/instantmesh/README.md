# InstantMesh on Ascend 910B

Use a single object on a plain background. The runner downloads [InstantMesh](https://huggingface.co/TencentARC/InstantMesh), Zero123++ and DINO from Hugging Face and writes a vertex-colored OBJ.

```bash
bash tianyi/platforms/Ascend_910B/instantmesh/run.sh \
    --image /workspace/tianyi/models/instantmesh/mug.png --output /outputs/mug.obj
```

Measure squared Chamfer distance on the first ten [registered GSO objects](../../../../evaluation/gso_instantmesh/). The evaluator downloads the renders and reference meshes.

```bash
python3 -m evaluation.gso_instantmesh.evaluate_ascend910b --model instantmesh
```
