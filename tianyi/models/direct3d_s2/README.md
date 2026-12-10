# Direct3D-S2 v1.1

Generate a PLY mesh from one image on an A100. The archived configuration uses 12 dense steps, eight sparse steps, guidance 7, 512 SDF resolution, and the original mesh without remeshing. Torch Hub obtains the DINOv2 register checkpoint from Meta and caches it. [Checkpoint](https://huggingface.co/wushuang98/Direct3D-S2/tree/8b04a8eddb7a56a0f4e89fe5f5b840c7d5610c00)

Example input · [mug.png](mug.png)

```sh
bash tianyi/models/direct3d_s2/run.sh --image /workspace/tianyi/models/direct3d_s2/mug.png --output /outputs/shape.ply
python3 evaluation/hy3d_test_object/evaluate.py --model direct3d_s2
```

The single-object HY3D-Bench run scored **0.024665470657560473** in bbox-normalized rigid ICP Chamfer-L1. [Evaluation protocol](../../../evaluation/hy3d_test_object/README.md)
