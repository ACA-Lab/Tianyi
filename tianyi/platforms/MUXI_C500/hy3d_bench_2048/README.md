# HY3D-Bench 2,048-token baseline on MetaX C500

The HY3D-Bench baseline reconstructs an untextured mesh from one image.
C500 and A100 use the same model, VAE, and DINOv2 weights, with seed 42,
12 flow-matching steps, guidance 7.5, and marching cubes at octree resolution
384. [Checkpoint and license](https://huggingface.co/tencent/HY3D-Bench/tree/01b29de156643f9f84cc4bdc94ff0681f54b5755/token2048)

Build the shared C500 image and set `MUXI_RENDER_DEVICE` to the allocated
card's render node.

Example input · [mug.png](../../../models/hy3d_bench_2048/mug.png)

```sh
bash tianyi/platforms/MUXI_C500/hy3d_bench_2048/run.sh \
  --image /workspace/tianyi/models/hy3d_bench_2048/mug.png --output /outputs/mesh.glb
```

Evaluation generates a mesh from the first HY3D-Bench test object and scores
Chamfer-L1 after rigid alignment.
[Evaluation](../../../../evaluation/hy3d_test_object/README.md)

```sh
python3 -m evaluation.hy3d_test_object.evaluate_MUXIC500 --model hy3d_bench_2048
```
