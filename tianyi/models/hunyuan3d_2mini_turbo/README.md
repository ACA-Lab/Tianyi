# Hunyuan3D-2mini Turbo

Tencent’s flow-matching shape pipeline runs on one A100 with 5 steps, seed 42, octree resolution 380 and 20,000 queries per chunk. [Author source](https://github.com/Tencent-Hunyuan/Hunyuan3D-2/tree/f8db63096c8282cb27354314d896feba5ba6ff8a) · [Checkpoint](https://huggingface.co/tencent/Hunyuan3D-2mini/tree/f90a0f7df7d5e6f71109cf333f6a95a0ae3194a6/hunyuan3d-dit-v2-mini-turbo)

Example input · [mug.png](mug.png)

```sh
bash tianyi/models/hunyuan3d_2mini_turbo/run.sh --image /workspace/tianyi/models/hunyuan3d_2mini_turbo/mug.png --output /outputs/mesh.glb
python3 evaluation/hy3d_test_object/evaluate.py --model hunyuan3d_2mini_turbo
```

The single-object HY3D-Bench run scored **0.024810122149343552** in normalized symmetric Chamfer distance. The input is the first RGBA view of the test object. [Evaluation](../../../evaluation/hy3d_test_object/README.md)
