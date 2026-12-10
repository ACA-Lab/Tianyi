# Hunyuan3D-2mv

Tencent’s flow-matching shape pipeline runs on one A100 with 30 steps, seed 42, octree resolution 380 and 20,000 queries per chunk. [Author source](https://github.com/Tencent-Hunyuan/Hunyuan3D-2/tree/f8db63096c8282cb27354314d896feba5ba6ff8a) · [Checkpoint](https://huggingface.co/tencent/Hunyuan3D-2mv/tree/3a761b539b29fe4ff64714813aa9560fd66f5de0/hunyuan3d-dit-v2-mv)

Example inputs · [mug-back.png](mug-back.png) · [mug-left.png](mug-left.png) · [mug.png](mug.png)

```sh
bash tianyi/models/hunyuan3d_2mv/run.sh --front /workspace/tianyi/models/hunyuan3d_2mv/mug.png --left /workspace/tianyi/models/hunyuan3d_2mv/mug-left.png --back /workspace/tianyi/models/hunyuan3d_2mv/mug-back.png --output /outputs/mesh.glb
python3 evaluation/hy3d_test_object/evaluate.py --model hunyuan3d_2mv
```

The single-object HY3D-Bench run scored **0.023265507577480297** in normalized symmetric Chamfer distance. The recorded front, left and back views use relative azimuths of 0°, 90° and 180°, with different elevations. The pinned public revision provides the same config bytes and FP16 weights as the archived snapshot. [Evaluation](../../../evaluation/hy3d_test_object/README.md)
