# Hunyuan3D-1 Standard on Ascend 910B

The runner downloads [Hunyuan3D-1](https://huggingface.co/tencent/Hunyuan3D-1) and [U2NET](https://github.com/danielgatis/rembg/releases/tag/v0.0.0). It removes the background, generates six views and saves a vertex-colored `mesh_vertex_colors.obj`. The [Tencent Hunyuan Non-Commercial License](https://github.com/Tencent/Hunyuan3D-1/blob/454284503670312d4e06f6251c9be2f9f6d0fae7/LICENSE.txt) applies.

```sh
bash tianyi/platforms/Ascend_910B/hunyuan3d_1/run.sh \
    --image /workspace/tianyi/models/hunyuan3d_1/mug.png --output-dir /outputs/hunyuan3d1
```

The [GSO evaluation](../../../../evaluation/gso_hunyuan3d_1/) downloads ten registered objects. The mean symmetric Chamfer-L1 was **0.041800**.

```sh
bash tianyi/platforms/Ascend_910B/hunyuan3d_1/run.sh --evaluate
```
