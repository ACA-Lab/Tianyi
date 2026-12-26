# PhysX-Omni on MetaX C500

PhysX-Omni reconstructs a 3D object from a single image. The vision-language
model describes its parts as voxel grids. TRELLIS decodes each part into a mesh
in eight steps. The C500 sparse convolution keeps overlapping part voxels and
accumulates their contributions in input order.

## Inference

Follow the [C500 setup](../whitebox_cartoonizer/README.md#inference).
The shared pipeline downloads [PhysX-Omni](https://huggingface.co/ACERobotics/PhysX-Omni),
the [Qwen processor](https://huggingface.co/Qwen/Qwen2.5-VL-7B-Instruct) and
[TRELLIS](https://huggingface.co/microsoft/TRELLIS-image-large) on first use.

Example input · [mug.png](../../../models/physx_omni/mug.png)

```sh
bash tianyi/platforms/MUXI_C500/physx_omni/run.sh \
  --image /workspace/tianyi/models/physx_omni/mug.png \
  --output /outputs/physx_omni/combined.ply
```

The output directory contains the part descriptions, individual meshes and
the combined mesh.

## Evaluation

The [GSO evaluation](../../../../evaluation/physx_gso/README.md) compares
the reconstructed fire engine with a point cloud from five depth views.
The score measures geometry on one object.

```sh
python3 -m evaluation.physx_gso.evaluate_MUXIC500 --model physx_omni
```
