# PhysX-Anything on MetaX C500

[PhysX-Anything](https://huggingface.co/Caoza/PhysX-Anything) reconstructs a
3D mesh from a single image. The vision-language model describes the object
and predicts a voxel grid for each part. TRELLIS decodes the combined grid
using eight structure steps and eight latent steps.

## Inference

Follow the [C500 setup](../whitebox_cartoonizer/README.md#inference). The first run
downloads the model, the [Qwen processor](https://huggingface.co/Qwen/Qwen2.5-VL-7B-Instruct)
and [TRELLIS](https://huggingface.co/microsoft/TRELLIS-image-large) from Hugging Face.

Example input · [mug.png](../../../models/physx_anything/mug.png)

```sh
bash tianyi/platforms/MUXI_C500/physx_anything/run.sh \
  --image /workspace/tianyi/models/physx_anything/mug.png \
  --output /outputs/physx_anything/mesh.ply
```

The object description and part voxel lists are saved alongside the mesh.

## Evaluation

The [GSO evaluation](../../../../evaluation/physx_gso/README.md) compares
the mesh of a fire engine with a point cloud reconstructed from five depth views.

```sh
python3 -m evaluation.physx_gso.evaluate_MUXIC500 --model physx_anything
```
