# Direct3D-S2 v1.1 on MetaX C500

[Direct3D-S2](https://github.com/DreamTechAI/Direct3D-S2) reconstructs a 3D
mesh from a single image. C500 uses the [A100 pipeline](../../../models/direct3d_s2/infer.py)
with 12 dense steps, eight sparse steps and guidance 7 in both stages. It
extracts the surface at resolution 512 without remeshing.

## Inference

Build the [shared C500 image](../../../../dockerfiles/Dockerfile_MUXIC500)
and set `MUXI_RENDER_DEVICE` to your render node. The first run downloads
[Direct3D-S2](https://huggingface.co/wushuang98/Direct3D-S2) from Hugging Face
and the DINOv2 register checkpoint from Meta.

Example input · [mug.png](../../../models/direct3d_s2/mug.png)

```sh
bash tianyi/platforms/MUXI_C500/direct3d_s2/run.sh \
  --image /workspace/tianyi/models/direct3d_s2/mug.png --output /outputs/mesh.ply \
  --seed 42
```

## Evaluation

The [HY3D-Bench evaluator](../../../../evaluation/hy3d_test_object/README.md)
downloads one front view and its reference mesh, reconstructs the object and
reports the symmetric Chamfer-L1 distance after rigid alignment.

```sh
python3 -m evaluation.hy3d_test_object.evaluate_MUXIC500 --model direct3d_s2
```
