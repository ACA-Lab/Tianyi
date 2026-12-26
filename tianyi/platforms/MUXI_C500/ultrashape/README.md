# UltraShape on MetaX C500

UltraShape refines a coarse mesh using a matching RGBA image. Both platforms use 50 steps, 32,768 latents, input scale 0.99, chunk size 8,000, octree resolution 1,024 and diffusion seed 42. C500 uses the archived scikit-image surface extraction path. [Author source](https://github.com/PKU-YuanGroup/UltraShape-1.0/tree/5e8dcef05df101ab00ab6cd5fdd0ed0c74fbca66) · [Checkpoint](https://huggingface.co/infinith/UltraShape/tree/5aeb21a7185d39f042d02b2695802f125a6f5159) · [A100 runner](../../../models/ultrashape/README.md)

## Inference

Build the shared C500 image and select a render node. The first run downloads the model and DINOv2 weights. [C500 setup](../whitebox_cartoonizer/README.md)

Example inputs · [cube.glb](../../../models/ultrashape/cube.glb) · [cube-view-0.png](../../../models/ultrashape/cube-view-0.png)

```sh
bash tianyi/platforms/MUXI_C500/ultrashape/run.sh \
  --image /workspace/tianyi/models/ultrashape/cube-view-0.png \
  --coarse /workspace/tianyi/models/ultrashape/cube.glb --output /outputs/refined.glb
```

## Evaluation

Use the coarse GLB from the A100 HY3D-Bench refinement run as the input for both platforms. The shared scorer measured Chamfer-L1 of **0.023063** on C500 and **0.023412** on A100 for the same test object. [Evaluation instructions](../../../../evaluation/hy3d_mesh_refinement/README.md)

```sh
python3 -m evaluation.hy3d_mesh_refinement.evaluate_MUXIC500 --model ultrashape \
  --coarse outputs/ultrashape/hy3d_mesh_refinement/coarse.glb
```
