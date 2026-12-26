# MeshAnything on MetaX C500

MeshAnything reconstructs a low-polygon mesh from a NumPy array of XYZ coordinates and unit normals. The input has six columns and at least 4,096 rows. The launcher uses the [official checkpoint](https://huggingface.co/Yiwen-ntu/MeshAnything) in FP16, with the same seed and deterministic decoding as A100.

Build the [shared C500 image](../../../../dockerfiles/Dockerfile_MUXIC500) and set `MUXI_RENDER_DEVICE` to the allocated render node.

```sh
bash tianyi/platforms/MUXI_C500/meshanything/run.sh \
  --input /outputs/points.npy --output /outputs/generated.obj
```

The [GSO evaluation](../../../../evaluation/meshanything_gso/README.md) samples a public tableware mesh and reports symmetric squared vertex distance after independently centering and RMS-normalizing both meshes.

```sh
python3 -m evaluation.meshanything_gso.evaluate_MUXIC500
```
