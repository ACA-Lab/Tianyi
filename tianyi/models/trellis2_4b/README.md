# TRELLIS.2-4B

Generate a 512³ O-Voxel asset from a single image on one A100. The recorded run used the 12-step samplers, seed 42, low-VRAM transfers, FlexGEMM and FlashAttention. The NPZ contains vertices, faces, sparse voxel coordinates, attributes, origin and voxel size. Existing alpha masks are preserved. RGB images use the entire frame as foreground. [Model](https://huggingface.co/microsoft/TRELLIS.2-4B/tree/af44b45f2e35a493886929c6d786e563ec68364d) · [Author code](https://github.com/microsoft/TRELLIS.2/tree/75fbf0183001ed9876c8dbb35de6b68552ee08bd)

Example input · [mug.png](mug.png)

```sh
bash tianyi/models/trellis2_4b/run.sh --image /workspace/tianyi/models/trellis2_4b/mug.png --output /outputs/geometry.npz
python3 evaluation/gso_ovoxel/evaluate.py --model trellis2_4b
```

The recorded GSO tableware score was **0.2085851365277568** for one object. [Evaluation](../../../evaluation/gso_ovoxel/README.md)
