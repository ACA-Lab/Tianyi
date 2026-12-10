# DreamCube

Generate RGB and Z-depth for six cubemap faces from a front RGB image, its radial depth in meters, and six directional prompts. The launcher uses the author's public sanity-testing checkpoint, 512-pixel faces, 50 sampling steps, guidance 7.5, depth scale 0.6, FP16 autocast, reference padding and seed 42 on one A100. The compressed NumPy file contains `rgb` and `z_depth` in front, right, back, left, up, down order. [Checkpoint](https://huggingface.co/KevinHuang/DreamCube/tree/c322e6db838567ac2fc6586d25c7fd381e7f1885) · [Author source](https://github.com/Yukun-Huang/DreamCube/tree/aa04a53c6542581b5b0a6faa575865d2d57b5243)

Example inputs · [room-rgb.jpg](room-rgb.jpg) · [room-radial.exr](room-radial.exr) · [room-prompts.txt](room-prompts.txt)

The rendered room and radial depth share the same pinhole camera.

```sh
bash tianyi/models/dreamcube/run.sh --front /workspace/tianyi/models/dreamcube/room-rgb.jpg --depth /workspace/tianyi/models/dreamcube/room-radial.exr --prompts /workspace/tianyi/models/dreamcube/room-prompts.txt --output /outputs/cubemap.npz
python3 evaluation/holo360d_depth/evaluate.py --model dreamcube
```

On three Holo360D panoramas from one indoor scene, mean radial-depth AbsRel was **3.2914296044** and RMSE was **7.9380771601 m**. [Evaluation](../../../evaluation/holo360d_depth/README.md)
