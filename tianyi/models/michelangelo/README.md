# Michelangelo Image ASLDM

The image-conditioned checkpoint generates a PLY mesh on one A100. The archived run used 50 DDIM steps, guidance 7.5, octree depth 7, and seed 42. [Checkpoint](https://huggingface.co/Maikou/Michelangelo/tree/8a69a699a63f6876b2948b2d771f136bb7d5c066) · [Author source and license](https://github.com/NeuralCarver/Michelangelo/tree/6d83b0bacef92715dd5179d45647ed9a3d39bc95)

Example input · [mug.png](mug.png)

```sh
bash tianyi/models/michelangelo/run.sh --image /workspace/tianyi/models/michelangelo/mug.png --output /outputs/shape.ply
python3 evaluation/hy3d_test_object/evaluate.py --model michelangelo
```

The single-object HY3D-Bench run scored **0.02167092078281363** in bbox-normalized rigid ICP Chamfer-L1. [Evaluation protocol](../../../evaluation/hy3d_test_object/README.md)
