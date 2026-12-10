# Make-It-Animatable

Predict 52 joint heads and tails from a triangle mesh with the published joints checkpoint. The A100 path uses one GPU, 32,768 surface points and the named Mixamo parent graph reconstructed for the archived run. The output stores heads and tails in normalized coordinates along with the center and radius needed to recover mesh coordinates. [Model release](https://huggingface.co/jasongzy/Make-It-Animatable)

Example input · [cube-mesh.npz](cube-mesh.npz)

```bash
bash tianyi/models/make_it_animatable/run.sh --mesh /workspace/tianyi/models/make_it_animatable/cube-mesh.npz --output /outputs/joints.npz
```

The synthetic mesh NPZ contains `vertices` and `faces`. [Articulation XL2 evaluation](../../../evaluation/articulation_xl2/README.md)
