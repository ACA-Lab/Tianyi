# Make-It-Animatable on Ascend 910B

The runner downloads the [joints checkpoint](https://huggingface.co/jasongzy/Make-It-Animatable) and predicts 52 joint heads and tails. The input NPZ contains mesh vertices and triangular faces.

```bash
bash tianyi/platforms/Ascend_910B/make_it_animatable/run.sh --mesh /workspace/tianyi/models/make_it_animatable/cube-mesh.npz --output /outputs/joints.npz
```

Evaluate the ten [Articulation XL2](https://huggingface.co/datasets/RobertRussell/Articulation-XL2-human-pose-augmented) meshes with the [Puppeteer Chamfer distances](../../../../evaluation/articulation_xl2/).

```bash
bash tianyi/platforms/Ascend_910B/make_it_animatable/run.sh --evaluate --output-dir /outputs/articulation_xl2
```
