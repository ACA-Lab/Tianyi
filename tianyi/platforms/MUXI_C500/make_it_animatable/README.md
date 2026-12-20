# Make-It-Animatable on MetaX C500

Make-It-Animatable predicts the heads and tails of 52 Mixamo joints from a
triangle mesh. The C500 runner downloads the published joints checkpoint
and uses 32,768 sampled surface points in FP32. The result includes the
mesh center and scale for converting predicted joints back to mesh coordinates.
[Model release](https://huggingface.co/jasongzy/Make-It-Animatable)

Follow the [C500 setup](../README.md#setup) and place an NPZ containing
`vertices` and `faces` in `outputs/mesh.npz`.

```sh
bash tianyi/platforms/MUXI_C500/make_it_animatable/run.sh \
  --mesh /outputs/mesh.npz --output /outputs/joints.npz
```

## Evaluation

The [Articulation XL2 evaluation](../../../../evaluation/articulation_xl2/)
downloads the test split and reports the three skeleton Chamfer distances on
the ten selected meshes.

```sh
python3 -m evaluation.articulation_xl2.evaluate_MUXIC500
```
