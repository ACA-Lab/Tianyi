# HY3D-Bench single-object evaluation

```sh
python3 evaluation/hy3d_test_object/evaluate.py --model hunyuan3d_2mini_turbo
```

The evaluator streams the selected rendering and watertight PLY from test chunk 1263. Both entries refer to object `ff3bce683a70342989a97de2811edc8fe1c01ef3f5bafd6778b625d97c4d3bb1`. The camera views are those listed in the model's configuration. [Public dataset](https://huggingface.co/datasets/tencent/HY3D-Bench/tree/61bf79ec51ea70a98a2ce1bba49240781ca6f4d0/full/test) · [Fixture](fixture.json)

For each mesh the scorer samples 20,000 surface points with seed 42, centers the cloud on its bounding box and scales the diagonal to one. It runs up to 20 rigid ICP iterations with translation and rotation, then averages the two directed mean nearest-neighbor distances. The score covers one object. The generated GLB, directed distances and fitted transform appear in `outputs/<model>/hy3d_test_object/`.

## MetaX C500

Build the shared C500 image and select a render node. Michelangelo uses the front render `000.png` and seeds both reconstruction and surface sampling with 42. The evaluator writes `mesh.ply` and `metrics.json` to `outputs/michelangelo/hy3d_test_object_muxic500/`. [C500 setup](../../tianyi/platforms/MUXI_C500/whitebox_cartoonizer/README.md)

```sh
python3 -m evaluation.hy3d_test_object.evaluate_MUXIC500 --model michelangelo
```

TripoSG uses the same front render. The shared scorer measured 0.022686 on
C500 and 0.022809 on A100, with all 50 steps and 2,048 tokens on both runs.

```sh
python3 -m evaluation.hy3d_test_object.evaluate_MUXIC500 --model triposg
```

Hunyuan3D-2mini Turbo reconstructs the same front render in five steps. The
shared scorer uses the same 20,000 surface points and rigid ICP settings.
Chamfer-L1 on the selected object was 0.024421 on C500 and 0.024810 on A100.

```sh
python3 -m evaluation.hy3d_test_object.evaluate_MUXIC500 --model hunyuan3d_2mini_turbo
```

Hunyuan3D-2mv uses front, left, and back renders of the same object in 30 steps.
With the same scorer and Trimesh version, Chamfer-L1 was 0.023234 on C500 and
0.023266 on A100.

```sh
python3 -m evaluation.hy3d_test_object.evaluate_MUXIC500 --model hunyuan3d_2mv
```

PartCrafter combines three predicted parts and scores their surface against the
whole reference mesh. With 1,024 tokens per part and 50 steps, Chamfer-L1 was
0.142683 on C500 and 0.142671 on A100.

```sh
python3 -m evaluation.hy3d_test_object.evaluate_MUXIC500 --model partcrafter
```

The 2,048-token HY3D-Bench baseline uses 12 flow-matching steps and marching
cubes at octree resolution 384. Chamfer-L1 was 0.023661 on C500 and 0.023751 on
A100.

```sh
python3 -m evaluation.hy3d_test_object.evaluate_MUXIC500 --model hy3d_bench_2048
```

TRELLIS Normal v0.1 uses the view-zero RGBA camera normal map of the same object.
Both platforms use seed 42 and 12 steps in each sampling stage. The shared
scorer measured Chamfer-L1 of 0.025109 on C500 and 0.025812 on A100.

```sh
python3 -m evaluation.hy3d_test_object.evaluate_MUXIC500 --model trellis_normal
```

TRELLIS Image Large uses the front render, seed 42 and eight steps in each
sampling stage. The Microsoft and JeffreyXiang entries share the same weights
and input, so one C500 run covers both. On this object, C500 scored 0.024918
Chamfer-L1. The two A100 runs scored 0.023829 (Microsoft) and 0.024355
(JeffreyXiang).

```sh
python3 -m evaluation.hy3d_test_object.evaluate_MUXIC500 --model trellis_image_large
```

[ManiFold](../../tianyi/platforms/MUXI_C500/manifold/README.md) uses view
`000.png`, seed 42 and eight steps in each stage. Chamfer-L1 on this object
was 0.024875 on C500 and 0.024162 on A100. The evaluator saves `mesh.ply` and
`metrics.json` in `outputs/manifold/hy3d_test_object_muxic500/`.

```sh
python3 -m evaluation.hy3d_test_object.evaluate_MUXIC500 --model manifold
```

[Direct3D-S2 v1.1](../../tianyi/platforms/MUXI_C500/direct3d_s2/README.md)
uses the front view, seed 42, 12 dense steps and eight sparse steps. On this
single object, Chamfer-L1 was 0.024214 on C500 and 0.024665 on A100.

```sh
python3 -m evaluation.hy3d_test_object.evaluate_MUXIC500 --model direct3d_s2
```
