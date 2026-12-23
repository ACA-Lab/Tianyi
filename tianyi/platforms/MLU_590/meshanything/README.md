# MeshAnything on MLU590

[MeshAnything](https://huggingface.co/Yiwen-ntu/MeshAnything/tree/d023238e47212c8800380ef008f4f7822824a705)
reconstructs a low-polygon mesh from points and surface normals. It samples
4,096 points and decodes up to 800 triangles. The model uses FP32 weights
and FP16 autocast on one MLU590.

## Inference

Save a NumPy array with at least 4,096 rows in `outputs/points.npy`.
Each row contains XYZ coordinates followed by a unit normal. The first
run downloads the checkpoint and the OPT and BERT configs from Hugging Face.

```sh
bash tianyi/platforms/MLU_590/meshanything/run.sh \
    --input /outputs/points.npy --output /outputs/generated.obj --seed 42
```

## Evaluation

```sh
python3 evaluation/meshanything_gso/evaluate_MLU590.py --model meshanything
```

The evaluator downloads one [GSO tableware mesh](https://fuel.gazebosim.org/1.0/GoogleResearch/models/TABLEWARE_SET).
It samples 2,048 surface points, estimates normals and repeats the points
to fill the input. The [A100 scorer](../../../../evaluation/meshanything_gso/score.py)
centers and RMS-normalizes each mesh independently, then averages the squared
nearest-vertex distances in both directions. Lower is better.

Reference mesh © 2020 Google LLC, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
