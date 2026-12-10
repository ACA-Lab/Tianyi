# MeshAnything V2

Simplify an OBJ mesh on one A100 using CUDA 12.4. The [official weights](https://huggingface.co/Yiwen-ntu/MeshAnythingV2) download from Hugging Face. Inference uses the author's 8,192-point mesh sampler and greedy decoding. The input and output paths in this example are inside the repository's mounted outputs directory.

Example input · [cube.obj](cube.obj)

```bash
tianyi/models/meshanything_v2/run.sh --input /workspace/tianyi/models/meshanything_v2/cube.obj --output /outputs/generated.obj
```

```bash
python3 -m evaluation.meshanything_v2_gso.evaluate
```

The archived A100 evaluation simplifies one [Google Scanned Objects mesh](https://fuel.gazebosim.org/1.0/GoogleResearch/models/U_By_Kotex_Sleek_Regular_Unscented_Tampons_36_Ct_Box) using seed 42. The input mesh also serves as the reference. The scorer applies the input point cloud's normalization to the reference, samples 20,000 points per surface, and reports the mean bidirectional nearest-neighbor Euclidean distance. The archived distance was **0.4136442021734338**. This single-object benchmark measures mesh simplification fidelity. Use `--score-only` with an existing output mesh and its normalization JSON.

Reference mesh © 2020 Google LLC, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
