# TripoSR on Google Scanned Objects

The A100 evaluation generates 50 meshes from the fixed IBRNet view-zero RGB-D fixtures. Positive depth defines the foreground mask. The author crop uses a foreground ratio of 0.85 and composites the result onto gray. Each input keeps its archived seed. Reference meshes are Google Scanned Objects © Google LLC, CC BY 4.0. [IBRNet renderings](https://github.com/googleinterns/IBRNet#e-google-scanned-objects) · [Fixtures](fixtures.json)

The score covers the 44 reference transformations verified in the archived run. It samples 10,000 points per surface with seed 417, applies the rendering transform, fits similarity ICP from four PCA initializations and sums the two directed mean squared nearest-neighbor distances. The archived mean was **0.006999852383543079**.

```sh
bash scripts/run_a100.sh a100-cu124-triposr python -m evaluation.gso_triposr.evaluate
```

For MetaX C500, set `MUXI_RENDER_DEVICE` to the allocated render node and run:

```sh
python3 evaluation/gso_triposr/evaluate_MUXIC500.py --model triposr
```

The archived C500 mean squared Chamfer distance was **0.007003330112481448** over the same 44 registered references.
