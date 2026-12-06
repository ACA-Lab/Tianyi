# ShapeR geometry evaluation

The public [ShapeR-Evaluation](https://huggingface.co/datasets/facebook/ShapeR-Evaluation) dataset pairs Aria capture observations with reference meshes. This reproduction uses the archived `BNB1045__lemon` sample and the author’s balance preset with 16 views and 25 flow steps on one A100.

The scorer applies ShapeR’s dataset normalization and metric scale to the exported mesh and reference, then samples 100,000 points per surface with seed 417. The corrected archived Chamfer-L1 is **0.00958936595154328**. The tracker retains the original **0.0004594569626510702**, which used the wrong coordinate scale. The scorer also reports normal consistency and F-score.

```bash
scripts/run_a100.sh a100-cu124-shaper python -m evaluation.shaper_geometry.evaluate \
    --output-dir outputs/shaper
```

To score an existing mesh using a local copy of the reference:

```bash
scripts/run_a100.sh a100-cu124-shaper-cpu python -m evaluation.shaper_geometry.score \
    --mesh outputs/shaper/BNB1045__lemon.glb --sample outputs/BNB1045__lemon.pkl
```
