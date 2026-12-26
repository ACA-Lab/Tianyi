# TriplaneGaussian on Google Scanned Objects

The evaluation uses the first ten GSO objects with verified transforms and seed 42 plus each object's original fixture position. Point-E extracts the mesh on a 128³ grid. The scorer samples 10,000 points per surface with seed 417, applies the reference transform and computes symmetric squared Chamfer after trimmed similarity ICP. [Dataset and fixture order](../gso_triposr/README.md)

## A100

```sh
bash scripts/run_a100.sh a100-cu124-triplanegaussian python -m evaluation.gso_triplanegaussian.evaluate
```

## MetaX C500

Build the shared image and select a card as described in the [C500 setup](../../tianyi/platforms/MUXI_C500/whitebox_cartoonizer/README.md).

```sh
python3 -m evaluation.gso_triplanegaussian.evaluate_MUXIC500
```

The mean Chamfer distance was **0.01129** on A100 and **0.01096** in the C500 run from public inputs. The evaluation writes the ten per-object scores and their mean to `metrics.json`.
