# Stable Point Aware 3D on Google Scanned Objects

The evaluation uses view zero and the registered scan of the GSO TABLEWARE_SET, identified as object 115 in the archived run. It transforms the reference OBJ into rendering coordinates, then samples 20,000 surface points per mesh and applies independent bounding-box normalization and rigid ICP. The archived symmetric Chamfer-L1 was **0.05037026033051787** for this one object. [Dataset and fixture](../gso_tableware/README.md)

```sh
bash scripts/run_a100.sh a100-cu124-spar3d python -m evaluation.gso_spar3d.evaluate
```

## MetaX C500

Follow the [model access instructions](../../tianyi/platforms/MUXI_C500/stable_point_aware_3d/).
The evaluator downloads the same view and scan, reconstructs object 115 and
writes the mesh, point cloud and `metrics.json` under `outputs/gso_spar3d/`.

```sh
python3 -m evaluation.gso_spar3d.evaluate_MUXIC500
```

### Reproduce the paired A100 result

Run this command from the repository root on an A100 host. It applies the
[C500 sampler patch](../../dockerfiles/stable-point-aware-3d/sampler-muxic500.patch)
inside the temporary A100 container and writes a separate set of results.

```sh
bash scripts/run_a100.sh a100-cu124-spar3d bash -ec '
  patch -p1 --fuzz=0 -d /opt/tianyi/stable-point-aware-3d < dockerfiles/stable-point-aware-3d/sampler-muxic500.patch
  python -m evaluation.gso_spar3d.evaluate --output-dir /outputs/gso_spar3d_a100
'
```

The paired A100 run scored **0.04118481** and C500 scored **0.04113600**.
Both set seed 1929 at the start of point sampling, after image encoding,
and use 32 DDIM steps with guidance 3. Surface sampling uses seed 42.
The earlier A100 result above used an unseeded point sampler.
