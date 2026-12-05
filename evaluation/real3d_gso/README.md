# Real3D registered GSO evaluation

The evaluation uses the first three registered RGB renderings and scanned meshes in the shared GSO protocol. It samples 20,000 surface points per mesh, applies the frozen reference transforms, normalizes by bounding-box diagonal and aligns the meshes with up to 20 rigid ICP steps. The symmetric Chamfer-L1 mean was **0.05114822793353282** in the archived three-object run. [Google Scanned Objects](https://arxiv.org/abs/2204.11918) · [Registered fixtures](../gso_triposr/fixtures.json)

The target CSV retains **0.04772327281534672** from the earlier two-object vertex-sampling diagnostic, where the reference transforms were unverified.

```sh
bash scripts/run_a100.sh a100-cu124-real3d \
  python -m evaluation.real3d_gso.evaluate
```

Add `--score-only` to reuse existing meshes. The three-object result measures geometry on this subset.
