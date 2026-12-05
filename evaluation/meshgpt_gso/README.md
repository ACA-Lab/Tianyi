# MeshGPT-preview GSO evaluation

The archived evaluation generates a lamp and a table at seeds 42 and 43 and compares them with two matching-category GSO toy scans. GSO provides public scanned geometry for this class-level diagnostic. Each mesh is centered and scaled by its own longest bounding-box dimension, then sampled at 10,000 surface points for symmetric Chamfer-L1. The evaluation uses the archived orientations. [Google Scanned Objects](https://arxiv.org/abs/2204.11918) · [Frozen fixtures](../gso_trellis_text/fixtures.json)

```sh
bash scripts/run_a100.sh a100-cu124-meshgpt-preview \
  python -m evaluation.meshgpt_gso.evaluate
```

The archived mean was **0.15322751242617286**. The references are separate instances of the generated categories, and training overlap is unknown.
