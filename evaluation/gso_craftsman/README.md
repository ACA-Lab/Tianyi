# CraftsMan on Google Scanned Objects

The benchmark uses view-zero images from the [Google Scanned Objects](https://research.google/pubs/google-scanned-objects-a-high-quality-dataset-of-3d-scanned-household-items/) render set. It takes every other object from the frozen 50-object list and the first five remaining objects. The archived A100 run generated all 30 meshes with 25 denoising steps, guidance 7.5, mesh depth 7, and seed 417.

The scorer uses meshes with qualified reference transforms, samples 10,000 points per surface with seed 417, and aligns predicted points using trimmed similarity ICP. Mean symmetric squared Chamfer distance was **0.009448353593184244** across 27 objects. Three objects had no qualified alignment.

```bash
scripts/run_a100.sh a100-cu124-craftsman python -m evaluation.gso_craftsman.evaluate \
    --output-dir outputs/craftsman-gso
```
