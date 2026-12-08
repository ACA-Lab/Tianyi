# CraftsMan on Google Scanned Objects

The benchmark uses view-zero images from the [Google Scanned Objects](https://research.google/pubs/google-scanned-objects-a-high-quality-dataset-of-3d-scanned-household-items/) render set. It takes every other object from the frozen 50-object list and the first five remaining objects. The archived A100 run generated all 30 meshes with 25 denoising steps, guidance 7.5, mesh depth 7, and seed 417.

The scorer uses meshes with qualified reference transforms, samples 10,000 points per surface with seed 417, and aligns predicted points using trimmed similarity ICP. Mean symmetric squared Chamfer distance was **0.009448353593184244** across 27 objects. Three objects had no qualified alignment.

```bash
scripts/run_a100.sh a100-cu124-craftsman python -m evaluation.gso_craftsman.evaluate \
    --output-dir outputs/craftsman-gso
```

## MetaX C500

Build the shared C500 image and set `MUXI_RENDER_DEVICE` to the allocated render node. The C500 evaluator downloads the same GSO views and uses the same reconstruction parameters and scorer.

```sh
python3 -m evaluation.gso_craftsman.evaluate_MUXIC500
```

Results are written to `outputs/craftsman/gso_muxic500/`. [C500 inference](../../tianyi/platforms/MUXI_C500/craftsman/README.md)
