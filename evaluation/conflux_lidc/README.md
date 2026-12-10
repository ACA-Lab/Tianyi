# ConFlux on LIDC-IDRI

```bash
GPU_ID=0 python -m evaluation.conflux_lidc.evaluate
```

The evaluator downloads the frozen 100 CT series from the Imaging Data Commons copy of [LIDC-IDRI](https://doi.org/10.7937/K9/TCIA.2015.LO9QL9SX) (CC BY 3.0). The archive selected one series per patient and sampled evenly across sorted patient IDs. The CPU pipeline applies modality rescale, crops to the lung region with an 8 mm margin, and resamples to 216 × 176 × 200.

ConFlux generates 100 volumes on one A100 using seeds 42–141, 50 steps and a fixed chest CT condition. The evaluator compares the reference and generated volume distributions. Each of the axial, coronal and sagittal FIDs uses 10 interior slices per volume and ImageNet Inception-v3 pool3 features.

The archived mean tri-planar FID was **109.524285**. The axial, coronal and sagittal FIDs were 78.628471, 122.441587 and 127.502797. This is an external LIDC-IDRI benchmark with fixed generation conditions. Add `--score-only` to score the prepared and generated volumes again.

On C500, the same generation arguments and LIDC-IDRI series manifest apply.
The three-plane evaluator runs on CPU. [C500 inference](../../tianyi/platforms/MUXI_C500/conflux/README.md)

```sh
python3 -m evaluation.conflux_lidc.evaluate_MUXIC500
```
