# iNaturalist flowers

```bash
python -m evaluation.inat_flowers.evaluate
```

The run generates 100 images on one A100, using seeds 42–141. The frozen
reference set contains 100 manually screened, openly licensed flower photos
from 2025 iNaturalist observations, with one observer and taxon per image.
TensorFlow center-crops and resizes the reference photos to 64 × 64.
Clean-FID 0.1.35 reports FID and cubic KID with all 100 images per subset.
[Source observations and attribution](references.json)

## MetaX C500

Set `MUXI_RENDER_DEVICE` to one allocated render node.
[Keras DDIM Flowers](../../tianyi/platforms/MUXI_C500/keras_ddim_flowers/README.md)
generates 100 images with seeds 42–141. The CPU evaluator downloads and
checks the same 100 photos, prepares the 64 × 64 crops and computes
Clean-FID and KID. This is an exploratory comparison with iNaturalist.

```sh
python3 -m evaluation.inat_flowers.evaluate_MUXIC500 --model keras_ddim_flowers
```

The scores are written to
`outputs/keras_ddim_flowers/inat_flowers_muxic500/metrics.json`.
