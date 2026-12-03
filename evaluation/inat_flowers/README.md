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
