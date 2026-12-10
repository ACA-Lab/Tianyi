# VoxTell v1.1

Segment anatomical structures in a NIfTI volume on one A100 with CUDA 12.4. The [VoxTell v1.1 checkpoint and precomputed text embeddings](https://huggingface.co/mrokuss/VoxTell) download from Hugging Face. Pass each label from the embedding bank as a separate argument.

Example input · [synthetic-ct.nii.gz](synthetic-ct.nii.gz)

The bundled 3D CT phantom is a synthetic input for the inference example.

```bash
tianyi/models/voxtell/run.sh --input /workspace/tianyi/models/voxtell/synthetic-ct.nii.gz --output-dir /outputs/masks \
  --labels liver "right kidney"
```

```bash
python3 -m evaluation.voxtell_pediatric_ct.evaluate
```

The evaluation downloads 72 CT slices and the paired expert RTSTRUCT for case 355 from [Pediatric-CT-SEG](https://www.cancerimagingarchive.net/collection/pediatric-ct-seg/) via NCI Imaging Data Commons. It converts the CT and both reference masks to the same NIfTI geometry and scores volumetric Dice. The archived Dice was **0.96261** for liver and **0.96937** for right kidney, with a mean of **0.96599**. This is a single-case research evaluation. Use `--score-only` to score existing predictions.
