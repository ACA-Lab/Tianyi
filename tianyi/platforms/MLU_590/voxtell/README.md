# VoxTell v1.1 on MLU590

[VoxTell](https://huggingface.co/mrokuss/VoxTell) takes a NIfTI volume and
a list of anatomical labels. It writes one binary mask per label. The first
run downloads the fold 0 checkpoint and the precomputed text embeddings
from Hugging Face.

## Inference

Save the volume as `outputs/ct.nii.gz`. Quote labels containing spaces so
that each label matches one entry in the embedding bank.

```bash
bash tianyi/platforms/MLU_590/voxtell/run.sh --input /outputs/ct.nii.gz \
  --output-dir /outputs/masks --labels liver "right kidney"
```

## Evaluation

```bash
python3 evaluation/voxtell_pediatric_ct/evaluate_MLU590.py --model voxtell
```

The evaluator downloads the 72 CT slices and the reference contours for
case 355 of [Pediatric-CT-SEG](https://www.cancerimagingarchive.net/collection/pediatric-ct-seg/)
from NCI Imaging Data Commons. It reports volumetric Dice for the liver
and right kidney and their mean. Use `--score-only` to reuse the predicted
masks. This single-case benchmark is for research.
