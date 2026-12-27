# VoxTell v1.1 on Ascend 910B

The [checkpoint and label embeddings](https://huggingface.co/mrokuss/VoxTell) download on first use. Try the bundled synthetic CT with two labels from the embedding bank.

```bash
tianyi/platforms/Ascend_910B/voxtell/run.sh \
  --input /workspace/tianyi/models/voxtell/synthetic-ct.nii.gz \
  --output-dir /outputs/masks --labels liver "right kidney"
```

The evaluation downloads case 355 from [Pediatric-CT-SEG](https://www.cancerimagingarchive.net/collection/pediatric-ct-seg/) via Imaging Data Commons. Mean Dice on this case was **0.96598** across the liver and right kidney.

```bash
python3 -m evaluation.voxtell_pediatric_ct.evaluate_ascend910b
```
