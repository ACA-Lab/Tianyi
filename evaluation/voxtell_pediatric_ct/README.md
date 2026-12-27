# VoxTell Pediatric-CT-SEG

The evaluator downloads the 72 CT slices and expert RTSTRUCT for case 355 from
NCI Imaging Data Commons. It converts the volume and the two reference masks
to the same NIfTI grid, then computes volumetric Dice for the liver and right
kidney. [Pediatric-CT-SEG dataset](https://www.cancerimagingarchive.net/collection/pediatric-ct-seg/)

For the C500 run, set `MUXI_RENDER_DEVICE` and use the shared C500 image.

```bash
python3 -m evaluation.voxtell_pediatric_ct.evaluate_MUXIC500
```

On Ascend 910B the same case scored 0.965983 mean Dice.

```bash
python3 -m evaluation.voxtell_pediatric_ct.evaluate_ascend910b
```

Run the same case on A100.

```bash
python3 -m evaluation.voxtell_pediatric_ct.evaluate
```

Use `--score-only` to reuse existing predictions. The archived single-case
mean Dice was 0.965986 on C500 and 0.965993 on A100.
