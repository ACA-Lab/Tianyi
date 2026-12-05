# Sat3DGen Seattle DSM

```bash
python -m evaluation.sat3dgen_dsm.evaluate
```

The frozen input is one tile from the VIGOR-OOD Seattle test list at seed 42. The fixture downloads the matching VIGOR RGB tile and reads only its reference DSM member from the official Seattle ZIP. [VIGOR RGB mirror](https://huggingface.co/datasets/An-Xiao/MIG-RS-Bench) · [Official DSM supplement](https://huggingface.co/datasets/qian43/VIGOR_SAT3DGEN_add_skymask_DSM_satdepth)

The author's scorer fits planar alignment and a vertical offset before measuring error. The archived single-tile result was **MAE 1.3951439 m**, **RMSE 2.2699420 m** over 64,516 valid pixels. Pass `--score-only` to reuse `generated/prediction.npz`.
