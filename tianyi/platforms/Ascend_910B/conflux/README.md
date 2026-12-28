# ConFlux on Ascend 910B

Request access to [gevaertlab/conflux](https://huggingface.co/gevaertlab/conflux) and sign in with `hf auth login` on the host.

```bash
tianyi/platforms/Ascend_910B/conflux/run.sh --finding Cardiomegaly \
    --finding "Pleural effusion" --sex M --age 60-69 --kernel Br40f \
    --seed 42 --output-dir /outputs/conflux
```

The [LIDC-IDRI evaluation](../../../../evaluation/conflux_lidc/) downloads 100 reference scans from Imaging Data Commons and computes tri-planar FID. Use `--score-only` to reuse saved volumes.

```bash
python3 -m evaluation.conflux_lidc.evaluate_ascend910b
```
