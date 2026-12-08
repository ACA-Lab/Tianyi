# PTB-XL synthetic ECG evaluation

The evaluation uses 100 records from 100 unique patients in test fold 10 of [PTB-XL 1.0.3](https://physionet.org/content/ptb-xl/1.0.3/). Every reference record has a positive NORM annotation. The scorer downloads the fixed waveform records and compares their amplitude, power spectrum, autocorrelation, and inter-lead features with 100 generated waveforms.

On A100, run:

```sh
python3 -m evaluation.ptbxl_ecg.evaluate
```

On MetaX C500, build the [shared image](../../dockerfiles/Dockerfile_MUXIC500) and set `MUXI_RENDER_DEVICE` to the allocated render node.

```sh
python3 -m evaluation.ptbxl_ecg.evaluate_MUXIC500
```

Both commands write FID, polynomial KID, and KID bootstrap statistics to `evaluation.json`. Pass `--score-only` to reuse the generated arrays.
