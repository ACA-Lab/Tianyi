# DeepFake ECG on Ascend 910B

[Pulse2Pulse](https://huggingface.co/deepsynthbody/deepfake_ecg) generates 10 seconds of eight-lead ECG at 500 Hz. Each file contains a 5,000 × 8 NumPy array in microvolts.

```sh
tianyi/platforms/Ascend_910B/deepfake_ecg/run.sh --count 1 --output-dir /outputs/ecg
```

Compare 100 generated waveforms with 100 [PTB-XL](https://physionet.org/content/ptb-xl/1.0.3/) records from fold 10 using [FID and KID](../../../../evaluation/ptbxl_ecg/).

```sh
python3 -m evaluation.ptbxl_ecg.evaluate_ascend910b
```
