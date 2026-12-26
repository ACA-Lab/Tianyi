# DeepFake ECG on MLU590

Pulse2Pulse generates synthetic 10-second ECG waveforms in FP32. Each NumPy
array has 5,000 samples in microvolts for eight leads. The launcher downloads
the pinned generator from Hugging Face and uses one MLU590.
[Model checkpoint](https://huggingface.co/deepsynthbody/deepfake_ecg/tree/262e0e67c0101cd4989d7c2f66f16d6d54756e70)

## Inference

```sh
bash tianyi/platforms/MLU_590/deepfake_ecg/run.sh --count 1 --output-dir /outputs/deepfake_ecg
```

## Evaluation

```sh
python3 evaluation/ptbxl_ecg/evaluate_MLU590.py --model deepfake_ecg
```

The benchmark compares 100 synthetic waveforms against 100 PTB-XL test-fold
records. It reports FID and KID on waveform amplitude, spectrum,
autocorrelation, and inter-lead features.
[PTB-XL dataset](https://physionet.org/content/ptb-xl/1.0.3/)
