# DeepFake ECG

Generate a synthetic 10-second ECG on one A100. Each NumPy array contains 5,000 samples in microvolts for leads I, II, V1, V2, V3, V4, V5 and V6. The checkpoint downloads from Hugging Face. [Model source](https://huggingface.co/deepsynthbody/deepfake_ecg)

```bash
tianyi/models/deepfake_ecg/run.sh --count 1 --output-dir outputs/deepfake_ecg
```

```bash
GPU_ID=0,1,2 python3 -m evaluation.ptbxl_ecg.evaluate
```

The evaluation compares 100 outputs with 100 unique patients from PTB-XL v1.0.3 test fold 10. Each reference has a positive NORM annotation. FID and KID compare amplitude, spectral, autocorrelation and inter-lead features. The archived estimates were FID 211.16040274464484 and KID 0.872393125385907. [PTB-XL source and citation](https://physionet.org/content/ptb-xl/1.0.3/)
