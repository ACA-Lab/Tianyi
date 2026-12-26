# DeepFake ECG on MetaX C500

Pulse2Pulse generates synthetic 10-second ECG waveforms. Each NumPy output has 5,000 samples in microvolts for leads I, II, and V1–V6. The inference script downloads the [published checkpoint](https://huggingface.co/deepsynthbody/deepfake_ecg/tree/262e0e67c0101cd4989d7c2f66f16d6d54756e70). The C500 launcher uses the A100-compatible random number stream for the same per-record seeds.

Build the [shared C500 image](../../../../dockerfiles/Dockerfile_MUXIC500) and set `MUXI_RENDER_DEVICE` to the allocated render node.

```sh
bash tianyi/platforms/MUXI_C500/deepfake_ecg/run.sh \
  --count 1 --output-dir /outputs/deepfake_ecg
```

The [PTB-XL evaluation](../../../../evaluation/ptbxl_ecg/README.md) compares 100 generated waveforms with 100 records from test fold 10 using waveform-feature FID and KID.

```sh
python3 -m evaluation.ptbxl_ecg.evaluate_MUXIC500
```
