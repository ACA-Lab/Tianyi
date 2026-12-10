# Sonic

Animate a talking portrait on one A100. The launcher uses the shared CUDA 12.4 image and downloads the pinned Sonic, SVD-XT and Whisper-tiny checkpoints from Hugging Face.

Example input · [portrait.jpg](portrait.jpg)

```bash
bash tianyi/models/sonic/run.sh \
  --image /workspace/tianyi/models/sonic/portrait.jpg --audio /workspace/inputs/speech.wav \
  --output /outputs/sonic.mp4
```

[HDTF evaluation](../../../evaluation/sonic_hdtf/) · [Authors’ code and usage terms](https://github.com/jixiaozhong/Sonic)
