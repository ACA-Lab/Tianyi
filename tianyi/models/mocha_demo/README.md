# MoCha Demo

Generate video from a spoken audio clip and a prompt. The runner downloads the pinned MoCha demo checkpoint, HunyuanVideo components and Wav2Vec2 audio encoder. It runs the encoders on one A100 and alternates denoising and VAE decoding on a second A100. [Author code](https://github.com/congwei1230/MoCha-Demo/tree/7cb2420a055f9380d03f63ef366c5c5f03171bdb) · [Weights](https://huggingface.co/CongWei1230/MoCha-Demo/tree/35850518267d7ab5ed5de5b84b8c61fee2c44191)

Example input · [sample-speech.wav](sample-speech.wav)

```bash
GPU_ID=0,1 tianyi/models/mocha_demo/run.sh \
  --audio /workspace/tianyi/models/mocha_demo/sample-speech.wav --prompt "A person speaks to the camera." \
  --output /outputs/mocha.mp4
```

The [VCTK evaluation](../../../evaluation/mocha_vctk_syncnet/) prepares a batch of 15 speech and text requests and scores the resulting videos.
