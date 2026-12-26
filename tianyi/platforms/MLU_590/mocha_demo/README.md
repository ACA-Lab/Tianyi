# MoCha Demo on MLU590

MoCha generates video from a spoken audio clip and a text prompt. The MLU590 launcher runs conditioning, denoising and decoding in sequence on one card. The first run downloads the pinned MoCha checkpoint, HunyuanVideo components and Wav2Vec2 encoder. [Author code](https://github.com/congwei1230/MoCha-Demo/tree/7cb2420a055f9380d03f63ef366c5c5f03171bdb) · [MoCha weights](https://huggingface.co/CongWei1230/MoCha-Demo/tree/35850518267d7ab5ed5de5b84b8c61fee2c44191)

Use the shared `tianyi:mlu590-comfyui` image. The video uses 50 denoising steps at 832 × 480 and 24 fps, up to 129 frames depending on the audio.

```sh
tianyi/platforms/MLU_590/mocha_demo/run.sh \
  --audio /outputs/speech.wav --prompt 'A person speaks to the camera.' \
  --output /outputs/mocha.mp4
```

```sh
python3 evaluation/mocha_vctk_syncnet/evaluate_MLU590.py --model mocha_demo
```

The evaluation uses the same 15 VCTK utterances and seeds as A100. SyncNet runs on the CPU in the shared image and uses the original 10-frame minimum face track. [VCTK evaluation](../../../../evaluation/mocha_vctk_syncnet/README.md)
