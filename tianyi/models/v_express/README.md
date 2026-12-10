# V-Express

Run one A100 with a 512 × 512 reference portrait, speech audio and a V-Kps tensor containing three face landmarks per frame. The launcher uses the shared CUDA 12.4 image. Checkpoints download from Hugging Face and the InsightFace release.

Example inputs · [portrait.jpg](portrait.jpg) · [sample-speech.wav](sample-speech.wav) · [portrait-keypoints.pth](portrait-keypoints.pth)

```bash
bash tianyi/models/v_express/run.sh \
  --image /workspace/tianyi/models/v_express/portrait.jpg \
  --audio /workspace/tianyi/models/v_express/sample-speech.wav \
  --keypoints /workspace/tianyi/models/v_express/portrait-keypoints.pth \
  --output /outputs/v-express.mp4
```

[AVSpeech evaluation](../../../evaluation/v_express_avspeech/) · [Author repository and usage terms](https://github.com/tencent-ailab/V-Express)
