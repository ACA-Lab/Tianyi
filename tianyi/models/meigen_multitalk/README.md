# MeiGen MultiTalk

Generate a 49-frame talking video from an image and recorded speech on one A100. The shared CUDA 12.4 image includes the author code. The inference entry point downloads the pinned Wan base, MultiTalk composite index and weights, and Wav2Vec2 encoder from Hugging Face.

Run from the repository root with the bundled portrait and speech clip.

Example inputs · [portrait.jpg](portrait.jpg) · [sample-speech.wav](sample-speech.wav)

```bash
bash tianyi/models/meigen_multitalk/run.sh \
  --image /workspace/tianyi/models/meigen_multitalk/portrait.jpg \
  --audio /workspace/tianyi/models/meigen_multitalk/sample-speech.wav \
  --prompt "A person speaking to the camera." \
  --output /outputs/multitalk.mp4
```

[HDTF evaluation](../../../evaluation/multitalk_hdtf/) · [MultiTalk upstream](https://github.com/MeiGen-AI/MultiTalk)
