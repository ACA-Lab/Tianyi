# MeiGen MultiTalk

Generate a 49-frame talking video from an image and recorded speech on one A100. The shared CUDA 12.4 image includes the author code. The inference entry point downloads the pinned Wan base, MultiTalk composite index and weights, and Wav2Vec2 encoder from Hugging Face.

From the repository root, put your portrait and speech files in `inputs/` and run:

Example input · [portrait.jpg](portrait.jpg)

```bash
bash tianyi/models/meigen_multitalk/run.sh \
  --image /workspace/tianyi/models/meigen_multitalk/portrait.jpg \
  --audio /workspace/inputs/speech.wav \
  --prompt "A person speaking to the camera." \
  --output /outputs/multitalk.mp4
```

[HDTF evaluation](../../../evaluation/multitalk_hdtf/) · [MultiTalk upstream](https://github.com/MeiGen-AI/MultiTalk)
