# StableAvatar

Generate a 512 × 512 video from a reference image, a prompt and speech audio.
The pinned model snapshot includes the Wan2.1 base and Wav2Vec2 weights. The
A100 launcher uses the Torch 2.7 CUDA 12.6 runtime in the shared image and
runs sequential CPU offload. Provide at least 3.4 seconds of speech for the
81-frame denoising window.

Example inputs · [portrait.jpg](portrait.jpg) · [sample-speech.wav](sample-speech.wav)

```bash
bash tianyi/models/stable_avatar/run.sh \
    --image /workspace/tianyi/models/stable_avatar/portrait.jpg --audio /workspace/tianyi/models/stable_avatar/sample-speech.wav \
    --prompt 'A person speaking to the camera' --output outputs/avatar.mp4
python3 -m evaluation.vbench_i2v.evaluate --model stable_avatar
```

The archived evaluation used the 15 VBench I2V images, prompts and seeds.
Each request also used the first 3.4 seconds of the publisher's case-1 audio
at 16 kHz mono PCM16. The benchmark generated 85 frames per video at 25 fps
and scored the video stream. The ten-dimension mean was **0.7617661934642929**.

[Author code and audio](https://github.com/Francis-Rings/StableAvatar/tree/38625187dc10913ba4facc32341a841ce0a8f29b) · [Weights](https://huggingface.co/FrancisRing/StableAvatar/tree/140cbd9e2b7b331898e66a8f07e74e1d04359f2f) · [Evaluation](../../../evaluation/vbench_i2v/README.md)
