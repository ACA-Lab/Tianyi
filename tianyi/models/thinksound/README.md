# ThinkSound Light

[ThinkSound](https://github.com/QwenAudio/ThinkSound) generates stereo audio from video and a caption. The A100 launcher uses the CUDA 12.4 image and downloads the pinned ThinkSound, Synchformer, VAE, MetaCLIP and T5 weights from Hugging Face.

Example input · [road-motion.mp4](road-motion.mp4)

```bash
tianyi/models/thinksound/run.sh --video /workspace/tianyi/models/thinksound/road-motion.mp4 \
    --caption "the quiet ambience of a paved road" --seed 42 --output outputs/thinksound.wav
```

See the [VGGSound evaluation](../../../evaluation/vggsound_thinksound/) for the archived benchmark.
