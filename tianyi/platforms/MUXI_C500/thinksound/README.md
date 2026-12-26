# ThinkSound Light on MetaX C500

[ThinkSound](https://github.com/QwenAudio/ThinkSound) generates stereo audio
from a video and a caption. The Light checkpoint uses nine seconds of video
and writes 44.1 kHz PCM audio. The launcher downloads the pinned model weights
from [Hugging Face](https://huggingface.co/FunAudioLLM/ThinkSound/tree/7f152d1a088f91b21307337060216f0dec8d4a8f).

Build the [shared C500 image](../../../../dockerfiles/Dockerfile_MUXIC500) and
set `MUXI_RENDER_DEVICE` to the assigned card's render node. Put the input
video in `outputs/`.

```sh
tianyi/platforms/MUXI_C500/thinksound/run.sh --video /outputs/input.mp4 \
  --caption 'playing tennis' --seed 42 --output /outputs/thinksound.wav
```

## Evaluation

The [VGGSound evaluation](../../../../evaluation/vggsound_thinksound/README.md)
uses the same 100 clips, caption labels, 24 Euler steps and guidance scale 5
as A100. LAION CLAP scores the generated audio against the category labels.

```sh
TIANYI_MUXI_PYTHONPATH=/workspace:/opt/tianyi/thinksound:/opt/tianyi/thinksound/deps \
  bash scripts/run_muxic500.sh -m evaluation.vggsound_thinksound.evaluate_MUXIC500 \
    --work-dir /outputs/thinksound-vggsound
```
