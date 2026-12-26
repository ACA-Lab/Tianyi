# ThinkSound Light on MLU590

[ThinkSound](https://github.com/QwenAudio/ThinkSound) generates sound effects
from video and text. The Light checkpoint uses MetaCLIP for the scene,
Synchformer for motion and T5 for the caption. It generates nine seconds
of stereo audio at 44.1 kHz with 24 Euler steps and guidance 5.

## Inference

Place an MP4 at least nine seconds long in `outputs/`. The first run downloads
[ThinkSound Light](https://huggingface.co/FunAudioLLM/ThinkSound), its audio
decoder and the feature encoders from Hugging Face.

```bash
bash tianyi/platforms/MLU_590/thinksound/run.sh \
    --video /outputs/tennis.mp4 --prompt "playing tennis" \
    --seed 42 --output /outputs/tennis.wav
```

## Evaluation

The [VGGSound test](../../../../evaluation/vggsound/README.md) uses 100 clips
and compares each generated soundtrack with its category label using CLAP.

```bash
python3 evaluation/vggsound/evaluate_MLU590.py --model thinksound
```
