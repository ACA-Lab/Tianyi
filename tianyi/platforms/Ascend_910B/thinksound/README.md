# ThinkSound Light on Ascend 910B

Generate stereo audio from a video and caption. The runner downloads
[ThinkSound Light](https://huggingface.co/FunAudioLLM/ThinkSound) and its encoders from Hugging Face.

```sh
tianyi/platforms/Ascend_910B/thinksound/run.sh \
  --video /workspace/tianyi/models/thinksound/road-motion.mp4 \
  --caption "the quiet ambience of a paved road" --seed 42 --output /outputs/thinksound.wav
```

For evaluation, save the 100 [VGGSound](https://github.com/hche11/VGGSound) test clips
as `<id>.mp4` in `outputs/vggsound/`. The evaluator checks each file against the
[fixture hashes](../../../../evaluation/vggsound_thinksound/fixtures.json).

```sh
tianyi/platforms/Ascend_910B/thinksound/run.sh --evaluate \
  --input-dir /outputs/vggsound --work-dir /outputs/thinksound-vggsound
```

Mean CLAP similarity was **0.202298** (A100 **0.203673**).
