# OmniAvatar 14B on C500

OmniAvatar animates a portrait from speech and a text prompt. The launcher
loads the public Wan2.1 base, OmniAvatar adapter, and Wav2Vec2 encoder.
[Author code](https://github.com/Omni-Avatar/OmniAvatar/tree/1536bf31abaec74364fb7d5883470d5b23ffa7f8)
· [Weights](https://huggingface.co/OmniAvatar/OmniAvatar-14B/tree/98c30bd8dc922a3f3a36a4b16d7dd3ee957818cc)

Set `MUXI_RENDER_DEVICE` to the allocated C500 render node and run the launcher
from the repository root.

Example inputs · [portrait.jpg](../../../models/omniavatar_14b/portrait.jpg) · [sample-speech.wav](../../../models/omniavatar_14b/sample-speech.wav)

```sh
bash tianyi/platforms/MUXI_C500/omniavatar_14b/run.sh \
  --image /workspace/tianyi/models/omniavatar_14b/portrait.jpg \
  --audio /workspace/tianyi/models/omniavatar_14b/sample-speech.wav \
  --prompt 'A person is speaking.' \
  --seed 42 --output /outputs/talking.mp4
```

The launcher uses BF16, 20 denoising steps, and guidance 4.5.

## Evaluation

The evaluation measures lip and audio sync on 15 clips. Prepare the A100
initial noise using the [LibriSpeech SyncNet guide](../../../../evaluation/omniavatar_syncnet/README.md),
then run the C500 evaluator.

```sh
python3 -m evaluation.omniavatar_syncnet.evaluate_MUXIC500
```
