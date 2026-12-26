# OmniAvatar 14B on MLU590

[OmniAvatar](https://github.com/Omni-Avatar/OmniAvatar/tree/1536bf31abaec74364fb7d5883470d5b23ffa7f8) animates a portrait from speech and a prompt. Wav2Vec2 encodes the voice and Wan2.1 generates the video with the [OmniAvatar weights](https://huggingface.co/OmniAvatar/OmniAvatar-14B).

## Inference

The [shared loader](../../../models/omniavatar_14b/infer.py) downloads the three checkpoints from Hugging Face. The model runs in BF16 on one MLU590 with 20 steps and guidance 4.5. The CPU handles the double-precision time and rotary embeddings.

Example inputs · [portrait.jpg](../../../models/omniavatar_14b/portrait.jpg) · [sample-speech.wav](../../../models/omniavatar_14b/sample-speech.wav)

```sh
bash tianyi/platforms/MLU_590/omniavatar_14b/run.sh \
  --image /workspace/tianyi/models/omniavatar_14b/portrait.jpg \
  --audio /workspace/tianyi/models/omniavatar_14b/sample-speech.wav \
  --prompt 'A person is speaking.' \
  --seed 42 --output /outputs/talking.mp4
```

## Evaluation

The [15 cases](../../../../evaluation/omniavatar_syncnet/fixtures.json) pair one portrait with the first 1.8 seconds of each [LibriSpeech test-clean](https://www.openslr.org/12/) utterance. Seeds run from 42 to 56. SyncNet measures lip sync against the audio in each generated MP4 and reports the mean distance. Lower is better.

```sh
python3 evaluation/omniavatar_syncnet/evaluate_MLU590.py --model omniavatar_14b
```
