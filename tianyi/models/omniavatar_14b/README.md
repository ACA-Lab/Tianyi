# OmniAvatar 14B

Animate a portrait with speech and a text prompt. The pinned author pipeline
loads Wan2.1 T2V 14B and applies OmniAvatar's trained audio and LoRA weights.
The launcher uses one A100 per worker, BF16, 20 denoising steps and guidance 4.5.
[Author code](https://github.com/Omni-Avatar/OmniAvatar/tree/1536bf31abaec74364fb7d5883470d5b23ffa7f8) · [Weights](https://huggingface.co/OmniAvatar/OmniAvatar-14B/tree/98c30bd8dc922a3f3a36a4b16d7dd3ee957818cc)

Example inputs · [portrait.jpg](portrait.jpg) · [sample-speech.wav](sample-speech.wav)

```sh
bash tianyi/models/omniavatar_14b/run.sh --image /workspace/tianyi/models/omniavatar_14b/portrait.jpg \
    --audio /workspace/tianyi/models/omniavatar_14b/sample-speech.wav --prompt 'A person is speaking.' --seed 42 \
    --output /outputs/talking.mp4
python3 -m evaluation.omniavatar_syncnet.evaluate
```

The archive used the first 1.8 seconds of 15 LibriSpeech test-clean utterances,
one fixed portrait and the author's first example prompt. The square portrait
selects 720 × 720 at 25 fps. The pipeline prepends 0.30 seconds of silence for
conditioning and 0.34 seconds for the AAC track. SyncNet scores that AAC track.
The 15/15 archived clips have mean distance **7.148801** and mean confidence
**6.781445**. The portrait subject differs from the speakers.
[LibriSpeech](https://www.openslr.org/12/)

The reference is cropped from Jaramo81's Wikimedia Commons photograph.
[Source photograph](https://commons.wikimedia.org/wiki/File:2025-10-19_Buchmesse_Alaric_Yuson_Rapper_Anygma_(15).jpg) · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)
