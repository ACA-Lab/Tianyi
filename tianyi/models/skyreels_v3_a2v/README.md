# SkyReels V3 A2V 19B

Animate a portrait from a text prompt and speech. The launcher downloads the
author checkpoint and runs four denoising steps on one A100 with the author's
FP8 low-VRAM and CPU offload options.
[Author code](https://github.com/SkyworkAI/SkyReels-V3/tree/28c771e8456341be6a213e3d1133ed1fd19bf75d) · [Weights and license](https://huggingface.co/Skywork/SkyReels-V3-A2V-19B/tree/fdad4053f492aba389b5a8c3c6982118c6a1ecf3)

Example inputs · [portrait.jpg](portrait.jpg) · [sample-speech.wav](sample-speech.wav)

```sh
bash tianyi/models/skyreels_v3_a2v/run.sh --image /workspace/tianyi/models/skyreels_v3_a2v/portrait.jpg \
    --audio /workspace/tianyi/models/skyreels_v3_a2v/sample-speech.wav --prompt 'A person is giving a speech.' \
    --seed 42 --output /outputs/talking.mp4
python3 -m evaluation.skyreels_v3_syncnet.evaluate
```

The archive used the first 1.8 seconds of 15 LibriSpeech test-clean utterances
and one portrait. Outputs were 960 × 960, 45 frames at 25 fps. SyncNet scored the
muxed AAC track and returned mean distance **7.873460** and mean confidence
**6.685200** over 15/15 clips. The portrait subject differs from the speakers.
[LibriSpeech](https://www.openslr.org/12/)

The reference is cropped from Jaramo81's Wikimedia Commons photograph.
[Source photograph](https://commons.wikimedia.org/wiki/File:2025-10-19_Buchmesse_Alaric_Yuson_Rapper_Anygma_(15).jpg) · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)
