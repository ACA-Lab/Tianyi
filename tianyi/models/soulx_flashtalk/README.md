# SoulX-FlashTalk 14B

Animate a portrait with the author's four-step streaming pipeline at 416 × 720
and 25 fps. One A100 runs each shard with CPU offload. Weights and the Chinese
Wav2Vec2 encoder download from Hugging Face. [Author code](https://github.com/Soul-AILab/SoulX-FlashTalk/tree/2ba2e1e801d59a9f526212a5aae5d374db8f2978) · [Weights](https://huggingface.co/Soul-AILab/SoulX-FlashTalk-14B/tree/f3fda6499a6022862cadd39fc41ae63b64706e1b)

Example inputs · [portrait.jpg](portrait.jpg) · [sample-speech.wav](sample-speech.wav)

```sh
bash tianyi/models/soulx_flashtalk/run.sh --image /workspace/tianyi/models/soulx_flashtalk/portrait.jpg \
    --audio /workspace/tianyi/models/soulx_flashtalk/sample-speech.wav --prompt 'A person is talking.' --seed 42 \
    --output /outputs/talking.mp4
python3 -m evaluation.flashtalk_syncnet.evaluate
```

The archive used 15 speakers from LibriSpeech test-clean and the highest-RMS
1.12-second window of each utterance. Two A100s ran independent shards. SyncNet
scored the decoded audiovisual overlap in the MP4s. The mean distance was
**8.378211** and mean confidence was **5.997583** across 15/15 clips. The same
reference portrait is paired with each speaker. [LibriSpeech](https://www.openslr.org/12/)

The reference is cropped from Jaramo81's Wikimedia Commons photograph.
[Source photograph](https://commons.wikimedia.org/wiki/File:2025-10-19_Buchmesse_Alaric_Yuson_Rapper_Anygma_(15).jpg) · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)
