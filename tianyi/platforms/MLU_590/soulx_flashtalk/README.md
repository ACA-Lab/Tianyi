# SoulX-FlashTalk 14B on MLU590

FlashTalk animates a portrait from speech. The author pipeline runs four denoising steps
in streaming mode at 416 × 720 and 25 fps. A single MLU590 runs inference with CPU
offload. The shared MLU590 image supplies the runtime. Model weights and the Chinese
Wav2Vec2 encoder download from Hugging Face.

```sh
bash tianyi/platforms/MLU_590/soulx_flashtalk/run.sh --image /outputs/portrait.png \
    --audio /outputs/speech.wav --prompt 'A person is talking.' --seed 42 \
    --output /outputs/talking.mp4
python3 evaluation/flashtalk_syncnet/evaluate_MLU590.py --model soulx_flashtalk
```

The evaluation downloads LibriSpeech test-clean and the Commons reference portrait.
It generates the same 15 speech clips as A100 and scores the audio already in the
videos with SyncNet. The mean distance is written to `metrics.json`.

[Author code](https://github.com/Soul-AILab/SoulX-FlashTalk/tree/2ba2e1e801d59a9f526212a5aae5d374db8f2978) · [Weights](https://huggingface.co/Soul-AILab/SoulX-FlashTalk-14B/tree/f3fda6499a6022862cadd39fc41ae63b64706e1b) · [LibriSpeech](https://www.openslr.org/12/) · [Reference portrait](https://commons.wikimedia.org/wiki/File:2025-10-19_Buchmesse_Alaric_Yuson_Rapper_Anygma_(15).jpg) by Jaramo81, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)
