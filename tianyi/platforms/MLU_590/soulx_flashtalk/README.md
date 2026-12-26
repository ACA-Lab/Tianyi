# SoulX-FlashTalk 14B on MLU590

FlashTalk animates a portrait from speech. It streams the audio through Wav2Vec2 and generates video in four denoising steps on one MLU590. The output is 416 × 720 at 25 fps.

## Inference

The first run downloads the model and audio encoder from Hugging Face.

Example inputs · [portrait.jpg](../../../models/soulx_flashtalk/portrait.jpg) · [sample-speech.wav](../../../models/soulx_flashtalk/sample-speech.wav)

```bash
tianyi/platforms/MLU_590/soulx_flashtalk/run.sh \
  --image /workspace/tianyi/models/soulx_flashtalk/portrait.jpg \
  --audio /workspace/tianyi/models/soulx_flashtalk/sample-speech.wav \
  --prompt 'A person is talking.' \
  --seed 42 --output /outputs/talking.mp4
```

## Evaluation

The evaluator pairs one portrait with 15 excerpts from LibriSpeech test-clean. SyncNet compares lip motion with the audio track in each generated video.

```bash
python3 evaluation/flashtalk_syncnet/evaluate_MLU590.py --model soulx_flashtalk
```

Mean SyncNet distance (LSE-D) was 8.3590 on MLU590 and 8.3782 on A100. Lower is better.

[Author code](https://github.com/Soul-AILab/SoulX-FlashTalk/tree/2ba2e1e801d59a9f526212a5aae5d374db8f2978) · [Weights](https://huggingface.co/Soul-AILab/SoulX-FlashTalk-14B/tree/f3fda6499a6022862cadd39fc41ae63b64706e1b) · [LibriSpeech](https://www.openslr.org/12/) · [Reference portrait](https://commons.wikimedia.org/wiki/File:2025-10-19_Buchmesse_Alaric_Yuson_Rapper_Anygma_(15).jpg) by Jaramo81, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)
