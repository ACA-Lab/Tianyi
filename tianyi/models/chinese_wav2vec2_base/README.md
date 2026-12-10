# Chinese Wav2Vec2 Base

This self-supervised checkpoint produces projected acoustic features from a mono 16 kHz recording. The inference script writes the FP32 projection to a Torch tensor file. [Publisher checkpoint and feature extractor](https://huggingface.co/TencentGameMate/chinese-wav2vec2-base/tree/3991242c806928916fff4a8c0e4f76acf661b743)

Example input · [mandarin-speech.wav](mandarin-speech.wav)

```sh
bash tianyi/models/chinese_wav2vec2_base/run.sh --audio /workspace/tianyi/models/chinese_wav2vec2_base/mandarin-speech.wav --output /outputs/features.pt
```

On one A100, the masked pretraining loss was **2.4335780320165123 per masked frame**, across 1,973 frames in 100 AISHELL-1 utterances. [Data and scoring](../../../evaluation/aishell1_pretraining/README.md)

```sh
python3 evaluation/aishell1_pretraining/evaluate.py --model chinese_wav2vec2_base
```
