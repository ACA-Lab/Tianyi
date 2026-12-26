# Wav2Vec2 Base 960h on Ascend 910B

[Wav2Vec2](https://huggingface.co/facebook/wav2vec2-base-960h) transcribes English speech with greedy CTC decoding. The runner converts the recording to 16 kHz mono.

```bash
bash tianyi/platforms/Ascend_910B/wav2vec2_base_960h/run.sh --audio /workspace/tianyi/models/wav2vec2_base_960h/sample-speech.flac
```

Measure word error rate on all 2,620 [LibriSpeech test-clean](https://www.openslr.org/12/) utterances.

```bash
python3 -m evaluation.librispeech_wer.evaluate_ascend910b --model wav2vec2_base_960h
```
