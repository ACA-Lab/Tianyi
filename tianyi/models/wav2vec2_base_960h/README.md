# Wav2Vec2 Base 960h

Transcribe a recording with the English LibriSpeech checkpoint. On one A100 the model runs in FP32 and decodes framewise predictions with greedy CTC. The input is converted to mono 16 kHz PCM. [Model and processor](https://huggingface.co/facebook/wav2vec2-base-960h/tree/22aad52d435eb6dbaf354bdad9b0da84ce7d6156)

Example input · [sample-speech.flac](sample-speech.flac)

```sh
bash tianyi/models/wav2vec2_base_960h/run.sh --audio /workspace/tianyi/models/wav2vec2_base_960h/sample-speech.flac
```

Across all 2,620 test-clean utterances, the model made 1,779 word errors in 52,576 reference words. **WER was 3.3837%.** [Dataset and scoring](../../../evaluation/librispeech_wer/README.md)

```sh
python3 evaluation/librispeech_wer/evaluate.py --model wav2vec2_base_960h
```
