# Wav2Vec2 Base 960h on MLU590

This English speech recognition model transcribes audio with greedy CTC decoding. Both platforms convert audio to mono 16 kHz signed PCM and use the same pinned Wav2Vec2 processor and FP32 weights. The MLU590 port runs the attention layers with PyTorch SDPA. [Model and processor](https://huggingface.co/facebook/wav2vec2-base-960h/tree/22aad52d435eb6dbaf354bdad9b0da84ce7d6156)

## Inference

With the shared MLU590 image, put the audio file in the output mount and run from the repository root. The command prints the transcript.

```sh
bash tianyi/platforms/MLU_590/wav2vec2_base_960h/run.sh --audio /outputs/example.flac
```

## Evaluation

The evaluation downloads LibriSpeech test-clean from OpenSLR and scores all 2,620 utterances. The archived MLU590 run recorded **3.37987% WER**. [Dataset and scoring](../../../../evaluation/librispeech_wer/README.md)

```sh
python3 evaluation/librispeech_wer/evaluate_MLU590.py --model wav2vec2_base_960h
```
