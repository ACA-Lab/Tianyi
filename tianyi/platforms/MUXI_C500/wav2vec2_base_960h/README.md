# Wav2Vec2 Base 960h on MetaX C500

This Wav2Vec2 checkpoint transcribes English recordings. C500 shares the A100 inference path, decoding mono 16 kHz PCM with the original FP32 weights and greedy CTC. [Model and processor](https://huggingface.co/facebook/wav2vec2-base-960h/tree/22aad52d435eb6dbaf354bdad9b0da84ce7d6156)

## Inference

Build the shared C500 image, select a render node, and place the audio file in the mounted output directory. The launcher downloads the Hugging Face checkpoint and prints the transcription. [C500 setup](../whitebox_cartoonizer/README.md)

```sh
bash tianyi/platforms/MUXI_C500/wav2vec2_base_960h/run.sh --audio /outputs/example.flac
```

## Evaluation

Across all 2,620 LibriSpeech test-clean utterances, the word error rate was **3.3799%** on C500 and **3.3837%** on A100. [LibriSpeech evaluation](../../../../evaluation/librispeech_wer/README.md)

```sh
python3 -m evaluation.librispeech_wer.evaluate_MUXIC500 --model wav2vec2_base_960h
```
