# LibriSpeech test-clean WER

Use all 2,620 recordings and their chapter transcripts from OpenSLR. The evaluator lowercases both transcripts, retains ASCII letters, digits and internal apostrophes, and splits on whitespace. It sums word substitutions, deletions and insertions across the split, then divides by the total reference word count. [LibriSpeech corpus and CC BY 4.0 license](https://www.openslr.org/12/)

The outputs are `predictions.jsonl` with the reference, hypothesis and edit counts for every utterance, and `metrics.json` with the corpus totals and WER.

On C500, build the shared image and select a render node. The evaluator downloads test-clean and writes both files to `outputs/wav2vec2_base_960h/librispeech_wer_muxic500/`. [C500 setup](../../tianyi/platforms/MUXI_C500/whitebox_cartoonizer/README.md)

```sh
python3 -m evaluation.librispeech_wer.evaluate_MUXIC500 --model wav2vec2_base_960h
```
