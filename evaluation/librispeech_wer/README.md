# LibriSpeech test-clean WER

Use all 2,620 recordings and their chapter transcripts from OpenSLR. The evaluator lowercases both transcripts, retains ASCII letters, digits and internal apostrophes, and splits on whitespace. It sums word substitutions, deletions and insertions across the split, then divides by the total reference word count. [LibriSpeech corpus and CC BY 4.0 license](https://www.openslr.org/12/)

The outputs are `predictions.jsonl` with the reference, hypothesis and edit counts for every utterance, and `metrics.json` with the corpus totals and WER.
