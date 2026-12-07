# AISHELL-1 masked pretraining loss

Select the first five test recordings in filename order from each of 20 speakers. The evaluator downloads those 100 original WAVs and uses their recorded order for masking. It requires audio only. [AISHELL-1](https://www.openslr.org/33/) · [Frozen data revision](https://huggingface.co/datasets/shenyunhang/AISHELL-1/tree/2724409d538167445e43ebf846990319f12a1cbf/data_aishell/wav/test) · [Recording order](recordings.txt)

Seed the NumPy mask and negative samplers once with 42. For each recording, mask spans of ten feature frames with probability 0.05 and a minimum of two spans. Draw 100 negative vectors within the utterance. Divide the summed Wav2Vec2 pretraining loss by the total masked frames. The checkpoint weights the diversity term by 0.1. The outputs retain each recording’s component losses and codevector perplexity.

## MetaX C500

Build the shared C500 image and set `MUXI_RENDER_DEVICE` to the allocated render node. The evaluator writes the per-recording losses to `per_utterance.jsonl` and the aggregate metrics to `metrics.json`. [C500 image](../../dockerfiles/Dockerfile_MUXIC500)

```sh
python3 -m evaluation.aishell1_pretraining.evaluate_MUXIC500 --model chinese_wav2vec2_base
```
