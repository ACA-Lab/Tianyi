# Monetico on MetaX C500

[Monetico](https://huggingface.co/Collov-Labs/Monetico) generates images by
predicting masked image tokens. It uses the [A100 settings](../../../models/monetico/config.json)
at 512 × 512 with 50 steps and guidance 7.5. The transformer runs in FP16
and the VQ decoder uses FP32. A separate PyTorch 2.6 CPU process samples
the tokens with the same random generator state as the scheduler.

## Inference

Run from the repository root with the [shared C500 image](../whitebox_cartoonizer/README.md).
The first run downloads the checkpoint from Hugging Face.

```sh
bash tianyi/platforms/MUXI_C500/monetico/run.sh \
  --prompt 'a photo of a bench' --seed 42 --output /outputs/monetico/bench.png
```

## Evaluation

[GenEval](../../../../evaluation/geneval/README.md) uses 100 prompts and
seeds 42–141. It reports the mean accuracy of the single-object and
two-object groups.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model monetico
```
